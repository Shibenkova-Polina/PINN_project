"""Архитектура PINN: SE-ResNet, обёртка PINN, GradNorm-взвешивание потерь.

Компоненты соответствуют главам 2-3 диплома:
    SEResNet          - базовая сеть (остаточные блоки + SE-модули);
    PINN              - обёртка: прямой проход и три компоненты потерь;
    GradNormWeighting - адаптивное взвешивание компонент (Chen et al., 2018).
    APGating          - адаптивный гейтинг физики по семплам (новизна).
"""

import torch
import torch.nn as nn


from physics import compute_mse, mse_loss_fn, soares_loss_fn, compute_soares_rop


class SEBlock(nn.Module):
    """Squeeze-and-Excitation для векторного признакового описания.

    У векторного (табличного) описания нет пространственных размерностей,
    поэтому squeeze-операция (глобальное усреднение) вырождается в
    тождественное отображение, а excitation вычисляет поканальные веса
    из самого вектора: два полносвязных слоя (уменьшение -> ReLU ->
    расширение -> сигмоида). Итог - поэлементное масштабирование каналов
    отдельно для каждого образца батча.
    """

    def __init__(self, dim: int, reduction: int = 8):
        super().__init__()
        hidden = max(dim // reduction, 4)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = torch.sigmoid(self.fc2(torch.relu(self.fc1(x))))
        return x * s


class APGating(nn.Module):
    """Adaptive Physics Gating (APG) — новизна.

    Использует тот же SE-вектор внимания, чтобы посемпольно масштабировать
    веса физических лоссов. В небурении attention подавляет физику,
    в бурении — усиливает. Параметры не добавлены — переиспользует
    выход SEBlock (sigmoid in [0,1]).
    """

    def __init__(self, hidden_dim: int, reduction: int = 8):
        super().__init__()
        self.se = SEBlock(hidden_dim, reduction)
        self.register_buffer("lambda_mse_base", torch.tensor(1.0))
        self.register_buffer("lambda_soares_base", torch.tensor(1.0))

    def forward(self, features: torch.Tensor) -> tuple:
        """Возвращает (gate_mse, gate_soares) формы [batch]."""
        gate = self.se(features)  # [B, H] в [0,1]
        gate_mean = gate.mean(dim=1)  # [B] усреднённый attention
        gate_mse = self.lambda_mse_base * gate_mean
        gate_soares = self.lambda_soares_base * gate_mean
        return gate_mse, gate_soares


class ResidualBlock(nn.Module):
    """Остаточный блок: два полносвязных слоя с BatchNorm и ReLU + SE-модуль."""

    def __init__(self, dim: int, dropout: float = 0.0, se_reduction: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.se = SEBlock(dim, se_reduction)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.fc1(x)))
        h = self.dropout(h)
        h = self.bn2(self.fc2(h))
        h = self.se(h)
        return self.act(h + x)


class SEResNet(nn.Module):
    """Вход -> скрытый слой -> N остаточных блоков -> выход (1 значение)."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_blocks: int = 3,
                 dropout: float = 0.0, se_reduction: int = 8):
        super().__init__()
        self.input_fc = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout, se_reduction) for _ in range(num_blocks)]
        )
        self.output_fc = nn.Linear(hidden_dim, 1)
        self.hidden_dim = hidden_dim
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.input_fc(x))
        h = self.blocks(h)
        return self.output_fc(h).squeeze(-1)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Возвращает признаки перед выходным слоем (для APG)."""
        h = torch.relu(self.input_fc(x))
        h = self.blocks(h)
        return h


class PINN(nn.Module):
    """Обёртка над SE-ResNet с физическими компонентами функции потерь.

    Сеть предсказывает нормированную ROP (линейный выход, диапазон не
    ограничен, т.к. нормированная цель может быть отрицательной).
    Положительность гарантируется только в физических единицах
    (rop_phys = clamp(y_mean + y_std * rop_norm, min=eps)), что важно
    для знаменателя формулы Тилла. Статистики целевой переменной и
    физических целей передаются буферами, чтобы перевести потери в
    сопоставимые масштабы.
    """

    def __init__(self, input_dim: int, y_mean: float, y_std: float,
                 hidden_dim: int = 64, num_blocks: int = 3, dropout: float = 0.0,
                 se_reduction: int = 8, mse_mean: float = 0.0, mse_std: float = 1.0,
                 soares_mean: float = 0.0, soares_std: float = 1.0,
                 use_apg: bool = True):
        super().__init__()
        self.net = SEResNet(input_dim, hidden_dim, num_blocks, dropout, se_reduction)
        self.register_buffer("y_mean", torch.tensor(float(y_mean)))
        self.register_buffer("y_std", torch.tensor(float(y_std)))
        self.register_buffer("mse_mean", torch.tensor(float(mse_mean)))
        self.register_buffer("mse_std", torch.tensor(float(mse_std)))
        self.register_buffer("soares_mean", torch.tensor(float(soares_mean)))
        self.register_buffer("soares_std", torch.tensor(float(soares_std)))
        self.use_apg = use_apg
        if use_apg:
            self.apg = APGating(hidden_dim, se_reduction)
        # Обучаемые физические параметры с мягкими prior'ами
        self.rock_strength = nn.Parameter(torch.tensor(50.0))  # MPa, CCS
        self.wear_factor = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.tensor(0.5))
        self.alpha = nn.Parameter(torch.tensor(0.8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict_physical(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.y_mean + self.y_std * self.forward(x), min=1e-3)

    def compute_components(self, batch: dict) -> dict:
        """Три компоненты потерь в нормированном пространстве целей.

        L_data   - MSE(ROP_pred_norm, ROP_true_norm);
        L_MSE    - MSE(MSE_pred, MSE_phys) в нормировке MSE;
        L_Soares - MSE(ROP_pred_norm, ROP_Soares_norm).
        Физическое MSE_pred вычисляется по прогнозу сети (градиент
        протекает через формулу Тилла), остальные величины - из данных.
        """
        rop_norm = self.forward(batch["x"])
        rop_phys = torch.clamp(self.y_mean + self.y_std * rop_norm, min=1e-3)
        mse_pred = compute_mse(batch["wob"], batch["rpm"], batch["tob"],
                               rop_phys, batch["db"])
        mse_pred_norm = (mse_pred - self.mse_mean) / self.mse_std
        l_data = torch.mean((rop_norm - batch["y_norm"]) ** 2)
        
        # MSE loss: используем pre-computed mse_ref_norm (target) 
        l_mse = mse_loss_fn(mse_pred_norm, batch["mse_ref_norm"])
        
        # Soares loss: compute dynamically with learnable params
        pp = self.get_physics_params()
        rop_soares = compute_soares_rop(
            batch["wob"], batch["rpm"], batch["db"], pp["rock_strength"],
            pp["wear_factor"], 1.0, pp["gamma"], pp["alpha"]
        )
        rop_soares_norm = (rop_soares - self.soares_mean) / self.soares_std
        l_soares = soares_loss_fn(rop_norm, rop_soares_norm)

        if self.use_apg and self.training:
            feats = self.net.get_features(batch["x"])
            gate_mse, gate_soares = self.apg(feats)
            l_mse = torch.mean(gate_mse * (mse_pred_norm - batch["mse_ref_norm"]) ** 2)
            l_soares = torch.mean(gate_soares * (rop_norm - rop_soares_norm) ** 2)

        return {"rop_norm": rop_norm, "rop_phys": rop_phys,
                "l_data": l_data, "l_mse": l_mse, "l_soares": l_soares}

    def get_physics_params(self) -> dict:
        return {
            "rock_strength": torch.clamp(self.rock_strength, min=1.0, max=200.0),
            "wear_factor": torch.clamp(self.wear_factor, min=0.1, max=2.0),
            "gamma": torch.clamp(self.gamma, min=0.1, max=1.5),
            "alpha": torch.clamp(self.alpha, min=0.1, max=2.0),
        }


LOSS_ORDER = ("l_data", "l_mse", "l_soares")


def compute_loss(pinn: PINN, batch: dict, lambdas: torch.Tensor,
                 use_physics: bool = True) -> dict:
    """Композитная функция потерь L = sum_k lambda_k * L_k."""
    comps = pinn.compute_components(batch)
    if use_physics:
        total = (lambdas[0] * comps["l_data"]
                 + lambdas[1] * comps["l_mse"]
                 + lambdas[2] * comps["l_soares"])
    else:
        total = comps["l_data"]
    comps["total"] = total
    return comps


class GradNormWeighting:
    """Адаптивное взвешивание потерь по правилу из раздела 2.2.3.

    g_k = ||grad_{theta_shared} (lambda_k * L_k)||;  g_bar = mean_k g_k;
    lambda_k <- lambda_k * (g_bar / g_k)^alpha;  нормировка суммы к 1.
    Обновление выполняется каждые interval шагов; градиенты берутся
    только по выходному слою сети (дёшево и устойчиво на CPU).
    """

    def __init__(self, init_weights=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
                 alpha: float = 0.5, interval: int = 10):
        self.lambdas = torch.tensor(init_weights, dtype=torch.float32)
        self.alpha = alpha
        self.interval = interval
        self.history = []

    def shared_parameters(self, model: nn.Module):
        return list(model.net.output_fc.parameters())

    def maybe_update(self, step: int, losses: dict, model: nn.Module) -> None:
        if step % self.interval != 0:
            return
        params = self.shared_parameters(model)
        norms = []
        for k, name in enumerate(LOSS_ORDER):
            grads = torch.autograd.grad(self.lambdas[k] * losses[name], params,
                                        retain_graph=True, allow_unused=True)
            sq = sum((g ** 2).sum() for g in grads if g is not None)
            norms.append(torch.sqrt(sq).detach())
        g_stack = torch.stack(norms)
        g_bar = g_stack.mean()
        with torch.no_grad():
            self.lambdas *= torch.pow(g_bar / (g_stack + 1e-12), self.alpha)
            self.lambdas /= self.lambdas.sum()
        self.history.append([float(v) for v in self.lambdas])
