"""Архитектура PINN: SE-ResNet, обёртка PINN, GradNorm-взвешивание потерь.

Компоненты соответствуют главам 2-3 диплома:
    SEResNet          - базовая сеть (остаточные блоки + SE-модули);
    PINN              - обёртка: прямой проход и три компоненты потерь;
    GradNormWeighting - адаптивное взвешивание компонент (Chen et al., 2018).
"""

import torch
import torch.nn as nn

from physics import compute_mse, mse_loss_fn, soares_loss_fn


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
                 soares_mean: float = 0.0, soares_std: float = 1.0):
        super().__init__()
        self.net = SEResNet(input_dim, hidden_dim, num_blocks, dropout, se_reduction)
        self.register_buffer("y_mean", torch.tensor(float(y_mean)))
        self.register_buffer("y_std", torch.tensor(float(y_std)))
        self.register_buffer("mse_mean", torch.tensor(float(mse_mean)))
        self.register_buffer("mse_std", torch.tensor(float(mse_std)))
        self.register_buffer("soares_mean", torch.tensor(float(soares_mean)))
        self.register_buffer("soares_std", torch.tensor(float(soares_std)))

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
        l_mse = mse_loss_fn(mse_pred_norm, batch["mse_ref_norm"])
        l_soares = soares_loss_fn(rop_norm, batch["soares_norm"])
        return {"rop_norm": rop_norm, "rop_phys": rop_phys,
                "l_data": l_data, "l_mse": l_mse, "l_soares": l_soares}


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
