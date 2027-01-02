"""Архитектура PINN: SE-ResNet, обёртка PINN, APG и GradNorm-взвешивание.

Компоненты соответствуют главам 2-3 диплома:
    SEResNet          - базовая сеть (остаточные блоки + SE-модули);
    PINN              - обёртка: прямой проход и три компоненты потерь;
    APGating          - посемпльный гейтинг физики по вниманию SE (новизна);
    GradNormWeighting - адаптивное взвешивание компонент (Chen et al., 2018).
"""

import math

import torch
import torch.nn as nn

from physics import compute_mse, mse_loss_fn, soares_loss_fn, compute_soares_rop


class SEBlock(nn.Module):
    """Squeeze-and-Excitation для векторного признакового описания.

    У табличных признаков нет пространственных размерностей, поэтому
    squeeze вырождается в тождественное отображение, а excitation вычисляет
    поканальные веса s in (0, 1): два полносвязных слоя (редукция -> ReLU ->
    восстановление -> сигмоида). Метод attention() возвращает сами веса,
    которые переиспользует модуль APG.
    """

    def __init__(self, dim: int, reduction: int = 8):
        super().__init__()
        hidden = max(dim // reduction, 4)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc2(torch.relu(self.fc1(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.attention(x)


class APGating(nn.Module):
    """Adaptive Physics Gating (APG) — механизм первого поколения модели.

    По результатам экспериментов (результаты v1, журнал `results/logs/experiments.log`)
    ни одна проверка с APG не превзошла базовые модели, поэтому APG не входит в
    итоговую модель (HybridPINN). Класс сохранён для воспроизводимости первого поколения.

    Веса внимания SE-блока s in (0,1)^H усредняются по каналам, давая
    скалярный коэффициент доверия физике g_b in (0,1) для каждого семпла:
        g_b = (1/H) * sum_j s_{b,j}.
    В нестационарных режимах и при сбоях датчиков обучение снижает g_b,
    ослабляя физические штрафы; в устойчивом бурении g_b -> 1.
    Дополнительных обучаемых параметров не вводится.
    """

    def __init__(self, hidden_dim: int, reduction: int = 8):
        super().__init__()
        self.se = SEBlock(hidden_dim, reduction)
        self.register_buffer("lambda_mse_base", torch.tensor(1.0))
        self.register_buffer("lambda_soares_base", torch.tensor(1.0))

    def forward(self, features: torch.Tensor) -> tuple:
        att = self.se.attention(features)      # [B, H] в (0, 1)
        gate = att.mean(dim=1)                 # [B] в (0, 1)
        return self.lambda_mse_base * gate, self.lambda_soares_base * gate


class ResidualBlock(nn.Module):
    """Остаточный блок: два полносвязных слоя с BatchNorm, ReLU, Dropout + SE."""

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
        return self.output_fc(self.get_features(x)).squeeze(-1)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Возвращает признаки перед выходным слоем (для APG)."""
        h = torch.relu(self.input_fc(x))
        return self.blocks(h)


class PINN(nn.Module):
    """Обёртка над SE-ResNet с физическими компонентами функции потерь.

    Сеть предсказывает нормированную ROP; положительность в физических
    единицах обеспечивается clamp(rop_phys, min=1e-3) перед подстановкой
    в знаменатель формулы Тилла. Физические коэффициенты CCS, Wf, gamma,
    alpha — обучаемые параметры (end-to-end адаптация под скважину).
    """

    def __init__(self, input_dim: int, y_mean: float, y_std: float,
                 hidden_dim: int = 64, num_blocks: int = 3, dropout: float = 0.0,
                 se_reduction: int = 8, mse_mean: float = 0.0, mse_std: float = 1.0,
                 soares_mean: float = 0.0, soares_std: float = 1.0,
                 use_apg: bool = True, ccs_init: float = 50.0,
                 gamma_init: float = 0.5, alpha_init: float = 0.8,
                 wear_init: float = 1.0, learnable_physics: bool = True):
        super().__init__()
        self.net = SEResNet(input_dim, hidden_dim, num_blocks, dropout, se_reduction)
        self.register_buffer("y_mean", torch.tensor(float(y_mean)))
        self.register_buffer("y_std", torch.tensor(float(y_std)))
        self.register_buffer("mse_mean", torch.tensor(float(mse_mean)))
        self.register_buffer("mse_std", torch.tensor(float(mse_std)))
        self.register_buffer("soares_mean", torch.tensor(float(soares_mean)))
        self.register_buffer("soares_std", torch.tensor(float(soares_std)))
        self.use_apg = use_apg
        self.learnable_physics = learnable_physics
        if use_apg:
            self.apg = APGating(hidden_dim, se_reduction)
        self.rock_strength = nn.Parameter(torch.tensor(float(ccs_init)))
        self.wear_factor = nn.Parameter(torch.tensor(float(wear_init)))
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict_physical(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.y_mean + self.y_std * self.forward(x), min=1.0)

    def compute_components(self, batch: dict) -> dict:
        """Три компоненты потерь в нормированном пространстве целей."""
        rop_norm = self.forward(batch["x"])
        rop_phys = torch.clamp(self.y_mean + self.y_std * rop_norm, min=1.0)
        mse_pred = compute_mse(batch["wob"], batch["rpm"], batch["tob"],
                               rop_phys, batch["db"])
        mse_pred_norm = (mse_pred - self.mse_mean) / self.mse_std
        l_data = mse_loss_fn(rop_norm, batch["y_norm"])
        l_mse = mse_loss_fn(mse_pred_norm, batch["mse_ref_norm"])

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
        c = lambda t: t.detach() if not self.learnable_physics else t
        return {
            "rock_strength": torch.clamp(c(self.rock_strength), min=1.0, max=200.0),
            "wear_factor": torch.clamp(c(self.wear_factor), min=0.1, max=2.0),
            "gamma": torch.clamp(c(self.gamma), min=0.1, max=1.5),
            "alpha": torch.clamp(c(self.alpha), min=0.1, max=2.0),
        }

    def apg_gate(self, x: torch.Tensor) -> torch.Tensor:
        """Коэффициент доверия физике g_b in (0,1) для заданного батча."""
        if not self.use_apg:
            return torch.ones(len(x), device=x.device)
        with torch.no_grad():
            return self.apg(self.net.get_features(x))[0]


LOSS_ORDER = ("l_data", "l_mse", "l_soares")


def compute_loss(pinn: PINN, batch: dict, lambdas: torch.Tensor,
                 use_physics: bool = True) -> dict:
    """Композитная функция потерь L = sum_k lambda_k * L_k."""
    comps = pinn.compute_components(batch)
    if use_physics:
        total = sum(lambdas[k] * comps[name] for k, name in enumerate(LOSS_ORDER))
    else:
        total = comps["l_data"]
    comps["total"] = total
    return comps


class GradNormWeighting:
    """GradNorm (Chen et al., 2018) в адаптации к нормировке весов на 1.

    g_k(t) = ||grad_{theta_shared} (lambda_k * L_k)||_2,
    r_k(t) = L_k(t) / L_k(0)  (относительная скорость обучения задачи),
    target_k = mean_j g_j(t) * r_k(t)^alpha,
    L_grad = sum_k |g_k - target_k|  (дифференцируется по lambda),
    после шага lambda <- lambda / sum_j lambda_j.
    Градиенты берутся только по выходному слою output_fc.
    """

    def __init__(self, init_weights=(0.7, 0.15, 0.15), alpha: float = 0.5,
                 interval: int = 10, lr: float = 0.025):
        w = torch.tensor(init_weights, dtype=torch.float32)
        self.lambdas = (w / w.sum()).clone()
        self.alpha = alpha
        self.interval = interval
        self.lr = lr
        self.initial_losses = None
        self.history = []

    def shared_parameters(self, model: nn.Module):
        return list(model.net.output_fc.parameters())

    def maybe_update(self, step: int, losses: dict, model: nn.Module) -> None:
        if step % self.interval != 0:
            return
        current = torch.stack([losses[name].detach() for name in LOSS_ORDER])
        if self.initial_losses is None:
            self.initial_losses = torch.clamp(current, min=1e-6)
        params = self.shared_parameters(model)
        norms = []
        for k, name in enumerate(LOSS_ORDER):
            grads = torch.autograd.grad(self.lambdas[k] * losses[name], params,
                                        retain_graph=True, allow_unused=True)
            sq = sum((g ** 2).sum() for g in grads if g is not None)
            norms.append(torch.sqrt(sq + 1e-12).detach())
        g = torch.stack(norms)
        r = torch.clamp(current / self.initial_losses, min=1e-4)
        target = (g.mean() * torch.pow(r, self.alpha)).detach()
        # Шаг градиентного спуска по весам: минимизируем L1-невязку ||g - target||
        # g_k линейно зависит от lambda_k: dg_k/dlambda_k = g_k / lambda_k
        with torch.no_grad():
            dL = torch.sign(g - target) * (g / torch.clamp(self.lambdas, min=1e-8))
            self.lambdas = torch.clamp(self.lambdas - self.lr * dL, min=1e-4)
            self.lambdas /= self.lambdas.sum()
        self.history.append([float(v) for v in self.lambdas])


class HybridPINN(nn.Module):
    """Гибридная физико-информированная модель (residual-on-physics).

    ROP = exp( c0 + gamma*ln(RPM) + alpha*ln(WOB/Db) - ln(CCS) + f_theta(x) ),
    где первые члены — лог-линейная модель Соареса–Грея с обучаемыми
    константами, а f_theta — остаточная SE-ResNet, последний слой которой
    инициализирован нулём. Поэтому на старте модель совпадает с калиброванным
    Соаресом, а обучение добавляет только то, что физика не объясняет
    (глубина, пласт, износ, неучтённые каналы).

    Потери:
        L_data  = MSE(ROP_pred, ROP_true) в нормированном пространстве;
        L_mse   = MSE(MSE_pred, max(MSE_fact, CCS)) — энергетическое ограничение Тилла;
        L_prior = mean(f_theta^2) — штраф за отклонение от физики (регуляризация).
    Интерфейс совместим с PINN (compute_components, predict_physical, ...).
    """

    def __init__(self, input_dim: int, y_mean: float, y_std: float,
                 feat_mean, feat_std, idx: dict, hidden_dim: int = 128,
                 num_blocks: int = 4, dropout: float = 0.0, se_reduction: int = 8,
                 mse_mean: float = 0.0, mse_std: float = 1.0,
                 soares_mean: float = 0.0, soares_std: float = 1.0,
                 c0: float = 0.0, gamma: float = 0.5, alpha: float = 0.2,
                 ccs: float = 10.0, learnable_physics: bool = True,
                 rop_max: float = 300.0, shape: str = "powerlaw",
                 corr_bound: float = 0.0, wh_init: float = 10.0,
                 rock_field: bool = False, depth_mean: float = 0.0, depth_std: float = 1.0):
        super().__init__()
        assert shape in ("powerlaw", "hill", "exp", "quad")
        self.shape = shape
        # поле прочности породы: CCS(глубина) — нейронное поле, не зависящее от WOB и RPM
        self.rock_field = bool(rock_field)
        # параметры поля создаются только при rock_field=True, чтобы старые чекпоинты загружались без изменений
        if self.rock_field:
            self.register_buffer("depth_mean", torch.tensor(float(depth_mean)))
            self.register_buffer("depth_std", torch.tensor(float(depth_std)))
            self.rock_net = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
            nn.init.zeros_(self.rock_net[2].weight); nn.init.zeros_(self.rock_net[2].bias)
        self.corr_bound = float(corr_bound)
        self.net = SEResNet(input_dim, hidden_dim, num_blocks, dropout, se_reduction)
        nn.init.zeros_(self.net.output_fc.weight)
        nn.init.zeros_(self.net.output_fc.bias)
        self.register_buffer("y_mean", torch.tensor(float(y_mean)))
        self.register_buffer("y_std", torch.tensor(float(y_std)))
        self.register_buffer("mse_mean", torch.tensor(float(mse_mean)))
        self.register_buffer("mse_std", torch.tensor(float(mse_std)))
        self.register_buffer("soares_mean", torch.tensor(float(soares_mean)))
        self.register_buffer("soares_std", torch.tensor(float(soares_std)))
        self.register_buffer("feat_mean", torch.as_tensor(feat_mean, dtype=torch.float32))
        self.register_buffer("feat_std", torch.as_tensor(feat_std, dtype=torch.float32))
        self.idx = dict(idx)
        self.use_apg = False
        self.learnable_physics = learnable_physics
        self.rop_max = float(rop_max)
        self.c0 = nn.Parameter(torch.tensor(float(c0)), requires_grad=learnable_physics)
        self.gamma = nn.Parameter(torch.tensor(float(gamma)), requires_grad=learnable_physics)
        self.alpha = nn.Parameter(torch.tensor(float(alpha)), requires_grad=learnable_physics)
        self.log_ccs = nn.Parameter(torch.tensor(float(math.log(ccs))),
                                    requires_grad=learnable_physics)
        # насыщение по WOB (форма Хилла): WOB^a / (WOB^a + Wh^a), монотонно и ограничено
        self.hill_a = nn.Parameter(torch.tensor(1.0), requires_grad=learnable_physics)
        self.log_wh = nn.Parameter(torch.tensor(float(math.log(wh_init))),
                                   requires_grad=learnable_physics)
        # v18: дополнительные формы создают свои параметры только при выборе формы,
        # чтобы чекпоинты форм powerlaw и hill загружались без изменений
        if shape == "exp":
            # насыщение по экспоненте: ROP ~ RPM^gamma * (1 - exp(-W/Wc))
            self.log_wc = nn.Parameter(torch.tensor(float(math.log(wh_init))),
                                       requires_grad=learnable_physics)
        if shape == "quad":
            # вогнутая квадратичная по log(W/Db): ROP ~ RPM^gamma * exp(b*x - q*x^2), q = softplus(quad_raw)
            self.quad_raw = nn.Parameter(torch.tensor(-2.5), requires_grad=learnable_physics)

    def _raw(self, x: torch.Tensor) -> dict:
        def col(name):
            i = self.idx[name]
            return x[:, i] * self.feat_std[i] + self.feat_mean[i]
        out = {"wob": torch.clamp(col("wob_kN"), min=1e-3),
                "rpm": torch.clamp(col("rpm"), min=1e-3),
                "tob": torch.clamp(col("tob_kNm"), min=1e-3),
                "db": torch.clamp(col("db_m"), min=1e-3)}
        if "depth_m" in self.idx:
            out["depth"] = col("depth_m")
        return out

    def _physics_log_rop(self, raw: dict) -> torch.Tensor:
        if self.shape == "powerlaw":
            # ROP = G * RPM^gamma * (WOB/Db)^alpha / CCS  (Соарес–Грей)
            return (self.c0 + self.gamma * torch.log(raw["rpm"])
                    + self.alpha * torch.log(raw["wob"] / raw["db"]) - self.log_ccs)
        if self.shape == "exp":
            wc = torch.exp(self.log_wc)
            base = (self.c0 + self.gamma * torch.log(raw["rpm"])
                    + torch.log(torch.clamp(-torch.expm1(-raw["wob"] / wc), min=1e-6)))
        elif self.shape == "quad":
            x = torch.log(raw["wob"] / raw["db"])
            q = torch.nn.functional.softplus(self.quad_raw)
            base = self.c0 + self.gamma * torch.log(raw["rpm"]) + self.alpha * x - q * x * x
        else:
            # ROP = G * RPM^gamma * WOB^a / (WOB^a + Wh^a): насыщение при высоком WOB
            a = self.hill_a
            logw = torch.log(raw["wob"])
            base = (self.c0 + self.gamma * torch.log(raw["rpm"])
                    + a * logw - torch.logaddexp(a * logw, a * self.log_wh))
        if self.rock_field:
            z = ((raw["depth"] - self.depth_mean) / self.depth_std).unsqueeze(-1)
            return base - (self.log_ccs + self.rock_net(z).squeeze(-1))
        return base

    def _rop(self, x: torch.Tensor):
        raw = self._raw(x)
        corr = self.net(x)
        if self.corr_bound > 0:
            corr = self.corr_bound * torch.tanh(corr / self.corr_bound)
        log_rop = self._physics_log_rop(raw) + corr
        log_rop = torch.clamp(log_rop, min=0.0, max=math.log(self.rop_max))
        return torch.exp(log_rop), corr, raw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rop, _, _ = self._rop(x)
        return (rop - self.y_mean) / self.y_std

    def predict_physical(self, x: torch.Tensor) -> torch.Tensor:
        rop, _, _ = self._rop(x)
        return rop

    def compute_components(self, batch: dict) -> dict:
        rop, corr, raw = self._rop(batch["x"])
        rop_norm = (rop - self.y_mean) / self.y_std
        mse_pred = compute_mse(raw["wob"], raw["rpm"], raw["tob"], rop, raw["db"])
        mse_pred_norm = (mse_pred - self.mse_mean) / self.mse_std
        l_data = mse_loss_fn(rop_norm, batch["y_norm"])
        l_mse = mse_loss_fn(mse_pred_norm, batch["mse_ref_norm"])
        l_prior = torch.mean(corr ** 2)
        return {"rop_norm": rop_norm, "rop_phys": rop,
                "l_data": l_data, "l_mse": l_mse, "l_soares": l_prior}

    def get_physics_params(self) -> dict:
        return {"rock_strength": torch.exp(self.log_ccs.detach()),
                "wear_factor": torch.tensor(1.0),
                "gamma": self.gamma.detach(), "alpha": self.alpha.detach(),
                "hill_a": self.hill_a.detach(), "W_half": torch.exp(self.log_wh.detach()),
                "G": torch.exp(self.c0.detach())}

    def apg_gate(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(x), device=x.device)
