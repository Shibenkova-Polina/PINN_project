"""Физические ограничения: MSE по Тиллу (1965), модель Соареса (2016),
физические компоненты функции потерь и калибровка констант Соареса.

Единицы измерения:
    WOB   - кН
    RPM   - об/мин
    TOB   - кН*м
    ROP   - м/ч
    Db    - м (диаметр долота)
    MSE   - МПа
    S     - МПа (прочность породы на сжатие, CCS)

Все функции принимают и возвращают тензоры/массивы произвольной формы
и дифференцируемы по rop_pred (torch).
"""

import numpy as np
import torch

EPS_ROP = 1e-6


def bit_area(bit_diameter):
    """Площадь поперечного сечения долота Ab = pi*Db^2/4, м^2."""
    if isinstance(bit_diameter, torch.Tensor):
        return torch.pi * bit_diameter ** 2 / 4.0
    return np.pi * np.asarray(bit_diameter) ** 2 / 4.0


def compute_mse(wob, rpm, tob, rop, bit_diameter, eps: float = EPS_ROP):
    """MSE по формуле Тилла в метрической системе, МПа.

    MSE = WOB/Ab + 120*pi*RPM*TOB / (Ab*ROP)

    WOB и TOB переводятся из кН/кН*м в Н/Н*м (множитель 1000),
    ROP защищается малым слагаемым eps от деления на ноль.
    rop может быть тензором прогнозов сети (тогда градиент течёт по rop).
    """
    ab = bit_area(bit_diameter)
    wob_n = wob * 1000.0
    tob_nm = tob * 1000.0
    rop_safe = rop + eps
    mse_pa = wob_n / ab + 120.0 * torch.pi * rpm * tob_nm / (ab * rop_safe)
    return mse_pa / 1.0e6


def compute_soares_rop(wob, rpm, bit_diameter, rock_strength,
                       wear_factor=1.0, g_coeff=1.0, gamma=0.5, alpha=0.8):
    """ROP по модели Соареса, м/ч.

    ROP = Wf * G * RPM^gamma * (WOB/Db)^alpha / S
    """
    rop = (wear_factor * g_coeff
           * torch.pow(rpm, gamma)
           * torch.pow(wob / bit_diameter, alpha)
           / (rock_strength + EPS_ROP))
    return rop


def mse_loss_fn(mse_pred, mse_phys):
    """L_MSE = mean((MSE_pred - MSE_phys)^2)."""
    return torch.mean((mse_pred - mse_phys) ** 2)


def soares_loss_fn(rop_pred, rop_soares):
    """L_Soares = mean((ROP_pred - ROP_Soares)^2)."""
    return torch.mean((rop_pred - rop_soares) ** 2)


def mse_reference(wob, rpm, tob, rop_true, bit_diameter, rock_strength=None):
    """Эталонное MSE_phys: комбинированный подход из главы 2.

    max(MSE факт. по измеренному ROP, нижняя граница = прочность породы).
    Возвращает тензор, отсоединённый от графа (это цель, не функция прогноза).
    """
    mse_fact = compute_mse(wob, rpm, tob, rop_true, bit_diameter)
    mse_ref = mse_fact
    if rock_strength is not None:
        mse_ref = torch.maximum(mse_ref, rock_strength)
    return mse_ref.detach()


def calibrate_soares(wob, rpm, rop_true, rock_strength=None, bit_diameter=0.2159):
    """Калибровка констант модели Соареса лог-линейным МНК по обучающей выборке.

    Решается: log(ROP) = c0 + gamma*log(RPM) + alpha*log(WOB/Db) - log(S)
    Если прочность породы недоступна, слагаемое -log(S) исключается,
    а её эффект поглощается константой c0.

    Возвращает словарь {G, gamma, alpha, S_const}.
    """
    wob = np.asarray(wob, dtype=np.float64)
    rpm = np.asarray(rpm, dtype=np.float64)
    rop = np.asarray(rop_true, dtype=np.float64)
    db = float(bit_diameter)

    cols = [np.ones_like(rpm), np.log(rpm), np.log(wob / db)]
    if rock_strength is not None:
        s = np.asarray(rock_strength, dtype=np.float64)
        cols.append(-np.log(s))
    else:
        s = None
    a = np.stack(cols, axis=1)
    b = np.log(np.maximum(rop, EPS_ROP))
    coef, *_ = np.linalg.lstsq(a, b, rcond=None)
    c0, gamma, alpha = coef[0], coef[1], coef[2]
    g = float(np.exp(c0))
    s_const = float(np.exp(-coef[3])) if s is not None else 1.0
    return {"G": g, "gamma": float(gamma), "alpha": float(alpha), "S_const": s_const}


def soares_rop_numpy(wob, rpm, rop_dummy=None, bit_diameter=0.2159,
                     rock_strength=None, params=None):
    """Векторный расчёт ROP по Соаресу на numpy (для бейзлайна и метрик)."""
    p = params or {"G": 1.0, "gamma": 0.5, "alpha": 0.8, "S_const": 1.0}
    g, gamma, alpha = p["G"], p["gamma"], p["alpha"]
    if rock_strength is not None:
        s = np.asarray(rock_strength, dtype=np.float64)
    else:
        s = np.full_like(np.asarray(wob, dtype=np.float64), p.get("S_const", 1.0))
    return (p.get("wear_factor", 1.0) * g
            * np.power(np.asarray(rpm, dtype=np.float64), gamma)
            * np.power(np.asarray(wob, dtype=np.float64) / float(bit_diameter), alpha)
            / s)


def physics_consistency_metrics(rop_pred, wob, rpm, tob, bit_diameter,
                                rock_strength=None, soares_params=None,
                                rop_true=None):
    """Метрики физической согласованности из раздела 2.5.

    P_MSE    - доля прогнозов, у которых MSE_pred >= MSE_min (нижняя граница);
    dSoares  - среднее |ROP_pred - ROP_Soares|, м/ч.
    """
    rop_pred = np.asarray(rop_pred, dtype=np.float64)
    db_arr = np.broadcast_to(np.asarray(bit_diameter, dtype=np.float32),
                             rop_pred.shape).copy()
    mse_pred = compute_mse(
        torch.as_tensor(np.asarray(wob), dtype=torch.float32),
        torch.as_tensor(np.asarray(rpm), dtype=torch.float32),
        torch.as_tensor(np.asarray(tob), dtype=torch.float32),
        torch.as_tensor(rop_pred, dtype=torch.float32),
        torch.as_tensor(db_arr),
    ).numpy()
    if rock_strength is not None:
        mse_min = np.broadcast_to(np.asarray(rock_strength, dtype=np.float64),
                                  mse_pred.shape)
    else:
        mse_min = np.zeros_like(mse_pred)
    p_mse = float(np.mean(mse_pred >= mse_min))
    rop_s = soares_rop_numpy(wob, rpm, bit_diameter=float(np.mean(bit_diameter)),
                             rock_strength=rock_strength, params=soares_params)
    d_soares = float(np.mean(np.abs(rop_pred - rop_s)))
    out = {"P_MSE": p_mse, "DeltaSoares": d_soares}
    if rop_true is not None:
        mse_true = compute_mse(
            torch.as_tensor(np.asarray(wob), dtype=torch.float32),
            torch.as_tensor(np.asarray(rpm), dtype=torch.float32),
            torch.as_tensor(np.asarray(tob), dtype=torch.float32),
            torch.as_tensor(np.asarray(rop_true, dtype=np.float64), dtype=torch.float32),
            torch.as_tensor(db_arr),
        ).numpy()
        out["P_MSE_true"] = float(np.mean(mse_true >= mse_min))
        out["DeltaSoares_true"] = float(np.mean(np.abs(np.asarray(rop_true) - rop_s)))
    return out
