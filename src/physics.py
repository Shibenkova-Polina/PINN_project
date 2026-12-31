"""Физические ограничения: MSE по Тиллу (1965), модифицированная модель
Соареса–Грея (2019), физические компоненты функции потерь и калибровка.

Единицы измерения:
    WOB   - кН
    RPM   - об/мин
    TOB   - кН*м
    ROP   - м/ч
    Db    - м (диаметр долота)
    MSE   - МПа
    CCS   - МПа (прочность породы на сжатие в условиях всестороннего обжатия)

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
    """ROP по упрощённой модели Соареса–Грея для долот PDC, м/ч.

    ROP = Wf * G * RPM^gamma * (WOB/Db)^alpha / CCS
    """
    return (wear_factor * g_coeff
            * torch.pow(rpm, gamma)
            * torch.pow(wob / bit_diameter, alpha)
            / (rock_strength + EPS_ROP))


def mse_loss_fn(mse_pred, mse_phys):
    """L_MSE = mean((MSE_pred - MSE_phys)^2)."""
    return torch.mean((mse_pred - mse_phys) ** 2)


def soares_loss_fn(rop_pred, rop_soares):
    """L_Soares = mean((ROP_pred - ROP_Soares)^2)."""
    return torch.mean((rop_pred - rop_soares) ** 2)


def estimate_ccs(rop_true, wob, rpm, tob, bit_diameter, quantile: float = 0.10):
    """Оценка нижней границы прочности породы CCS по обучающей выборке.

    Согласно Тиллу (1965), минимальная удельная энергия разрушения породы
    коррелирует с её прочностью на сжатие. Робust-оценка нижней огибающей
    MSE по квантили (по умолчанию 10%) устойчива к единичным сбоям датчиков
    и не требует каротажных данных CCS.
    """
    mse_fact = compute_mse(
        torch.tensor(np.array(wob, copy=True), dtype=torch.float64),
        torch.tensor(np.array(rpm, copy=True), dtype=torch.float64),
        torch.tensor(np.array(tob, copy=True), dtype=torch.float64),
        torch.tensor(np.array(rop_true, copy=True), dtype=torch.float64),
        torch.tensor(np.broadcast_to(np.asarray(bit_diameter),
                                     np.asarray(rop_true).shape).copy(),
                     dtype=torch.float64),
    ).numpy()
    return float(np.quantile(mse_fact, quantile))


def mse_reference(wob, rpm, tob, rop_true, bit_diameter, rock_strength=None):
    """Эталонное MSE_phys = max(MSE факт., CCS), отсоединено от графа."""
    mse_fact = compute_mse(wob, rpm, tob, rop_true, bit_diameter)
    if rock_strength is not None:
        mse_ref = torch.maximum(mse_fact, torch.as_tensor(rock_strength,
                                                          dtype=mse_fact.dtype))
    else:
        mse_ref = mse_fact
    return mse_ref.detach()


def calibrate_soares(wob, rpm, rop_true, rock_strength=None, bit_diameter=0.2159):
    """Калибровка констант модели Соареса лог-линейным МНК по обучающей выборке.

    Модель: ROP = G * RPM^gamma * (WOB/Db)^alpha / CCS, т.е.
        log(ROP) = log G + gamma*log(RPM) + alpha*log(WOB/Db) - log(CCS).
    Если CCS известна (скаляр), регрессия решается по целевой величине
    log(ROP*CCS), что корректно разделяет константу G и прочность породы
    (столбец -log(CCS) при скалярном CCS коллинеарен единичному столбцу,
    поэтому он не добавляется — иначе параметры были бы неидентифицируемы).
    Если прочность породы недоступна, слагаемое -log(CCS) исключается,
    а её эффект поглощается константой c0.
    Возвращает словарь {G, gamma, alpha, S_const}.
    """
    wob = np.asarray(wob, dtype=np.float64)
    rpm = np.asarray(rpm, dtype=np.float64)
    rop = np.asarray(rop_true, dtype=np.float64)
    db = float(bit_diameter)

    cols = [np.ones_like(rpm), np.log(rpm), np.log(wob / db)]
    b = np.log(np.maximum(rop, EPS_ROP))
    if rock_strength is not None:
        s = float(np.asarray(rock_strength, dtype=np.float64).ravel()[0])
        b = b + np.log(max(s, EPS_ROP))
        s_const = s
    else:
        s_const = 1.0
    a = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(a, b, rcond=None)
    c0, gamma, alpha = coef[0], coef[1], coef[2]
    g = float(np.exp(c0))
    return {"G": g, "gamma": float(gamma), "alpha": float(alpha), "S_const": s_const}


def soares_rop_numpy(wob, rpm, rop_dummy=None, bit_diameter=0.2159,
                     rock_strength=None, params=None):
    """Векторный расчёт ROP по Соаресу на numpy (для бейзлайна и метрик)."""
    p = params or {"G": 1.0, "gamma": 0.5, "alpha": 0.8, "S_const": 1.0}
    g, gamma, alpha = p["G"], p["gamma"], p["alpha"]
    wob = np.asarray(wob, dtype=np.float64)
    rpm = np.asarray(rpm, dtype=np.float64)
    if rock_strength is not None:
        s = np.asarray(rock_strength, dtype=np.float64)
        if s.ndim == 0:
            s = np.full_like(rpm, float(s))
    else:
        s = np.full_like(rpm, p.get("S_const", 1.0))
    return (p.get("wear_factor", 1.0) * g
            * np.power(rpm, gamma)
            * np.power(wob / float(bit_diameter), alpha)
            / s)


def physics_consistency_metrics(rop_pred, wob, rpm, tob, bit_diameter,
                                ccs=None, soares_params=None,
                                rop_true=None):
    """Метрики физической согласованности из раздела 2.5.2.

    P_MSE      - доля прогнозов, удовлетворяющих энергетическому ограничению
                 MSE_pred >= CCS (CCS — оценка прочности породы по train);
    Violation  - средняя относительная величина нарушения ограничения;
    DeltaSoares- среднее |ROP_pred - ROP_Soares|, м/ч.
    """
    rop_pred = np.asarray(rop_pred, dtype=np.float64)
    wob = np.asarray(wob, dtype=np.float64)
    rpm = np.asarray(rpm, dtype=np.float64)
    tob = np.asarray(tob, dtype=np.float64)
    db_arr = np.broadcast_to(np.asarray(bit_diameter, dtype=np.float64),
                             rop_pred.shape).copy()
    mse_pred = compute_mse(
        torch.as_tensor(wob, dtype=torch.float64),
        torch.as_tensor(rpm, dtype=torch.float64),
        torch.as_tensor(tob, dtype=torch.float64),
        torch.as_tensor(rop_pred, dtype=torch.float64),
        torch.as_tensor(db_arr, dtype=torch.float64),
    ).numpy()
    if ccs is None and soares_params is not None:
        ccs = soares_params.get("S_const", 0.0)
    if ccs is None:
        ccs = 0.0
    p_mse = float(np.mean(mse_pred >= ccs))
    shortfall = np.maximum(0.0, (ccs - mse_pred) / max(float(ccs), 1e-9))
    violation = float(np.mean(shortfall))
    rop_s = soares_rop_numpy(wob, rpm, bit_diameter=float(np.mean(db_arr)),
                             rock_strength=ccs, params=soares_params)
    d_soares = float(np.mean(np.abs(rop_pred - rop_s)))
    out = {"P_MSE": p_mse, "MSE_violation": violation, "DeltaSoares": d_soares}
    if rop_true is not None:
        mse_true = compute_mse(
            torch.as_tensor(wob, dtype=torch.float64),
            torch.as_tensor(rpm, dtype=torch.float64),
            torch.as_tensor(tob, dtype=torch.float64),
            torch.as_tensor(np.asarray(rop_true, dtype=np.float64), dtype=torch.float64),
            torch.as_tensor(db_arr, dtype=torch.float64),
        ).numpy()
        out["P_MSE_true"] = float(np.mean(mse_true >= ccs))
        out["DeltaSoares_true"] = float(np.mean(np.abs(np.asarray(rop_true) - rop_s)))
    return out
