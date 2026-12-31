"""Загрузка, очистка, инженерия признаков, нормализация и разбиение данных.

Канонический формат CSV (колонки):
    wob_kN, rpm, tob_kNm, rop_mh, db_m [, s_MPa, depth_m, flow_l_s]

Пайплайн (разделы 2.4 и 3.3):
    1. загрузка и первичная очистка (дубликаты, пропуски, неположительные значения);
    2. инженерия признаков (физические отношения, причинные скользящие средние);
    3. хронологическое разбиение 70/15/15 без перемешивания;
    4. при эксперименте дефицита данных — прореживание ТОЛЬКО train ДО любой
       калибровки (нормализация, CCS, константы Соареса), что исключает утечку;
    5. отсечение выбросов по 3sigma на train;
    6. оценка CCS по нижней огибающей MSE(train), калибровка модели Соареса;
    7. Z-нормализация признаков и целей строго по статистикам train.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import physics

CANONICAL_COLUMNS = ["wob_kN", "rpm", "tob_kNm", "rop_mh", "db_m",
                     "s_MPa", "depth_m", "flow_l_s"]

TARGET = "rop_mh"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in ["wob_kN", "rpm", "tob_kNm", "rop_mh", "db_m"] if c not in df.columns]
    if missing:
        raise ValueError(f"Отсутствуют обязательные колонки: {missing}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.dropna(subset=[TARGET])
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].interpolate(method="linear").ffill().bfill()
    df = df[(df["rop_mh"] > 0) & (df["wob_kN"] > 0) & (df["rpm"] > 0)
            & (df["tob_kNm"] > 0) & (df["db_m"] > 0)]
    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame, use_ratios: bool = True,
                      use_rolling: bool = True, rolling_window: int = 5) -> pd.DataFrame:
    """Признаки считаются внутри каждой скважины (group 'well'), чтобы скользящие
    средние не пересекали границы скважин."""
    df = df.copy()
    if use_ratios:
        df["wob_per_rpm"] = df["wob_kN"] / df["rpm"]
        df["tob_per_wob"] = df["tob_kNm"] / df["wob_kN"]
    if use_rolling:
        groups = df["well"] if "well" in df.columns else pd.Series(0, index=df.index)
        for col in ["wob_kN", "rpm", "tob_kNm"]:
            df[f"{col}_rmean"] = df.groupby(groups)[col].transform(
                lambda v: v.rolling(rolling_window, min_periods=1).mean())
    return df


def remove_outliers_sigma(df: pd.DataFrame, columns, sigma: float = 3.0) -> pd.DataFrame:
    mask = np.ones(len(df), dtype=bool)
    for col in columns:
        mu, std = df[col].mean(), df[col].std()
        if std > 0:
            mask &= (np.abs(df[col] - mu) <= sigma * std)
    return df[mask].reset_index(drop=True)


def split_temporal(df: pd.DataFrame, train_ratio: float = 0.7,
                   val_ratio: float = 0.15):
    """Разбиение подряд идущими блоками: сохраняется временная структура."""
    n = len(df)
    i_train = int(n * train_ratio)
    i_val = i_train + int(n * val_ratio)
    return df.iloc[:i_train].copy(), df.iloc[i_train:i_val].copy(), df.iloc[i_val:].copy()


def split_random(df: pd.DataFrame, train_ratio: float = 0.7,
                 val_ratio: float = 0.15, seed: int = 42):
    """Случайное разбиение с фиксированным seed.

    Исходный файл — конкатенация нескольких режимов бурения, поэтому
    хронологическое разбиение даёт сильный сдвиг распределений (test принципиально
    отличается от train). Случайное разбиение обеспечивает сопоставимость
    распределений и корректно оценивает обобщающую способность моделей.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    n = len(df)
    i_train = int(n * train_ratio)
    i_val = i_train + int(n * val_ratio)
    return (df.iloc[perm[:i_train]].copy(),
            df.iloc[perm[i_train:i_val]].copy(),
            df.iloc[perm[i_val:]].copy())


class DrillingDataset(Dataset):
    def __init__(self, df: pd.DataFrame, features, x_mean, x_std,
                 y_mean, y_std, mse_mean, mse_std, soares_mean, soares_std,
                 compute_physics_targets: bool = True):
        x = df[features].to_numpy(dtype=np.float32)
        x = (x - x_mean) / x_std
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y_norm = torch.tensor(
            ((df[TARGET].to_numpy() - y_mean) / y_std).astype(np.float32))
        self.rop = torch.tensor(df[TARGET].to_numpy(dtype=np.float32))
        self.wob = torch.tensor(df["wob_kN"].to_numpy(dtype=np.float32))
        self.rpm = torch.tensor(df["rpm"].to_numpy(dtype=np.float32))
        self.tob = torch.tensor(df["tob_kNm"].to_numpy(dtype=np.float32))
        self.db = torch.tensor(df["db_m"].to_numpy(dtype=np.float32))
        self.s = torch.tensor(df["s_MPa"].to_numpy(dtype=np.float32)) \
            if "s_MPa" in df.columns else None
        self.compute_physics_targets = compute_physics_targets
        if compute_physics_targets:
            self.mse_ref_norm = torch.tensor(
                ((df["mse_ref"].to_numpy() - mse_mean) / mse_std).astype(np.float32))
            self.soares_norm = torch.tensor(
                ((df["rop_soares"].to_numpy() - soares_mean) / soares_std).astype(np.float32))
        else:
            self.mse_ref_norm = torch.zeros(len(df), dtype=torch.float32)
            self.soares_norm = torch.zeros(len(df), dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return {
            "x": self.x[idx], "y_norm": self.y_norm[idx], "rop": self.rop[idx],
            "wob": self.wob[idx], "rpm": self.rpm[idx], "tob": self.tob[idx],
            "db": self.db[idx],
            "mse_ref_norm": self.mse_ref_norm[idx],
            "soares_norm": self.soares_norm[idx],
        }


def _add_targets(df: pd.DataFrame, soares_params, ccs: float) -> pd.DataFrame:
    df = df.copy()
    wob = torch.tensor(df["wob_kN"].to_numpy(dtype=np.float32))
    rpm = torch.tensor(df["rpm"].to_numpy(dtype=np.float32))
    tob = torch.tensor(df["tob_kNm"].to_numpy(dtype=np.float32))
    rop = torch.tensor(df[TARGET].to_numpy(dtype=np.float32))
    db = torch.tensor(df["db_m"].to_numpy(dtype=np.float32))
    mse_fact = physics.compute_mse(wob, rpm, tob, rop, db)
    df["mse_ref"] = torch.maximum(mse_fact, torch.tensor(float(ccs))).numpy()
    df["rop_soares"] = physics.soares_rop_numpy(
        df["wob_kN"].to_numpy(), df["rpm"].to_numpy(),
        bit_diameter=float(df["db_m"].mean()),
        rock_strength=ccs,
        params=soares_params)
    return df


def prepare_datasets(cfg: dict, train_fraction: float = 1.0):
    """Полный пайплайн подготовки.

    При train_fraction < 1 обучающая выборка регулярно прореживается до
    расчёта любых статистик и калибровок — корректная постановка эксперимента
    по дефициту данных без утечки из отложенных наблюдений.
    """
    dcfg = cfg["data"]
    df = load_data(dcfg["processed_file"])
    df = clean_data(df)
    df = engineer_features(
        df,
        use_ratios=dcfg.get("use_ratios", True),
        use_rolling=dcfg.get("use_rolling", True),
        rolling_window=dcfg.get("rolling_window", 5))

    candidate_features = dcfg.get("features")
    if candidate_features is None:
        candidate_features = [c for c in df.columns if c not in
                              [TARGET, "depth_m", "mse_ref", "rop_soares"]]
    features = [c for c in candidate_features if c in df.columns]

    if dcfg.get("split_mode", "temporal") == "holdout_well":
        # Перенос между скважинами: тестовая скважина целиком не участвует в обучении
        # и калибровке; обучение и валидация — остальные скважины (валидация случайная).
        test_well = dcfg["test_well"]
        test_df = df[df["well"] == test_well].copy()
        pool = df[df["well"] != test_well]
        rng = np.random.default_rng(cfg.get("seed", 42))
        perm = rng.permutation(len(pool))
        n_val = int(len(pool) * dcfg.get("val_ratio", 0.15))
        val_df = pool.iloc[perm[:n_val]].copy()
        train_df = pool.iloc[perm[n_val:]].copy()
    elif dcfg.get("split_mode", "temporal") == "wob_extrapolation":
        # Протокол экстраполяции по нагрузке на долото (вложенная схема, v2):
        #   train: WOB <= q_train; val: q_train < WOB <= q_val; test: WOB >= q_test.
        # Валидация лежит в промежуточном диапазоне, поэтому выбор конфигурации
        # учитывает поведение вне области обучения, но не использует тест.
        w = df["wob_kN"]
        q_tr = dcfg.get("extrap_q_train", 0.50)
        q_va = dcfg.get("extrap_q_val", 0.70)
        q_te = dcfg.get("extrap_q_test", 0.85)
        train_df = df[w <= w.quantile(q_tr)].copy()
        val_df = df[(w > w.quantile(q_tr)) & (w <= w.quantile(q_va))].copy()
        test_df = df[w >= w.quantile(q_te)].copy()
    elif dcfg.get("split_mode", "temporal") == "random":
        train_df, val_df, test_df = split_random(
            df, dcfg.get("train_ratio", 0.7), dcfg.get("val_ratio", 0.15),
            seed=cfg.get("seed", 42))
    else:
        train_df, val_df, test_df = split_temporal(
            df, dcfg.get("train_ratio", 0.7), dcfg.get("val_ratio", 0.15))

    if train_fraction < 1.0:
        step = max(int(round(1.0 / train_fraction)), 1)
        train_df = train_df.iloc[::step].copy().reset_index(drop=True)

    outlier_cols = [c for c in ["wob_kN", "rpm", "tob_kNm", TARGET]
                    if c in train_df.columns]
    train_df = remove_outliers_sigma(train_df, outlier_cols,
                                     dcfg.get("outlier_sigma", 3.0))

    x_mean = train_df[features].mean().to_numpy(dtype=np.float64).copy()
    x_std = train_df[features].std(ddof=0).to_numpy(dtype=np.float64).copy()
    x_std[x_std < 1e-9] = 1.0
    y_mean = float(train_df[TARGET].mean())
    y_std = float(train_df[TARGET].std(ddof=0))
    y_std = y_std if y_std > 1e-9 else 1.0

    db_train = float(train_df["db_m"].mean())
    ccs = physics.estimate_ccs(
        train_df[TARGET].to_numpy(), train_df["wob_kN"].to_numpy(),
        train_df["rpm"].to_numpy(), train_df["tob_kNm"].to_numpy(),
        train_df["db_m"].to_numpy())
    soares_params = physics.calibrate_soares(
        train_df["wob_kN"].to_numpy(), train_df["rpm"].to_numpy(),
        train_df[TARGET].to_numpy(), rock_strength=ccs,
        bit_diameter=db_train)
    soares_params["S_const"] = ccs

    train_df = _add_targets(train_df, soares_params, ccs)
    val_df = _add_targets(val_df, soares_params, ccs)
    test_df = _add_targets(test_df, soares_params, ccs)

    mse_mean = float(train_df["mse_ref"].mean())
    mse_std = float(train_df["mse_ref"].std(ddof=0))
    mse_std = mse_std if mse_std > 1e-9 else 1.0
    soares_mean = float(train_df["rop_soares"].mean())
    soares_std = float(train_df["rop_soares"].std(ddof=0))
    soares_std = soares_std if soares_std > 1e-9 else 1.0

    stats = dict(x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std,
                 mse_mean=mse_mean, mse_std=mse_std,
                 soares_mean=soares_mean, soares_std=soares_std, ccs=ccs)

    def make_dataset(part, compute_physics=True):
        return DrillingDataset(part, features, x_mean, x_std, y_mean, y_std,
                               mse_mean, mse_std, soares_mean, soares_std,
                               compute_physics_targets=compute_physics)

    train_ds, val_ds, test_ds = make_dataset(train_df), make_dataset(val_df), make_dataset(test_df)

    tcfg = cfg["training"]
    loaders = {
        "train": DataLoader(train_ds, batch_size=tcfg.get("batch_size", 128), shuffle=True),
        "val": DataLoader(val_ds, batch_size=1024, shuffle=False),
        "test": DataLoader(test_ds, batch_size=1024, shuffle=False),
    }

    return {
        "full_df": df,
        "loaders": loaders,
        "datasets": {"train": train_ds, "val": val_ds, "test": test_ds},
        "frames": {"train": train_df, "val": val_df, "test": test_df},
        "features": features,
        "stats": stats,
        "soares_params": soares_params,
        "meta": {"n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
                 "n_features": len(features), "ccs_MPa": ccs,
                 "train_fraction": train_fraction},
    }
