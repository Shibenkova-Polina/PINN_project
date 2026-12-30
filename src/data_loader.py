"""Загрузка, очистка, инженерия признаков, нормализация и разбиение данных.

Канонический формат CSV (колонки):
    wob_kN, rpm, tob_kNm, rop_mh, db_m [, s_MPa, depth_m, flow_l_s]

Пайплайн (разделы 2.4.1-2.4.2 и 3.2.2):
    1. загрузка и первичный осмотр;
    2. очистка: дубликаты, линейная интерполяция пропусков;
    3. инженерия признаков (отношения, причинные скользящие средние);
    4. временное разбиение 70/15/15 (без перемешивания, нет утечек);
    5. удаление выбросов по правилу трёх сигм ТОЛЬКО на train;
    6. Z-нормализация по статистикам train;
    7. калибровка Соареса на train и расчёт физических целей.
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
    df = df.copy()
    if use_ratios:
        df["wob_per_rpm"] = df["wob_kN"] / df["rpm"]
        df["tob_per_wob"] = df["tob_kNm"] / df["wob_kN"]
    if use_rolling:
        for col in ["wob_kN", "rpm", "tob_kNm"]:
            df[f"{col}_rmean"] = df[col].rolling(rolling_window, min_periods=1).mean()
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


def _add_targets(df: pd.DataFrame, soares_params) -> pd.DataFrame:
    df = df.copy()
    wob = torch.tensor(df["wob_kN"].to_numpy(dtype=np.float32))
    rpm = torch.tensor(df["rpm"].to_numpy(dtype=np.float32))
    tob = torch.tensor(df["tob_kNm"].to_numpy(dtype=np.float32))
    rop = torch.tensor(df[TARGET].to_numpy(dtype=np.float32))
    db = torch.tensor(df["db_m"].to_numpy(dtype=np.float32))
    s = torch.tensor(df["s_MPa"].to_numpy(dtype=np.float32)) \
        if "s_MPa" in df.columns else None
    mse_fact = physics.compute_mse(wob, rpm, tob, rop, db)
    if s is not None:
        df["mse_ref"] = torch.maximum(mse_fact, s).numpy()
    else:
        df["mse_ref"] = mse_fact.numpy()
    df["rop_soares"] = physics.soares_rop_numpy(
        df["wob_kN"].to_numpy(), df["rpm"].to_numpy(),
        bit_diameter=float(df["db_m"].mean()),
        rock_strength=df["s_MPa"].to_numpy() if "s_MPa" in df.columns else None,
        params=soares_params)
    return df


def prepare_datasets(cfg: dict):
    """Полный пайплайн подготовки. Возвращает словарь для train/evaluate."""
    from pathlib import Path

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

    train_df, val_df, test_df = split_temporal(
        df, dcfg.get("train_ratio", 0.7), dcfg.get("val_ratio", 0.15))

    outlier_cols = [c for c in ["wob_kN", "rpm", "tob_kNm", TARGET]
                    if c in train_df.columns]
    train_df = remove_outliers_sigma(train_df, outlier_cols,
                                     dcfg.get("outlier_sigma", 3.0))

    x_mean = train_df[features].mean().to_numpy(dtype=np.float64)
    x_std = train_df[features].std(ddof=0).to_numpy(dtype=np.float64)
    x_std[x_std < 1e-9] = 1.0
    y_mean = float(train_df[TARGET].mean())
    y_std = float(train_df[TARGET].std(ddof=0))
    y_std = y_std if y_std > 1e-9 else 1.0

    s_train = train_df["s_MPa"].to_numpy() if "s_MPa" in train_df.columns else None
    soares_params = physics.calibrate_soares(
        train_df["wob_kN"].to_numpy(), train_df["rpm"].to_numpy(),
        train_df[TARGET].to_numpy(), rock_strength=s_train,
        bit_diameter=float(train_df["db_m"].mean()))

    train_df = _add_targets(train_df, soares_params)
    val_df = _add_targets(val_df, soares_params)
    test_df = _add_targets(test_df, soares_params)

    mse_mean = float(train_df["mse_ref"].mean())
    mse_std = float(train_df["mse_ref"].std(ddof=0))
    mse_std = mse_std if mse_std > 1e-9 else 1.0
    soares_mean = float(train_df["rop_soares"].mean())
    soares_std = float(train_df["rop_soares"].std(ddof=0))
    soares_std = soares_std if soares_std > 1e-9 else 1.0

    stats = dict(x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std,
                 mse_mean=mse_mean, mse_std=mse_std,
                 soares_mean=soares_mean, soares_std=soares_std)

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
        "loaders": loaders,
        "datasets": {"train": train_ds, "val": val_ds, "test": test_ds},
        "frames": {"train": train_df, "val": val_df, "test": test_df},
        "features": features,
        "stats": stats,
        "soares_params": soares_params,
        "meta": {"n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
                 "n_features": len(features)},
    }


def subset_train_dataset(data: dict, fraction: float, batch_size: int = 128,
                         seed: int = 42):
    """Регулярно прореженный сабсет train (каждый k-й пример по времени).

    Берётся каждый int(1/fraction)-й пример обучающей выборки, что
    имитирует дефицит размеченных данных при сохранении временного
    покрытия скважины. Val/test остаются полными.
    """
    if fraction >= 1.0:
        return data["datasets"]["train"], data["loaders"]["train"]
    ds = data["datasets"]["train"]
    step = max(int(round(1.0 / fraction)), 1)
    idx = list(range(0, len(ds), step))
    sub = torch.utils.data.Subset(ds, idx)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(sub, batch_size=batch_size, shuffle=True, generator=g)
    return sub, loader
