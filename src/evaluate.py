"""Оценка качества моделей: стандартные метрики, физическая согласованность,
устойчивость к шуму, диагностика APG/остатков и графики."""

import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import physics
from utils import load_json, regression_metrics, save_json


def dataset_arrays(dataset) -> dict:
    """Все тензоры датасета в numpy-массивы (единый формат для оценок)."""
    def to_np(t):
        return t.numpy() if isinstance(t, torch.Tensor) else np.asarray(t)

    return {
        "x": to_np(dataset.x), "y_true": to_np(dataset.rop),
        "wob": to_np(dataset.wob), "rpm": to_np(dataset.rpm),
        "tob": to_np(dataset.tob), "db": to_np(dataset.db),
        "s": to_np(dataset.s) if dataset.s is not None else None,
    }


def predict_torch(model, arrays: dict, batch: int = 4096) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        x = torch.tensor(arrays["x"], dtype=torch.float32)
        for i in range(0, len(x), batch):
            preds.append(model.predict_physical(x[i:i + batch]).numpy())
    return np.concatenate(preds)


class TorchAdapter:
    """PINN/SE-ResNet: прогноз по DataFrame с физическими признаками."""

    def __init__(self, model, stats, features):
        self.model = model
        self.stats = stats
        self.features = features

    def predict_df(self, df: pd.DataFrame, noise_sigma: float = 0.0,
                   train_std: dict = None, seed: int = 123,
                   engineer_cfg: dict = None) -> np.ndarray:
        if noise_sigma > 0:
            df = add_feature_noise(df, noise_sigma, train_std, seed,
                                   engineer_cfg)
        x = (df[self.features].to_numpy(dtype=np.float64) - self.stats["x_mean"]) \
            / self.stats["x_std"]
        return predict_torch(self.model, {"x": x})


class SklearnAdapter:
    """sklearn-модель: прогноз по DataFrame с физическими признаками."""

    def __init__(self, model, features):
        self.model = model
        self.features = features

    def predict_df(self, df: pd.DataFrame, noise_sigma: float = 0.0,
                   train_std: dict = None, seed: int = 123,
                   engineer_cfg: dict = None) -> np.ndarray:
        if noise_sigma > 0:
            df = add_feature_noise(df, noise_sigma, train_std, seed,
                                   engineer_cfg)
        return np.asarray(self.model.predict(df[self.features].to_numpy())).ravel()


class SoaresAdapter:
    """Чисто физическая модель Соареса с калиброванными константами."""

    def __init__(self, soares_params, bit_diameter, ccs=None):
        self.params = soares_params
        self.db = bit_diameter
        self.ccs = ccs if ccs is not None else soares_params.get("S_const")

    def predict_df(self, df: pd.DataFrame, noise_sigma: float = 0.0,
                   train_std: dict = None, seed: int = 123,
                   engineer_cfg: dict = None) -> np.ndarray:
        wob = df["wob_kN"].to_numpy(dtype=np.float64)
        rpm = df["rpm"].to_numpy(dtype=np.float64)
        return physics.soares_rop_numpy(wob, rpm, bit_diameter=self.db,
                                        rock_strength=self.ccs, params=self.params)


RAW_NOISE_COLS = ["wob_kN", "rpm", "tob_kNm"]


def add_feature_noise(df: pd.DataFrame, sigma_pct: float, train_std: dict,
                      seed: int = 123, engineer_cfg: dict = None) -> pd.DataFrame:
    """Шум вносится только в сырые каналы (WOB, RPM, TOB); производные
    признаки пересчитываются из зашумлённых сырых."""
    from data_loader import engineer_features

    df = df.copy()
    rng = np.random.default_rng(seed)
    for col in RAW_NOISE_COLS:
        if col in df.columns and train_std.get(col, 0.0) > 0:
            noise = rng.normal(0.0, sigma_pct / 100.0 * train_std[col], size=len(df))
            df[col] = df[col] + noise
    for col in RAW_NOISE_COLS:
        if col in df.columns:
            df[col] = df[col].clip(lower=0.0)
    engineer_cfg = engineer_cfg or {}
    df = engineer_features(df, use_ratios=engineer_cfg.get("use_ratios", True),
                           use_rolling=engineer_cfg.get("use_rolling", True),
                           rolling_window=engineer_cfg.get("rolling_window", 5))
    return df


def full_metrics(arrays: dict, y_pred: np.ndarray, soares_params: dict,
                 bit_diameter: float, ccs: float = None) -> dict:
    """Стандартные метрики + метрики физической согласованности."""
    metrics = regression_metrics(arrays["y_true"], y_pred)
    if ccs is None:
        ccs = arrays.get("ccs", soares_params.get("S_const", 0.0))
    ph = physics.physics_consistency_metrics(
        y_pred, arrays["wob"], arrays["rpm"], arrays["tob"],
        bit_diameter=bit_diameter, ccs=ccs,
        soares_params=soares_params, rop_true=arrays["y_true"])
    metrics.update(ph)
    return metrics


def plot_learning_curves(history_csv: str, out_png: str) -> None:
    h = pd.read_csv(history_csv)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for col, style in [("train_loss", "-"), ("val_loss", "--")]:
        if col in h.columns:
            axes[0].plot(h["epoch"], h[col], style, label=col)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("composite loss")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    for col in ["l_data", "l_mse", "l_soares"]:
        vcol = f"val_{col}"
        if vcol in h.columns:
            axes[1].plot(h["epoch"], h[vcol], label=vcol)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("component loss (val)")
    axes[1].set_yscale("log")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.suptitle("Learning curves")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_lambda_history(lambdas_json: str, out_png: str) -> None:
    if not os.path.exists(lambdas_json):
        return
    hist = np.array(load_json(lambdas_json))
    if hist.size == 0:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = ["lambda_data", "lambda_MSE", "lambda_Soares"]
    for k in range(hist.shape[1]):
        ax.plot(hist[:, k], label=labels[k])
    ax.set_xlabel("GradNorm update #")
    ax.set_ylabel("weight")
    ax.set_title("Adaptive loss weighting (GradNorm)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_predictions(arrays: dict, y_pred: np.ndarray, out_png: str, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(arrays["y_true"], label="ROP true", lw=1.2)
    axes[0].plot(y_pred, label="ROP pred", lw=1.0, alpha=0.8)
    axes[0].set_xlabel("test sample (time order)")
    axes[0].set_ylabel("ROP, m/h")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].scatter(arrays["y_true"], y_pred, s=6, alpha=0.5)
    lims = [min(arrays["y_true"].min(), y_pred.min()), max(arrays["y_true"].max(), y_pred.max())]
    axes[1].plot(lims, lims, "r--", lw=1)
    axes[1].set_xlabel("ROP true, m/h")
    axes[1].set_ylabel("ROP pred, m/h")
    axes[1].grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def make_pinn(cfg: dict, data: dict):
    """Создаёт модель с гиперпараметрами из сохранённой конфигурации прогона."""
    from model import PINN, HybridPINN

    st = data["stats"]
    mcfg = cfg["model"]
    pcfg = cfg.get("physics", {})
    sp = data["soares_params"]
    if mcfg.get("arch", "pinn") == "hybrid":
        feats = data["features"]
        idx = {name: feats.index(name) for name in ["wob_kN", "rpm", "tob_kNm", "db_m"]}
        if "depth_m" in feats:
            idx["depth_m"] = feats.index("depth_m")
        return HybridPINN(
            len(feats), st["y_mean"], st["y_std"],
            feat_mean=st["x_mean"], feat_std=st["x_std"], idx=idx,
            hidden_dim=mcfg["hidden_dim"], num_blocks=mcfg["num_blocks"],
            dropout=mcfg.get("dropout", 0.0), se_reduction=mcfg.get("se_reduction", 8),
            mse_mean=st["mse_mean"], mse_std=st["mse_std"],
            soares_mean=st["soares_mean"], soares_std=st["soares_std"],
            c0=math.log(sp["G"]), gamma=sp["gamma"], alpha=sp["alpha"],
            ccs=st["ccs"], learnable_physics=bool(mcfg.get("learnable_physics", True)),
            shape=mcfg.get("shape", "powerlaw"),
            corr_bound=float(mcfg.get("corr_bound", 0.0) or 0.0),
            wh_init=float(data["frames"]["train"]["wob_kN"].median()),
            rock_field=bool(mcfg.get("rock_field", False)),
            depth_mean=float(data["frames"]["train"]["depth_m"].mean()) if "depth_m" in feats else 0.0,
            depth_std=float(data["frames"]["train"]["depth_m"].std()) if "depth_m" in feats else 1.0)
    a_priori = bool(mcfg.get("a_priori_physics", False))
    return PINN(len(data["features"]), st["y_mean"], st["y_std"],
                hidden_dim=mcfg["hidden_dim"], num_blocks=mcfg["num_blocks"],
                dropout=mcfg.get("dropout", 0.0),
                se_reduction=mcfg.get("se_reduction", 8),
                mse_mean=st["mse_mean"], mse_std=st["mse_std"],
                soares_mean=st["soares_mean"], soares_std=st["soares_std"],
                use_apg=mcfg.get("use_apg", True),
                ccs_init=50.0 if a_priori else st.get("ccs", 50.0),
                gamma_init=0.5 if a_priori else float(sp.get("gamma", pcfg.get("gamma", 0.5))),
                alpha_init=0.8 if a_priori else float(sp.get("alpha", pcfg.get("alpha", 0.8))),
                wear_init=float(pcfg.get("wear_factor", 1.0)),
                learnable_physics=bool(mcfg.get("learnable_physics", True)))


def load_pinn_from_run(run_dir: str, data: dict):
    """Загружает лучшую модель прогона (для шумового теста и диагностики)."""
    cfg = load_json(os.path.join(run_dir, "config_used.json"))
    model = make_pinn(cfg, data)
    state = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu",
                       weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def evaluate_run(run_dir: str, data: dict, figures_dir: str = None) -> dict:
    """Полная оценка прогона: метрики, физическая согласованность, графики."""
    cfg = load_json(os.path.join(run_dir, "config_used.json"))
    run_name = os.path.basename(run_dir.rstrip("/\\"))
    model = load_pinn_from_run(run_dir, data)

    arrays = dataset_arrays(data["datasets"]["test"])
    arrays["ccs"] = data["stats"]["ccs"]
    y_pred = predict_torch(model, arrays)
    db = float(data["frames"]["test"]["db_m"].mean())
    metrics = full_metrics(arrays, y_pred, data["soares_params"], db,
                           ccs=data["stats"]["ccs"])

    figures_dir = figures_dir or "results/figures"
    run_fig_dir = os.path.join(figures_dir, run_name)
    os.makedirs(run_fig_dir, exist_ok=True)
    plot_learning_curves(os.path.join(run_dir, "history.csv"),
                         os.path.join(run_fig_dir, "learning_curves.png"))
    plot_lambda_history(os.path.join(run_dir, "lambdas.json"),
                        os.path.join(run_fig_dir, "lambda_history.png"))
    plot_predictions(arrays, y_pred, os.path.join(run_fig_dir, "predictions.png"),
                     f"{run_name}: ROP prediction on test")

    save_json(metrics, os.path.join(run_dir, "test_metrics.json"))
    save_json({k: float(v) for k, v in model.get_physics_params().items()},
              os.path.join(run_dir, "physics_params.json"))
    return metrics


def noise_robustness_table(models: dict, test_df: pd.DataFrame, levels,
                           train_std: dict, engineer_cfg: dict,
                           soares_params: dict, bit_diameter: float) -> pd.DataFrame:
    """Таблица деградации RMSE/R2 при добавлении шума в сырые каналы теста."""
    y_true = test_df["rop_mh"].to_numpy(dtype=np.float64)
    rows = []
    for level in levels:
        noised = add_feature_noise(test_df, float(level), train_std, seed=123,
                                   engineer_cfg=engineer_cfg) \
            if level > 0 else test_df
        for name, adapter in models.items():
            y_pred = adapter.predict_df(noised)
            m = regression_metrics(y_true, y_pred)
            rows.append({"model": name, "noise_pct": level,
                         "RMSE": m["RMSE"], "MAE": m["MAE"], "R2": m["R2"]})
    return pd.DataFrame(rows)


def plot_noise_robustness(noise_df: pd.DataFrame, out_png: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, grp in noise_df.groupby("model"):
        g = grp.sort_values("noise_pct")
        ax.plot(g["noise_pct"], g["RMSE"], marker="o", label=name)
    ax.set_xlabel("feature noise, % of std")
    ax.set_ylabel("RMSE, m/h")
    ax.set_title("Robustness to feature noise (test)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_scarcity(scarcity_df: pd.DataFrame, out_png: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, grp in scarcity_df.groupby("model"):
        g = grp.sort_values("fraction")
        ax.plot(100 * g["fraction"], g["RMSE"], marker="o", label=name)
    ax.set_xlabel("train data, %")
    ax.set_ylabel("RMSE, m/h")
    ax.set_title("Data-scarcity experiment")
    ax.set_xscale("log")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def build_summary(run_dirs: list, baseline_rows: list) -> pd.DataFrame:
    rows = list(baseline_rows)
    for run_dir in run_dirs:
        mpath = os.path.join(run_dir, "test_metrics.json")
        if os.path.exists(mpath):
            m = load_json(mpath)
            rows.append({"model": os.path.basename(run_dir.rstrip("/\\")), **m})
    df = pd.DataFrame(rows)
    cols = ["model", "RMSE", "MAE", "MAPE", "R2", "P_MSE", "MSE_violation", "DeltaSoares"]
    cols = [c for c in cols if c in df.columns]
    return df[cols].sort_values("RMSE")


# ------------------ Диагностика для разделов 3 и 4 диплома ------------------

def apg_regime_gate(model, test_df: pd.DataFrame, features: list,
                    stats: dict) -> dict:
    """Средний коэффициент APG по технологическим режимам (таблица 4.4)."""
    x = (test_df[features].to_numpy(dtype=np.float64) - stats["x_mean"]) / stats["x_std"]
    gate = model.apg_gate(torch.tensor(x, dtype=torch.float32)).numpy()
    rop = test_df["rop_mh"].to_numpy()
    wob = test_df["wob_kN"].to_numpy()
    rpm = test_df["rpm"].to_numpy()
    masks = {
        "active_drilling": (rop > 10) & (wob > 10) & (rpm > 60),
        "transitional": ((rop >= 3) & (rop <= 10)) | ((wob > 2) & (wob <= 10)),
        "near_zero": (rop < 3) & (wob > 0),
    }
    out = {"all": {"n": int(len(gate)), "mean": float(gate.mean()),
                   "q10": float(np.quantile(gate, 0.1)),
                   "q90": float(np.quantile(gate, 0.9))}}
    for name, mask in masks.items():
        out[name] = {"n": int(mask.sum()),
                     "mean": float(gate[mask].mean()) if mask.sum() else None}
    return out


def residual_diagnostics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Смещение, гетероскедастичность, доля выбросов остатков."""
    err = np.asarray(y_true) - np.asarray(y_pred)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return {
        "bias": float(err.mean()),
        "heteroscedasticity_r": float(np.corrcoef(np.abs(err), y_pred)[0, 1]),
        "outlier_3rmse_pct": float(100.0 * np.mean(np.abs(err) > 3 * rmse)),
    }


def permutation_importance(adapter, test_df: pd.DataFrame, features: list,
                           seed: int = 123) -> dict:
    """Важность входных признаков по деградации RMSE при перемешивании (10 повторов)."""
    y_true = test_df["rop_mh"].to_numpy(dtype=np.float64)
    base = regression_metrics(y_true, adapter.predict_df(test_df))["RMSE"]
    rng = np.random.default_rng(seed)
    out = {"baseline_RMSE": base, "features": {}}
    for col in features:
        deltas = []
        for _ in range(10):
            df = test_df.copy()
            df[col] = rng.permutation(df[col].to_numpy())
            deltas.append(regression_metrics(y_true, adapter.predict_df(df))["RMSE"] - base)
        out["features"][col] = {"delta_RMSE_mean": float(np.mean(deltas)),
                                "delta_RMSE_std": float(np.std(deltas))}
    return out
