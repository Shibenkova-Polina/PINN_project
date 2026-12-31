"""Бейзлайны для сравнения: модель Соареса (только физика), Ridge,
Random Forest, Gradient Boosting. Обучение на тех же признаках и том же
разбиении, что и PINN; модели и метрики сохраняются в results/models/baselines.
"""

import os
import sys

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import physics
from evaluate import SoaresAdapter, SklearnAdapter, full_metrics
from utils import save_json


def arrays_from_frame(df, features):
    return {
        "x_raw": df[features].to_numpy(dtype=np.float64),
        "y_true": df["rop_mh"].to_numpy(dtype=np.float64),
        "wob": df["wob_kN"].to_numpy(dtype=np.float64),
        "rpm": df["rpm"].to_numpy(dtype=np.float64),
        "tob": df["tob_kNm"].to_numpy(dtype=np.float64),
        "db": df["db_m"].to_numpy(dtype=np.float64),
        "s": df["s_MPa"].to_numpy(dtype=np.float64) if "s_MPa" in df.columns else None,
    }


def _fit_one(name, model, data, out_dir):
    frames = data["frames"]
    features = data["features"]
    tr = arrays_from_frame(frames["train"], features)
    te = arrays_from_frame(frames["test"], features)
    model.fit(tr["x_raw"], tr["y_true"])
    db = float(frames["test"]["db_m"].mean())
    metrics = full_metrics(te, np.asarray(model.predict(te["x_raw"])).ravel(),
                           data["soares_params"], db, ccs=data["stats"]["ccs"])
    joblib.dump(model, os.path.join(out_dir, f"{name}.joblib"))
    return metrics, model


def soares_baseline(data, out_dir):
    """Калиброванная на train физическая модель Соареса без нейросети."""
    frames = data["frames"]
    te = arrays_from_frame(frames["test"], data["features"])
    db = float(frames["test"]["db_m"].mean())
    ccs = data["stats"]["ccs"]
    y_pred = physics.soares_rop_numpy(te["wob"], te["rpm"], bit_diameter=db,
                                      rock_strength=ccs,
                                      params=data["soares_params"])
    metrics = full_metrics(te, y_pred, data["soares_params"], db, ccs=ccs)
    adapter = SoaresAdapter(data["soares_params"], db, ccs=ccs)
    joblib.dump({"params": data["soares_params"], "db": db},
                os.path.join(out_dir, "soares.joblib"))
    return metrics, adapter


def fit_all_baselines(cfg: dict, data: dict, logger=None) -> dict:
    """Обучает все бейзлайны, сохраняет модели/метрики, возвращает адаптеры для шума."""
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out_dir = os.path.join(cfg["paths"]["results_root"], "models", "baselines")
    os.makedirs(out_dir, exist_ok=True)
    adapters, rows = {}, {}

    m_s, a_s = soares_baseline(data, out_dir)
    adapters["soares_only"] = a_s
    rows["soares_only"] = m_s

    specs = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=16, min_samples_leaf=2,
            n_jobs=-1, random_state=cfg.get("seed", 42)),
        "grad_boosting": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=3,
            random_state=cfg.get("seed", 42)),
    }
    for name, model in specs.items():
        metrics, fitted = _fit_one(name, model, data, out_dir)
        adapters[name] = SklearnAdapter(fitted, data["features"])
        rows[name] = metrics
        if logger:
            logger.info("Baseline %s: %s", name, metrics)

    save_json(rows, os.path.join(out_dir, "metrics.json"))
    return {"adapters": adapters, "rows": rows}


def load_baselines(cfg: dict, data: dict) -> dict:
    """Загружает ранее обученные бейзлайны (для отчёта и шумового теста)."""
    out_dir = os.path.join(cfg["paths"]["results_root"], "models", "baselines")
    adapters = {}
    soares_art = joblib.load(os.path.join(out_dir, "soares.joblib"))
    adapters["soares_only"] = SoaresAdapter(soares_art["params"], soares_art["db"],
                                            ccs=data["stats"]["ccs"])
    for name in ["ridge", "random_forest", "grad_boosting"]:
        model = joblib.load(os.path.join(out_dir, f"{name}.joblib"))
        adapters[name] = SklearnAdapter(model, data["features"])
    return adapters
