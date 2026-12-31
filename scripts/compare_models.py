"""Сравнение моделей с честным протоколом (версия 2).

Протоколы:
  iid      — случайное разбиение Volve (70/15/15);
  extrap   — экстраполяция по WOB на Volve, вложенная схема:
             train WOB<=q50, val q50<WOB<=q70, test WOB>=q85;
  transfer — перенос между скважинами MSEEL (leave-one-well-out по 5 секциям),
             гиперпараметры фиксированы из протокола extrap (без подбора на тесте).

Этапы:
  tune      — сетка по валидации (iid / extrap);
  final     — выбранные конфигурации, seed 42–46, тест (iid / extrap);
  transfer  — все модели, все holdout-секции, seed 42–44.

Запуск: python scripts/compare_models.py --protocol extrap --stage tune
"""

import argparse
import copy
import itertools
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

import physics
from data_loader import prepare_datasets
from train import load_config, train_model
from utils import load_json, regression_metrics, save_json, setup_logger

LOG = os.path.join(ROOT, "results", "logs")
SEEDS = [42, 43, 44, 45, 46]
MSEEL_WELLS = ["MIP-3H-Bottom", "MIP-5H-Bottom", "MIP-3H-Top", "MIP-5H-Top", "MIP-SW"]
logger = None


def base_cfg(cfg):
    c = copy.deepcopy(cfg)
    c["training"].update({"epochs": 200, "early_stopping_patience": 30, "weight_decay": 1e-4})
    c["model"].update({"dropout": 0.1})
    return c


def hybrid_cfg(cfg, shape, bound, w_mse, hidden=64, blocks=4, seed=42):
    c = base_cfg(cfg)
    c["seed"] = seed
    c["model"].update({"arch": "hybrid", "use_physics": True, "use_apg": False,
                       "learnable_physics": True, "hidden_dim": hidden, "num_blocks": blocks,
                       "shape": shape, "corr_bound": bound})
    c["weighting"].update({"mode": "fixed", "init_weights": [1.0, w_mse, 0.0]})
    return c


def dataonly_cfg(cfg, hidden, blocks, wd=1e-4, seed=42):
    c = base_cfg(cfg)
    c["seed"] = seed
    c["training"]["weight_decay"] = wd
    c["model"].update({"arch": "pinn", "use_physics": False, "use_apg": False,
                       "hidden_dim": hidden, "num_blocks": blocks})
    c["weighting"].update({"mode": "fixed", "init_weights": [1.0, 0.0, 0.0]})
    return c


def make_rf(p, seed=42):
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=p["leaf"],
                                 max_features=p["mf"], random_state=seed, n_jobs=2)


def make_gb(p, seed=42):
    return GradientBoostingRegressor(n_estimators=300, learning_rate=p["lr"],
                                     max_depth=p["depth"], subsample=0.8, random_state=seed)


def best_val_rmse(run_dir):
    h = pd.read_csv(os.path.join(run_dir, "history.csv"))
    row = h.loc[h["val_loss"].idxmin()]
    y_std = load_json(os.path.join(run_dir, "meta.json"))["stats"]["y_std"]
    return float(row["val_rmse"]) * float(y_std)


def nn_run(cfg, data, name):
    res = train_model(cfg, name, data=data, logger=logger)
    return {"val_RMSE": best_val_rmse(res["run_dir"]),
            "test_RMSE": res["metrics"]["RMSE"], "test_R2": res["metrics"]["R2"]}


def sk_eval(data, model, seed=42):
    feats = data["features"]
    tr, va, te = data["frames"]["train"], data["frames"]["val"], data["frames"]["test"]
    model.fit(tr[feats].to_numpy(), tr["rop_mh"].to_numpy())
    out = {}
    if len(va):
        out["val_RMSE"] = regression_metrics(va["rop_mh"].to_numpy(), model.predict(va[feats].to_numpy()))["RMSE"]
    if te is not None and len(te):
        m = regression_metrics(te["rop_mh"].to_numpy(), model.predict(te[feats].to_numpy()))
        out["test_RMSE"], out["test_R2"] = m["RMSE"], m["R2"]
    return out


def soares_eval(data):
    te = data["frames"]["test"]
    db = float(te["db_m"].mean())
    y = physics.soares_rop_numpy(te["wob_kN"].to_numpy(), te["rpm"].to_numpy(), bit_diameter=db,
                                 rock_strength=data["stats"]["ccs"], params=data["soares_params"])
    m = regression_metrics(te["rop_mh"].to_numpy(), y)
    return {"test_RMSE": m["RMSE"], "test_R2": m["R2"]}


def stage_tune(cfg, data, proto):
    rows, params = [], {}
    for shape, bound, w_mse in itertools.product(["powerlaw", "hill"], [0.0, 0.5], [0.0, 0.05]):
        name = f"hyb_{shape}_b{bound}_m{w_mse}"
        r = nn_run(hybrid_cfg(cfg, shape, bound, w_mse), data, f"{proto}_tune_{name}")
        rows.append({"family": "hybrid", "name": name, **r})
        params[name] = {"shape": shape, "bound": bound, "w_mse": w_mse}
        logger.info("%s", rows[-1])
    for hidden, blocks in itertools.product([64, 128], [2, 4]):
        name = f"dataonly_h{hidden}_b{blocks}"
        r = nn_run(dataonly_cfg(cfg, hidden, blocks), data, f"{proto}_tune_{name}")
        rows.append({"family": "seresnet", "name": name, **r})
        params[name] = {"hidden": hidden, "blocks": blocks}
        logger.info("%s", rows[-1])
    for leaf, mf in itertools.product([1, 5, 10], [1.0, 0.5]):
        p = {"leaf": leaf, "mf": mf}
        rows.append({"family": "rf", "name": f"rf_{leaf}_{mf}", **sk_eval(data, make_rf(p))})
        params[f"rf_{leaf}_{mf}"] = p
    for lr, depth in itertools.product([0.05, 0.1], [3, 5]):
        p = {"lr": lr, "depth": depth}
        rows.append({"family": "gb", "name": f"gb_{lr}_{depth}", **sk_eval(data, make_gb(p))})
        params[f"gb_{lr}_{depth}"] = p
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(LOG, f"v2_tuning_{proto}.csv"), index=False)
    sel = {}
    for fam in ["hybrid", "seresnet", "rf", "gb"]:
        best = df[df.family == fam].sort_values("val_RMSE").iloc[0]["name"]
        sel[fam] = {"name": best, **params[best]}
    save_json(sel, os.path.join(LOG, f"v2_selected_{proto}.json"))
    logger.info("Выбор по валидации: %s", sel)


def stage_final(cfg, data, proto):
    sel = load_json(os.path.join(LOG, f"v2_selected_{proto}.json"))
    h, d = sel["hybrid"], sel["seresnet"]
    results = []
    for seed in SEEDS:
        r = nn_run(hybrid_cfg(cfg, h["shape"], h["bound"], h["w_mse"], seed=seed), data,
                   f"{proto}_final_hybrid_s{seed}")
        results.append({"model": "hybrid_pinn", "seed": seed, "RMSE": r["test_RMSE"], "R2": r["test_R2"]})
        r = nn_run(dataonly_cfg(cfg, d["hidden"], d["blocks"], seed=seed), data,
                   f"{proto}_final_seresnet_s{seed}")
        results.append({"model": "seresnet_dataonly", "seed": seed, "RMSE": r["test_RMSE"], "R2": r["test_R2"]})
        for name, m in [("ridge", Ridge(alpha=1.0)), ("rf", make_rf(sel["rf"], seed)),
                        ("gb", make_gb(sel["gb"], seed))]:
            r = sk_eval(data, m)
            results.append({"model": name, "seed": seed, "RMSE": r["test_RMSE"], "R2": r["test_R2"]})
        r = soares_eval(data)
        results.append({"model": "soares_physics", "seed": seed, "RMSE": r["test_RMSE"], "R2": r["test_R2"]})
        logger.info("seed %d done", seed)
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(LOG, f"v2_final_raw_{proto}.csv"), index=False)
    agg = df.groupby("model").agg(RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
                                  R2_mean=("R2", "mean"), R2_std=("R2", "std")).sort_values("RMSE_mean")
    agg.to_csv(os.path.join(LOG, f"v2_final_{proto}.csv"))
    logger.info("Итог %s:\n%s", proto, agg.to_string())


def stage_transfer(cfg, seeds=(42, 43, 44)):
    """Leave-one-well-out: конфигурации фиксированы из протокола extrap (без подбора на тесте)."""
    sel = load_json(os.path.join(LOG, "v2_selected_extrap.json"))
    h, d = sel["hybrid"], sel["seresnet"]
    results = []
    for well in MSEEL_WELLS:
        c = copy.deepcopy(cfg)
        c["data"]["processed_file"] = os.path.join("data", "external", "mseel.csv")
        c["data"]["split_mode"] = "holdout_well"
        c["data"]["test_well"] = well
        data = prepare_datasets(c)
        logger.info("holdout %s: %s", well, data["meta"])
        slug = well.replace("-", "")
        for seed in seeds:
            r = nn_run(hybrid_cfg(c, h["shape"], h["bound"], h["w_mse"], seed=seed), data,
                       f"xfer_{slug}_hybrid_s{seed}")
            results.append({"holdout": well, "model": "hybrid_pinn", "seed": seed, **{k: r[k] for k in ["test_RMSE", "test_R2"]}})
            r = nn_run(dataonly_cfg(c, d["hidden"], d["blocks"], seed=seed), data,
                       f"xfer_{slug}_seresnet_s{seed}")
            results.append({"holdout": well, "model": "seresnet_dataonly", "seed": seed, **{k: r[k] for k in ["test_RMSE", "test_R2"]}})
        for name, m in [("ridge", Ridge(alpha=1.0)), ("rf", make_rf(sel["rf"])),
                        ("gb", make_gb(sel["gb"]))]:
            r = sk_eval(data, m)
            results.append({"holdout": well, "model": name, "seed": 42, "test_RMSE": r["test_RMSE"], "test_R2": r["test_R2"]})
        r = soares_eval(data)
        results.append({"holdout": well, "model": "soares_physics", "seed": 42, "test_RMSE": r["test_RMSE"], "test_R2": r["test_R2"]})
        pd.DataFrame(results).to_csv(os.path.join(LOG, "v2_transfer_raw.csv"), index=False)
    df = pd.DataFrame(results)
    agg = df.groupby(["holdout", "model"]).agg(RMSE_mean=("test_RMSE", "mean"),
                                                RMSE_std=("test_RMSE", "std"),
                                                R2_mean=("test_R2", "mean")).reset_index()
    agg.to_csv(os.path.join(LOG, "v2_transfer.csv"), index=False)
    logger.info("Перенос:\n%s", agg.to_string())


def main():
    global logger
    p = argparse.ArgumentParser()
    p.add_argument("--protocol", choices=["iid", "extrap", "transfer"], required=True)
    p.add_argument("--stage", choices=["tune", "final", "transfer"], required=True)
    a = p.parse_args()
    logger = setup_logger(f"v2_{a.protocol}_{a.stage}", LOG, f"v2_{a.protocol}_{a.stage}.log")
    cfg = load_config(os.path.join("configs", "config.yaml"))
    if a.stage == "transfer":
        stage_transfer(cfg)
        return
    if a.protocol == "extrap":
        cfg["data"]["split_mode"] = "wob_extrapolation"
    data = prepare_datasets(cfg)
    logger.info("meta %s", data["meta"])
    (stage_tune if a.stage == "tune" else stage_final)(cfg, data, a.protocol)


if __name__ == "__main__":
    main()
