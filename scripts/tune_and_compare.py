"""Честное сравнение моделей: подбор гиперпараметров ТОЛЬКО по валидации,
затем финальная оценка на тесте по нескольким seed.

Этапы:
    tune   - сетка для гибридной PINN, SE-ResNet (data-only), RF, GB; критерий —
             val RMSE (для нейросетей — на чекпоинте лучшей эпохи по val loss);
    final  - лучшая конфигурация каждого семейства, обучение на seed 42..46,
             отчёт mean ± std на тесте.

Тестовая выборка не участвует ни в одном решении о выборе конфигурации.

Запуск: python scripts/tune_and_compare.py --stage tune|final
"""

import argparse
import copy
import itertools
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

import evaluate as ev
import physics
from data_loader import prepare_datasets
from train import load_config, run_dir_of, train_model
from utils import load_json, regression_metrics, save_json, setup_logger

LOG_DIR = os.path.join(ROOT, "results", "logs")
PROTO = "iid"          # iid | extrap; задаётся аргументом --protocol
PFX = ""               # префикс имён прогонов и файлов
logger = None
SEEDS = [42, 43, 44, 45, 46]


def nn_base(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["training"].update({"epochs": 200, "early_stopping_patience": 30,
                            "weight_decay": 1e-4})
    cfg["model"].update({"dropout": 0.1})
    return cfg


def hybrid_cfg(cfg, hidden, blocks, w_mse, w_prior, seed=42):
    c = nn_base(cfg)
    c["seed"] = seed
    c["model"].update({"arch": "hybrid", "use_physics": True, "use_apg": False,
                       "learnable_physics": True, "hidden_dim": hidden,
                       "num_blocks": blocks})
    c["weighting"].update({"mode": "fixed", "init_weights": [1.0, w_mse, w_prior]})
    return c


def dataonly_cfg(cfg, hidden, blocks, wd, seed=42):
    c = nn_base(cfg)
    c["seed"] = seed
    c["training"]["weight_decay"] = wd
    c["model"].update({"arch": "pinn", "use_physics": False, "use_apg": False,
                       "hidden_dim": hidden, "num_blocks": blocks})
    c["weighting"].update({"mode": "fixed", "init_weights": [1.0, 0.0, 0.0]})
    return c


def best_val_rmse(run_dir):
    """val RMSE в м/ч на чекпоинте лучшей эпохи (history хранит нормированные значения)."""
    h = pd.read_csv(os.path.join(run_dir, "history.csv"))
    row = h.loc[h["val_loss"].idxmin()]
    y_std = load_json(os.path.join(run_dir, "meta.json"))["stats"]["y_std"]
    return float(row["val_rmse"]) * float(y_std), int(row["epoch"])


def nn_run(cfg, data, name):
    res = train_model(cfg, name, data=data, logger=logger)
    v_rmse, v_epoch = best_val_rmse(res["run_dir"])
    return {"name": name, "val_RMSE": v_rmse, "best_epoch": v_epoch,
            "test_RMSE": res["metrics"]["RMSE"], "test_R2": res["metrics"]["R2"]}


def sk_grid(data, make, grid, family):
    """Подбор sklearn-модели по val RMSE; возвращает таблицу и лучшую модель."""
    feats = data["features"]
    tr = data["frames"]["train"]
    va = data["frames"]["val"]
    rows, best = [], None
    keys = list(grid)
    for vals in itertools.product(*[grid[k] for k in keys]):
        params = dict(zip(keys, vals))
        model = make(params).fit(tr[feats].to_numpy(), tr["rop_mh"].to_numpy())
        pred = model.predict(va[feats].to_numpy())
        v = regression_metrics(va["rop_mh"].to_numpy(), pred)["RMSE"]
        rows.append({"name": f"{family}_{params}", "val_RMSE": v})
        if best is None or v < best[0]:
            best = (v, params)
    return rows, best


def make_rf(p):
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=p["leaf"],
                                 max_features=p["mf"], random_state=42, n_jobs=-1)


def make_gb(p):
    return GradientBoostingRegressor(n_estimators=300, learning_rate=p["lr"],
                                     max_depth=p["depth"], subsample=0.8,
                                     random_state=42)


def stage_tune(cfg, data):
    rows, params_of = [], {}
    # 1) гибридная PINN: архитектура и веса физических штрафов
    for hidden, blocks, w_mse, w_prior in itertools.product(
            [64, 128], [2, 4], [0.0, 0.05], [0.0, 0.1]):
        name = f"hyb_h{hidden}_b{blocks}_m{w_mse}_p{w_prior}"
        rows.append({"family": "hybrid_pinn", **nn_run(
            hybrid_cfg(cfg, hidden, blocks, w_mse, w_prior), data, PFX + "tune_" + name)})
        params_of[name] = {"family": "hybrid_pinn", "hidden": hidden, "blocks": blocks,
                           "w_mse": w_mse, "w_prior": w_prior}
        logger.info("%s", rows[-1])
    # 2) SE-ResNet без физики
    for hidden, blocks, wd in itertools.product([64, 128], [2, 4], [0.0, 1e-4]):
        name = f"dataonly_h{hidden}_b{blocks}_wd{wd}"
        rows.append({"family": "seresnet_dataonly", **nn_run(
            dataonly_cfg(cfg, hidden, blocks, wd), data, PFX + "tune_" + name)})
        params_of[name] = {"family": "seresnet_dataonly", "hidden": hidden,
                           "blocks": blocks, "wd": wd}
        logger.info("%s", rows[-1])
    # 3) деревянные модели — та же процедура подбора по валидации
    rf_rows, rf_best = sk_grid(data, make_rf, {"leaf": [1, 5, 10], "mf": [1.0, 0.5]}, "rf")
    gb_rows, gb_best = sk_grid(data, make_gb, {"lr": [0.05, 0.1], "depth": [3, 5]}, "gb")
    for r in rf_rows + gb_rows:
        rows.append({"family": r["name"].split("_")[0], "name": r["name"],
                     "val_RMSE": r["val_RMSE"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(LOG_DIR, f"tuning_{PROTO}.csv"), index=False)
    selected = {}
    for fam in ["hybrid_pinn", "seresnet_dataonly"]:
        sub = df[df["family"] == fam].sort_values("val_RMSE")
        key = sub.iloc[0]["name"].split("tune_", 1)[1]
        selected[fam] = params_of[key]
    selected["rf"] = {"family": "rf", **rf_best[1]}
    selected["gb"] = {"family": "gb", **gb_best[1]}
    save_json(selected, os.path.join(LOG_DIR, f"selected_{PROTO}.json"))
    logger.info("Выбор по валидации: %s", selected)


def stage_final(cfg, data):
    sel = load_json(os.path.join(LOG_DIR, f"selected_{PROTO}.json"))
    results = []
    for seed in SEEDS:
        h = sel["hybrid_pinn"]
        r = nn_run(hybrid_cfg(cfg, h["hidden"], h["blocks"], h["w_mse"], h["w_prior"],
                              seed=seed), data, f"{PFX}final_hybrid_s{seed}")
        results.append({"model": "hybrid_pinn", "seed": seed, "RMSE": r["test_RMSE"], "R2": r["test_R2"]})
        d = sel["seresnet_dataonly"]
        r = nn_run(dataonly_cfg(cfg, d["hidden"], d["blocks"], d["wd"], seed=seed),
                   data, f"{PFX}final_dataonly_s{seed}")
        results.append({"model": "seresnet_dataonly", "seed": seed, "RMSE": r["test_RMSE"], "R2": r["test_R2"]})
        feats = data["features"]
        tr, te = data["frames"]["train"], data["frames"]["test"]
        models = {"ridge": Ridge(alpha=1.0),
                  "rf": make_rf(sel["rf"]), "gb": make_gb(sel["gb"])}
        for name, m in models.items():
            m.set_params(**({"random_state": seed} if hasattr(m, "random_state") else {}))
            m.fit(tr[feats].to_numpy(), tr["rop_mh"].to_numpy())
            met = regression_metrics(te["rop_mh"].to_numpy(), m.predict(te[feats].to_numpy()))
            results.append({"model": name, "seed": seed, "RMSE": met["RMSE"], "R2": met["R2"]})
        # чистая физическая модель Соареса (без обучения, константы из train)
        te_ = data["frames"]["test"]
        db = float(te_["db_m"].mean())
        y_soares = physics.soares_rop_numpy(te_["wob_kN"].to_numpy(), te_["rpm"].to_numpy(),
                                            bit_diameter=db, rock_strength=data["stats"]["ccs"],
                                            params=data["soares_params"])
        met = regression_metrics(te_["rop_mh"].to_numpy(), y_soares)
        results.append({"model": "soares_physics", "seed": seed, "RMSE": met["RMSE"], "R2": met["R2"]})
        logger.info("seed %d done", seed)
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(LOG_DIR, f"final_multiseed_raw_{PROTO}.csv"), index=False)
    agg = df.groupby("model").agg(RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
                                  R2_mean=("R2", "mean"), R2_std=("R2", "std")).sort_values("RMSE_mean")
    agg.to_csv(os.path.join(LOG_DIR, f"final_multiseed_{PROTO}.csv"))
    logger.info("Итог:\n%s", agg.to_string())


def main():
    global PROTO, PFX, logger
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["tune", "final"], required=True)
    parser.add_argument("--protocol", choices=["iid", "extrap"], default="iid")
    args = parser.parse_args()
    PROTO = args.protocol
    PFX = "" if PROTO == "iid" else "x_"
    logger = setup_logger("tune_" + PROTO, LOG_DIR, f"tune_{PROTO}.log")
    cfg = load_config(os.path.join("configs", "config.yaml"))
    if PROTO == "extrap":
        cfg["data"]["split_mode"] = "wob_extrapolation"
    data = prepare_datasets(cfg)
    logger.info("Протокол=%s meta=%s", PROTO, data["meta"])
    if args.stage == "tune":
        stage_tune(cfg, data)
    else:
        stage_final(cfg, data)


if __name__ == "__main__":
    main()
