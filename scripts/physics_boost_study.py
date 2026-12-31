"""Исследование условий полезности физики (версия 3).

Заранее зафиксированные условия (все результаты сообщаются независимо от исхода):
  extrap    — экстраполяция по WOB на Volve (протокол v2, вложенная валидация);
  scarcity  — доля обучающих данных 100% / 20% / 5% (iid-разбиение Volve), 3 seed;
  noise     — шум 0/5/10/20% СКО в сырых каналах теста (модели, обученные на чистых данных);
  transfer  — перенос между скважинами MSEEL (leave-one-well-out), 3 seed для NN.

Конфигурации нейросетей берутся из протокола v2 (без подбора на тесте).
Классические модели (GB, RF) — с гиперпараметрами, выбранными в v2.

Этапы: sk  — классические модели и физически-обоснованный бустинг (PhysBoost);
       nn  — PINN/SE-ResNet для scarcity и transfer, затем шумовой тест.
Запуск: python scripts/physics_boost_study.py --stage sk|nn
"""

import argparse
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

import compare_models as cm
import evaluate as ev
from data_loader import prepare_datasets
from physics_boost import PhysBoost
from train import load_config, train_model
from utils import load_json, regression_metrics, setup_logger

LOG = os.path.join(ROOT, "results", "logs")
SEEDS3 = [42, 43, 44]
FRACTIONS = [1.0, 0.2, 0.05]
NOISE = [0, 5, 10, 20]
SEL = load_json(os.path.join(LOG, "v2_selected_extrap.json"))
GB_P = {"lr": SEL["gb"]["lr"], "depth": SEL["gb"]["depth"]}
RF_P = {"leaf": SEL["rf"]["leaf"], "mf": SEL["rf"]["mf"]}
logger = None


def gb(seed):
    return GradientBoostingRegressor(n_estimators=300, learning_rate=GB_P["lr"],
                                     max_depth=GB_P["depth"], subsample=0.8, random_state=seed)


def rf(seed):
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=RF_P["leaf"],
                                 max_features=RF_P["mf"], random_state=seed, n_jobs=2)


def make_models(data, seed):
    """Классические модели на одном и том же train."""
    feats = data["features"]
    db = float(data["frames"]["train"]["db_m"].mean())
    ccs = data["stats"]["ccs"]
    sp = data["soares_params"]
    return {
        "gb": gb(seed),
        "rf": rf(seed),
        "physboost_gb": PhysBoost(gb(seed), sp, ccs, db, feats),
        "physboost_rf": PhysBoost(rf(seed), sp, ccs, db, feats),
    }


def fit_models(models, data):
    feats = data["features"]
    tr = data["frames"]["train"]
    for name, m in models.items():
        if isinstance(m, PhysBoost):
            m.fit(tr)
        else:
            m.fit(tr[feats].to_numpy(), tr["rop_mh"].to_numpy())


class Sk:
    """Единый интерфейс predict_df для sklearn-моделей."""
    def __init__(self, m, feats):
        self.m, self.feats = m, feats

    def predict_df(self, df, *a, **k):
        return np.asarray(self.m.predict(df[self.feats].to_numpy())).ravel()


def wrap(models, feats):
    return {n: (m if isinstance(m, PhysBoost) else Sk(m, feats)) for n, m in models.items()}


def score(data, adapters):
    te = data["frames"]["test"]
    rows = []
    for name, ad in adapters.items():
        m = regression_metrics(te["rop_mh"].to_numpy(), ad.predict_df(te))
        rows.append({"model": name, "RMSE": m["RMSE"], "R2": m["R2"]})
    return rows


def stage_sk(cfg):
    results_extrap, results_scar, results_xfer = [], [], []
    # 1) extrap (Volve, нижний протокол v2)
    c = copy.deepcopy(cfg)
    c["data"]["split_mode"] = "wob_extrapolation"
    data = prepare_datasets(c)
    for seed in cm.SEEDS:
        models = make_models(data, seed)
        fit_models(models, data)
        for r in score(data, wrap(models, data["features"])):
            results_extrap.append({"seed": seed, **r})
        logger.info("extrap seed %d done", seed)
    pd.DataFrame(results_extrap).to_csv(os.path.join(LOG, "v3_extrap_sk_raw.csv"), index=False)

    # 2) scarcity (iid Volve)
    for frac in FRACTIONS:
        for seed in SEEDS3:
            c = copy.deepcopy(cfg)
            c["seed"] = seed
            data = prepare_datasets(c, train_fraction=frac)
            models = make_models(data, seed)
            fit_models(models, data)
            for r in score(data, wrap(models, data["features"])):
                results_scar.append({"fraction": frac, "seed": seed, **r})
        logger.info("scarcity frac %.2f done", frac)
    pd.DataFrame(results_scar).to_csv(os.path.join(LOG, "v3_scarcity_sk_raw.csv"), index=False)

    # 3) перенос между скважинами (MSEEL), только классические модели и PhysBoost
    for well in cm.MSEEL_WELLS:
        c = copy.deepcopy(cfg)
        c["data"]["processed_file"] = os.path.join("data", "external", "mseel.csv")
        c["data"]["split_mode"] = "holdout_well"
        c["data"]["test_well"] = well
        data = prepare_datasets(c)
        models = make_models(data, 42)
        fit_models(models, data)
        for r in score(data, wrap(models, data["features"])):
            results_xfer.append({"holdout": well, **r})
        logger.info("transfer %s done", well)
    pd.DataFrame(results_xfer).to_csv(os.path.join(LOG, "v3_transfer_sk_raw.csv"), index=False)
    logger.info("sk stage done")


def stage_nn(cfg):
    res_scar, res_xfer = [], []
    # scarcity: гибрид и SE-ResNet (конфигурации v2)
    h, d = SEL["hybrid"], SEL["seresnet"]
    for frac in FRACTIONS:
        for seed in SEEDS3:
            tag = str(frac).replace(".", "")
            c = cm.hybrid_cfg(cfg, h["shape"], h["bound"], h["w_mse"], seed=seed)
            r = train_model(c, f"v3_scar{tag}_hybrid_s{seed}", fraction=frac, logger=logger)["metrics"]
            res_scar.append({"fraction": frac, "seed": seed, "model": "hybrid_pinn",
                             "RMSE": r["RMSE"], "R2": r["R2"]})
            c = cm.dataonly_cfg(cfg, d["hidden"], d["blocks"], seed=seed)
            r = train_model(c, f"v3_scar{tag}_seresnet_s{seed}", fraction=frac, logger=logger)["metrics"]
            res_scar.append({"fraction": frac, "seed": seed, "model": "seresnet_dataonly",
                             "RMSE": r["RMSE"], "R2": r["R2"]})
        pd.DataFrame(res_scar).to_csv(os.path.join(LOG, "v3_scarcity_nn_raw.csv"), index=False)
        logger.info("nn scarcity frac %.2f done", frac)

    # transfer: гибрид и SE-ResNet, все holdout, seed 42–44
    for well in cm.MSEEL_WELLS:
        c = copy.deepcopy(cfg)
        c["data"]["processed_file"] = os.path.join("data", "external", "mseel.csv")
        c["data"]["split_mode"] = "holdout_well"
        c["data"]["test_well"] = well
        slug = well.replace("-", "")
        for seed in SEEDS3:
            r = train_model(cm.hybrid_cfg(c, h["shape"], h["bound"], h["w_mse"], seed=seed),
                            f"v3_xfer_{slug}_hybrid_s{seed}", logger=logger)["metrics"]
            res_xfer.append({"holdout": well, "seed": seed, "model": "hybrid_pinn", "RMSE": r["RMSE"]})
            r = train_model(cm.dataonly_cfg(c, d["hidden"], d["blocks"], seed=seed),
                            f"v3_xfer_{slug}_seresnet_s{seed}", logger=logger)["metrics"]
            res_xfer.append({"holdout": well, "seed": seed, "model": "seresnet_dataonly", "RMSE": r["RMSE"]})
        pd.DataFrame(res_xfer).to_csv(os.path.join(LOG, "v3_transfer_nn_raw.csv"), index=False)
        logger.info("nn transfer %s done", well)

    stage_noise(cfg)


RAW = ["wob_kN", "rpm", "tob_kNm"]


def noisy_test(data, sigma_pct, seed, train_std, eng):
    """Шум в сырых каналах на ВСЕЙ последовательности; признаки (включая скользящие
    средние) пересчитываются по полной последовательности; берутся тестовые строки.
    Так признаки теста имеют то же происхождение, что и при обучении."""
    from data_loader import engineer_features
    full = data["full_df"].copy()
    rng = np.random.default_rng(seed)
    if sigma_pct > 0:
        for col in RAW:
            full[col] = full[col] + rng.normal(0.0, sigma_pct / 100.0 * train_std[col], len(full))
        for col in RAW:
            full[col] = full[col].clip(lower=0.0)
        full = engineer_features(full, **eng)
    return full.loc[data["frames"]["test"].index]


def stage_noise(cfg):
    from data_loader import engineer_features  # noqa: F401
    h, d = SEL["hybrid"], SEL["seresnet"]
    eng = {"use_ratios": True, "use_rolling": True, "rolling_window": 5}
    rows = []
    for seed in SEEDS3:
        c = cm.hybrid_cfg(cfg, h["shape"], h["bound"], h["w_mse"], seed=seed)
        data = prepare_datasets(c)
        rdir_h = os.path.join(ROOT, "results", "models", f"v3_scar10_hybrid_s{seed}")
        rdir_d = os.path.join(ROOT, "results", "models", f"v3_scar10_seresnet_s{seed}")
        ad = {"hybrid_pinn": ev.TorchAdapter(ev.load_pinn_from_run(rdir_h, data),
                                             data["stats"], data["features"]),
              "seresnet_dataonly": ev.TorchAdapter(ev.load_pinn_from_run(rdir_d, data),
                                                   data["stats"], data["features"])}
        models = make_models(data, seed)
        fit_models(models, data)
        ad.update(wrap(models, data["features"]))
        train_std = {k: float(data["frames"]["train"][k].std(ddof=0)) for k in RAW}
        te = data["frames"]["test"]
        for lev in NOISE:
            tn = noisy_test(data, lev, 123 + seed, train_std, eng)
            for name, a in ad.items():
                pred = a.predict_df(tn)
                m = regression_metrics(te["rop_mh"].to_numpy(), pred)
                rows.append({"seed": seed, "model": name, "noise_pct": lev,
                             "RMSE": m["RMSE"], "R2": m["R2"]})
        logger.info("noise seed %d done", seed)
    pd.DataFrame(rows).to_csv(os.path.join(LOG, "v3_noise_raw.csv"), index=False)
    logger.info("noise done")


def main():
    global logger
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["sk", "nn", "noise"], required=True)
    a = p.parse_args()
    logger = setup_logger(f"v3_{a.stage}", LOG, f"v3_{a.stage}.log")
    cfg = load_config(os.path.join("configs", "config.yaml"))
    cm.logger = logger
    {"sk": stage_sk, "nn": stage_nn, "noise": stage_noise}[a.stage](cfg)


if __name__ == "__main__":
    main()
