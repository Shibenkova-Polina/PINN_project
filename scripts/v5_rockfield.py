"""v5: PINN с полем прочности породы CCS(глубина) внутри закона скорости.

ROP = G * RPM^gamma * WOB^a/(WOB^a+Wh^a) / CCS(depth) * exp(поправка, ограниченная tanh)
- CCS(depth) = CCS_const * exp(rock_net(depth)) — свойство породы, не зависит от WOB/RPM;
- WOB и RPM входят только через физически монотонные члены (насыщение Хилла, степень по RPM).
Контроль: та же модель без поля породы (rock_field=False). Trees — с теми же 10 признаками.

Выбор конфигураций: ТОЛЬКО по валидации (протокол extrap, 3 seed), сетка bound x w_mse.
Тест: extrap 5 seed; дефицит данных (iid) 100/20/5% — 3 seed с выбранными конфигурациями.
"""
import copy, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import itertools
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
import compare_models as cm
from data_loader import prepare_datasets
from train import load_config, train_model
from utils import regression_metrics, setup_logger

LOG = os.path.join(ROOT, "results", "logs")
logger = setup_logger("v5", LOG, "v5.log"); cm.logger = logger
cfg0 = load_config(os.path.join("configs", "config.yaml"))
FEATS = cfg0["data"]["features"] + ["depth_m"]

def ncfg(seed, rock, bound, w_mse, split=None):
    c = cm.hybrid_cfg(cfg0, "hill", bound, w_mse, seed=seed)
    c["data"]["features"] = FEATS
    c["model"]["rock_field"] = rock
    if split: c["data"]["split_mode"] = split
    return c

def tree_models(seed):
    return {"rf": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=1.0, random_state=seed, n_jobs=2),
            "gb": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8, random_state=seed)}

def tree_eval(data, seed):
    out = {}
    tr, va, te = data["frames"]["train"], data["frames"]["val"], data["frames"]["test"]
    for name, m in tree_models(seed).items():
        m.fit(tr[FEATS].to_numpy(), tr.rop_mh.to_numpy())
        out[name] = (regression_metrics(va.rop_mh.to_numpy(), m.predict(va[FEATS].to_numpy()))["RMSE"],
                     regression_metrics(te.rop_mh.to_numpy(), m.predict(te[FEATS].to_numpy()))["RMSE"])
    return out

def val_rmse_of(run_dir):
    h = pd.read_csv(os.path.join(run_dir, "history.csv"))
    row = h.loc[h.val_loss.idxmin()]
    return float(row.val_rmse) * float(json.load(open(os.path.join(run_dir, "meta.json")))["stats"]["y_std"])

def stage_tune_and_extrap():
    rows = []
    for rock, bound, w_mse in itertools.product([False, True], [0.0, 0.5], [0.0, 0.05]):
        name = f"{'rock' if rock else 'plain'}_b{bound}_m{w_mse}"
        for seed in [42, 43, 44]:
            res = train_model(ncfg(seed, rock, bound, w_mse, "wob_extrapolation"), f"v5_tune_{name}_s{seed}", logger=logger)
            rows.append({"config": name, "rock": rock, "bound": bound, "w_mse": w_mse, "seed": seed,
                         "val_RMSE": val_rmse_of(res["run_dir"])})
        logger.info("tuned %s", name)
    tune = pd.DataFrame(rows); tune.to_csv(os.path.join(LOG, "v5_tuning_val.csv"), index=False)
    best = {}
    for rock in [False, True]:
        g = tune[tune.rock == rock].groupby(["bound", "w_mse"]).val_RMSE.mean().sort_values()
        best["rock" if rock else "plain"] = {"bound": float(g.index[0][0]), "w_mse": float(g.index[0][1])}
    json.dump(best, open(os.path.join(LOG, "v5_selected.json"), "w"), indent=1)
    logger.info("selected (by val): %s", best)
    # финальный тест extrap, 5 seed
    res_rows = []
    for key, rock in [("plain", False), ("rock", True)]:
        p = best[key]
        for seed in [42, 43, 44, 45, 46]:
            r = train_model(ncfg(seed, rock, p["bound"], p["w_mse"], "wob_extrapolation"), f"v5_extrap_{key}_s{seed}", logger=logger)["metrics"]
            res_rows.append({"model": f"pinn_{key}", "seed": seed, "RMSE": r["RMSE"], "R2": r["R2"]})
    for seed in [42, 43, 44, 45, 46]:
        c = copy.deepcopy(cfg0); c["seed"] = seed; c["data"]["split_mode"] = "wob_extrapolation"; c["data"]["features"] = FEATS
        data = prepare_datasets(c)
        for name, m in tree_models(seed).items():
            m.fit(data["frames"]["train"][FEATS].to_numpy(), data["frames"]["train"].rop_mh.to_numpy())
            te = data["frames"]["test"]
            met = regression_metrics(te.rop_mh.to_numpy(), m.predict(te[FEATS].to_numpy()))
            res_rows.append({"model": name, "seed": seed, "RMSE": met["RMSE"], "R2": met["R2"]})
    df = pd.DataFrame(res_rows); df.to_csv(os.path.join(LOG, "v5_extrap_raw.csv"), index=False)
    logger.info("extrap:\n%s", df.groupby("model").RMSE.agg(["mean", "std"]).to_string())
    return best

def stage_scarcity(best):
    rows = []
    for frac in [1.0, 0.2, 0.05]:
        for seed in [42, 43, 44]:
            c0 = copy.deepcopy(cfg0); c0["seed"] = seed; c0["data"]["features"] = FEATS
            data = prepare_datasets(c0, train_fraction=frac)
            for name, m in tree_models(seed).items():
                m.fit(data["frames"]["train"][FEATS].to_numpy(), data["frames"]["train"].rop_mh.to_numpy())
                te = data["frames"]["test"]
                met = regression_metrics(te.rop_mh.to_numpy(), m.predict(te[FEATS].to_numpy()))
                rows.append({"fraction": frac, "seed": seed, "model": name, "RMSE": met["RMSE"]})
            for key, rock in [("plain", False), ("rock", True)]:
                p = best[key]
                r = train_model(ncfg(seed, rock, p["bound"], p["w_mse"]), f"v5_scar{str(frac).replace('.','')}_{key}_s{seed}",
                                fraction=frac, logger=logger)["metrics"]
                rows.append({"fraction": frac, "seed": seed, "model": f"pinn_{key}", "RMSE": r["RMSE"]})
        pd.DataFrame(rows).to_csv(os.path.join(LOG, "v5_scarcity_raw.csv"), index=False)
        logger.info("scarcity %.2f done", frac)

if __name__ == "__main__":
    best = stage_tune_and_extrap()
    stage_scarcity(best)
    logger.info("v5 done")
