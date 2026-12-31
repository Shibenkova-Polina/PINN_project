"""v6: физически-информированные случайные леса (Physics-informed RF).

Физика подаётся в RF тремя способами (все подгонки закона — только по обучающей выборке):
  base        — RF на 9 признаках, цель ROP (контроль);
  feat        — + признак log ROP_law(WOB, RPM, Db), где ROP_law — подогнанный закон
                log ROP = c + g*log RPM + a*log x - log(x^a + Wh^a), x = WOB/Db (Hill-форма);
  resid       — RF учит остаток log ROP - log ROP_law; прогноз exp(log ROP_law + lam*f_RF);
  feat_resid  — признак + остаток.
Штраф (при выборе конфигурации, не в обучении деревьев):
  score = RMSE_val + mu * mean(max(0, CCS - MSE_Teale(pred))), mu in {0, 1}.
Сетка (leaf, mf, lam, mu) выбирается ТОЛЬКО по валидации; тест — один раз для выбранной конфигурации.

Протоколы: extrap (Volve, основной; выбор по val, тест 5 seed), scarcity (iid, 100/20/5%, 3 seed),
transfer (MSEEL leave-one-well-out, 3 seed). Гиперпараметры переносятся из extrap.
Запуск: python scripts/v6_physics_rf.py
"""
import copy, itertools, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); os.chdir(ROOT)
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from data_loader import prepare_datasets
from train import load_config
from utils import regression_metrics, setup_logger

LOG = os.path.join(ROOT, "results", "logs")
logger = setup_logger("v6", LOG, "v6.log")
CFG = load_config(os.path.join("configs", "config.yaml"))
FEATS = CFG["data"]["features"]
MSEEL_WELLS = ["MIP-3H-Bottom", "MIP-5H-Bottom", "MIP-3H-Top", "MIP-5H-Top", "MIP-SW"]
VARIANTS = ["base", "feat", "resid", "feat_resid"]
LEAF, MF, LAM, MU = [5, 20], [0.5, 1.0], [0.5, 1.0], [0.0, 1.0]


def _x(df):
    return np.maximum(df["wob_kN"].to_numpy(float), 1e-3) / np.maximum(df["db_m"].to_numpy(float), 1e-3)


def fit_law(df):
    x, r = _x(df), np.maximum(df["rpm"].to_numpy(float), 1e-3)
    y = np.log(np.maximum(df["rop_mh"].to_numpy(float), 1e-3))
    def res(p):
        c, g, a, lw = p
        return c + g * np.log(r) + a * np.log(x) - np.log(x ** a + np.exp(lw)) - y
    sol = least_squares(res, [0.0, 0.5, 1.0, 0.0], bounds=([-50, 0, 0.05, -20], [50, 1.5, 3, 20]))
    return sol.x


def law_log(p, df):
    c, g, a, lw = p
    x, r = _x(df), np.maximum(df["rpm"].to_numpy(float), 1e-3)
    return c + g * np.log(r) + a * np.log(x) - np.log(x ** a + np.exp(lw))


def mse_teale(df, rop):
    db = np.maximum(df["db_m"].to_numpy(float), 1e-3)
    ab = np.pi * db ** 2 / 4
    wob, rpm, tob = df["wob_kN"].to_numpy(float), df["rpm"].to_numpy(float), df["tob_kNm"].to_numpy(float)
    return (wob * 1000 / ab + 120 * np.pi * rpm * tob * 1000 / (ab * (np.maximum(rop, 0) + 1e-6))) / 1e6


def design(df, law, variant):
    X = df[FEATS].to_numpy(float)
    if variant in ("feat", "feat_resid"):
        X = np.column_stack([X, law_log(law, df)])
    return X


def fit_variant(tr, law, variant, leaf, mf, seed):
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=leaf, max_features=mf,
                               random_state=seed, n_jobs=2)
    X = design(tr, law, variant)
    if variant in ("resid", "feat_resid"):
        rf.fit(X, np.log(np.maximum(tr["rop_mh"].to_numpy(float), 1e-3)) - law_log(law, tr))
    else:
        rf.fit(X, tr["rop_mh"].to_numpy(float))
    return rf


def predict(rf, df, law, variant, lam):
    f = rf.predict(design(df, law, variant))
    if variant in ("resid", "feat_resid"):
        return np.exp(law_log(law, df) + lam * f)
    return f


def run_one(tr, va, te, variant, leaf, mf, seed, ccs):
    """Возвращает список строк по всем lam и mu (val), + тест для тех же настроек."""
    law = fit_law(tr)
    rf = fit_variant(tr, law, variant, leaf, mf, seed)
    lams = LAM if variant in ("resid", "feat_resid") else [1.0]
    out = []
    for lam in lams:
        pv = predict(rf, va, law, variant, lam)
        pt = predict(rf, te, law, variant, lam)
        rmse_v = regression_metrics(va["rop_mh"].to_numpy(), pv)["RMSE"]
        pen = float(np.mean(np.maximum(0, ccs - mse_teale(va, pv))))
        rmse_t = regression_metrics(te["rop_mh"].to_numpy(), pt)["RMSE"]
        out.append({"variant": variant, "leaf": leaf, "mf": mf, "lam": lam, "seed": seed,
                    "val_RMSE": rmse_v, "val_pen": pen, "test_RMSE": rmse_t,
                    "test_R2": regression_metrics(te["rop_mh"].to_numpy(), pt)["R2"]})
    return out


def frames(cfg, fraction=1.0):
    return prepare_datasets(cfg, train_fraction=fraction)["frames"], prepare_datasets(cfg, train_fraction=fraction)["stats"]["ccs"]


def extrap_cfg(seed):
    c = copy.deepcopy(CFG); c["seed"] = seed; c["data"]["split_mode"] = "wob_extrapolation"; return c


def stage_extrap():
    # 1) выбор конфигурации по валидации (3 seed), тест не используется
    tune = []
    for seed in [42, 43, 44]:
        d = prepare_datasets(extrap_cfg(seed))
        tr, va, te, ccs = d["frames"]["train"], d["frames"]["val"], d["frames"]["test"], d["stats"]["ccs"]
        for v, leaf, mf in itertools.product(VARIANTS, LEAF, MF):
            for row in run_one(tr, va, te, v, leaf, mf, seed, ccs):
                row.pop("test_RMSE"); row.pop("test_R2"); tune.append(row)
        logger.info("tune seed %d done", seed)
    tune = pd.DataFrame(tune)
    tune["score"] = tune.val_RMSE + tune.mu_pen if False else tune.val_RMSE
    g = tune.groupby(["variant", "leaf", "mf", "lam"]).agg(val_RMSE=("val_RMSE", "mean"), val_pen=("val_pen", "mean")).reset_index()
    tune_all = []
    for mu in MU:
        gg = g.copy(); gg["mu"] = mu; gg["score"] = gg.val_RMSE + mu * gg.val_pen; tune_all.append(gg)
    g = pd.concat(tune_all)
    g.to_csv(os.path.join(LOG, "v6_tuning_val.csv"), index=False)
    best = {}
    for v in VARIANTS:
        bv = g[g.variant == v].sort_values("score").iloc[0]
        best[v] = {"leaf": int(bv.leaf), "mf": float(bv.mf), "lam": float(bv.lam), "mu": float(bv.mu)}
    # чистый RF (контроль) отбирается тем же правилом, mu=0
    best["base_mu0"] = best["base"].copy()
    import json
    json.dump(best, open(os.path.join(LOG, "v6_selected.json"), "w"), indent=1)
    logger.info("selected: %s", best)

    # 2) финальный тест extrap, 5 seed; каждой конфигурации — свои настройки (mu не влияет на обучение)
    res = []
    for seed in [42, 43, 44, 45, 46]:
        d = prepare_datasets(extrap_cfg(seed))
        tr, va, te, ccs = d["frames"]["train"], d["frames"]["val"], d["frames"]["test"], d["stats"]["ccs"]
        for v in VARIANTS:
            p = best[v]
            for row in run_one(tr, va, te, v, p["leaf"], p["mf"], seed, ccs):
                if row["lam"] == p["lam"]:
                    row["model"] = v; row["mu"] = p["mu"]; res.append(row)
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(LOG, "v6_extrap_raw.csv"), index=False)
    logger.info("extrap test:\n%s", df.groupby("model").test_RMSE.agg(["mean", "std"]).round(3).to_string())
    return best


def stage_scarcity(best):
    rows = []
    for frac in [1.0, 0.2, 0.05]:
        for seed in [42, 43, 44]:
            c = copy.deepcopy(CFG); c["seed"] = seed
            d = prepare_datasets(c, train_fraction=frac)
            tr, va, te, ccs = d["frames"]["train"], d["frames"]["val"], d["frames"]["test"], d["stats"]["ccs"]
            for v in VARIANTS:
                p = best[v]
                for row in run_one(tr, va, te, v, p["leaf"], p["mf"], seed, ccs):
                    if row["lam"] == p["lam"]:
                        rows.append({"fraction": frac, "seed": seed, "model": v, "RMSE": row["test_RMSE"]})
        logger.info("scarcity %.2f done", frac)
    pd.DataFrame(rows).to_csv(os.path.join(LOG, "v6_scarcity_raw.csv"), index=False)


def stage_transfer(best):
    rows = []
    for well in MSEEL_WELLS:
        for seed in [42, 43, 44]:
            c = copy.deepcopy(CFG); c["seed"] = seed
            c["data"]["processed_file"] = os.path.join("data", "external", "mseel.csv")
            c["data"]["split_mode"] = "holdout_well"; c["data"]["test_well"] = well
            d = prepare_datasets(c)
            tr, va, te, ccs = d["frames"]["train"], d["frames"]["val"], d["frames"]["test"], d["stats"]["ccs"]
            for v in VARIANTS:
                p = best[v]
                for row in run_one(tr, va, te, v, p["leaf"], p["mf"], seed, ccs):
                    if row["lam"] == p["lam"]:
                        rows.append({"holdout": well, "seed": seed, "model": v, "RMSE": row["test_RMSE"]})
        logger.info("transfer %s done", well)
    pd.DataFrame(rows).to_csv(os.path.join(LOG, "v6_transfer_raw.csv"), index=False)


if __name__ == "__main__":
    best = stage_extrap()
    stage_scarcity(best)
    stage_transfer(best)
    logger.info("v6 done")
