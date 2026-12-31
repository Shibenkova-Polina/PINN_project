"""v7: деревья с линейными моделями в листьях (LightGBM linear_tree) — экстраполяция по WOB.

Идея: обычные деревья (RF/GB) предсказывают константу за пределами обучающего диапазона WOB;
линейные листья продолжают линейный тренд. Монотонность по WOB (возрастание) — физическое
ограничение (ROP не убывает с нагрузкой в рабочем диапазоне), включается как опция.
Признак физического закона (из v6) — опция. Выбор конфигурации ТОЛЬКО по валидации (3 seed).
Тест extrap — 5 seed, одна выбранная конфигурация на каждый вариант.
"""
import itertools, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import numpy as np, pandas as pd
import lightgbm as lgb
import v6_physics_rf as v6
from utils import regression_metrics

LOG = v6.LOG
FEATS = v6.FEATS

def make_X(df, law, use_law):
    X = df[FEATS].to_numpy(float)
    if use_law:
        X = np.column_stack([X, v6.law_log(law, df)])
    return X

def fit_predict(tr, evals, law, use_law, linear, leaves, l2, mono, seed):
    X = make_X(tr, law, use_law)
    mc = None
    if mono:
        mc = [1 if f == "wob_kN" else 0 for f in FEATS] + ([0] if use_law else [])
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=leaves, min_child_samples=20,
                          reg_lambda=l2, linear_tree=linear, linear_lambda=1.0 if linear else 0.0,
                          monotone_constraints=mc, subsample=0.8, subsample_freq=1,
                          colsample_bytree=1.0, random_state=seed, verbose=-1, n_jobs=2)
    m.fit(X, tr["rop_mh"].to_numpy(float))
    return [m.predict(make_X(d, law, use_law)) for d in evals]

GRID = list(itertools.product([False, True], [False, True], [15, 31], [0.0, 1.0], [False, True], [False, True]))
# (use_law, linear, leaves, l2, mono, _unused) -> последний элемент оставлен для читаемости, не используется
GRID = [g[:5] for g in GRID]
GRID = sorted(set(GRID))

if __name__ == "__main__":
    tune = []
    for seed in [42, 43, 44]:
        d = v6.prepare_datasets(v6.extrap_cfg(seed))
        tr, va = d["frames"]["train"], d["frames"]["val"]
        law = v6.fit_law(tr)
        for use_law, linear, leaves, l2, mono in GRID:
            pv, = fit_predict(tr, [va], law, use_law, linear, leaves, l2, mono, seed)
            tune.append({"use_law": use_law, "linear": linear, "leaves": leaves, "l2": l2, "mono": mono,
                         "seed": seed, "val_RMSE": regression_metrics(va["rop_mh"].to_numpy(), pv)["RMSE"]})
    tune = pd.DataFrame(tune)
    g = tune.groupby(["use_law", "linear", "leaves", "l2", "mono"]).val_RMSE.mean().reset_index().sort_values("val_RMSE")
    g.to_csv(os.path.join(LOG, "v7_tuning_val.csv"), index=False)
    print(g.head(10).to_string(), flush=True)
    best = {}
    for name, sel in {"lgb_plain": (g.linear == False), "lgb_linear": (g.linear == True)}.items():
        b = g[sel].iloc[0]
        best[name] = {k: (bool(b[k]) if k in ("use_law", "linear", "mono") else float(b[k]) if k == "l2" else int(b[k])) for k in ["use_law", "linear", "leaves", "l2", "mono"]}
    # безусловный лучший по валидации
    b = g.iloc[0]
    best["lgb_best_val"] = {k: (bool(b[k]) if k in ("use_law", "linear", "mono") else float(b[k]) if k == "l2" else int(b[k])) for k in ["use_law", "linear", "leaves", "l2", "mono"]}
    json.dump(best, open(os.path.join(LOG, "v7_selected.json"), "w"), indent=1)
    print(best, flush=True)
    res = []
    for seed in [42, 43, 44, 45, 46]:
        d = v6.prepare_datasets(v6.extrap_cfg(seed))
        tr, te = d["frames"]["train"], d["frames"]["test"]
        law = v6.fit_law(tr)
        for name, p in best.items():
            pt, = fit_predict(tr, [te], law, p["use_law"], p["linear"], p["leaves"], p["l2"], p["mono"], seed)
            m = regression_metrics(te["rop_mh"].to_numpy(), pt)
            res.append({"model": name, "seed": seed, "test_RMSE": m["RMSE"], "test_R2": m["R2"]})
    df = pd.DataFrame(res); df.to_csv(os.path.join(LOG, "v7_extrap_raw.csv"), index=False)
    print(df.groupby("model").test_RMSE.agg(["mean", "std"]).round(3).to_string(), flush=True)
