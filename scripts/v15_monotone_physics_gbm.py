"""v15 (пункт 1 плана): градиентный бустинг с монотонными ограничениями и физическим признаком.

Протокол: Volve, экстраполяция по WOB (train <= q50, val q50-q70, test >= q85), как в v2.
Сравниваются конфигурации LightGBM (аналог XGBoost с monotone_constraints; XGBoost в проекте не установлен):
  mono   : 'wob'      — монотонно по нагрузке (как в v7);
           'wob+rpm'  — монотонно по нагрузке и по оборотам (новое);
  law    : добавлен ли признак закона Хилла, подогнанного на train (log-скорость);
           если признак добавлен и включена монотонность, по нему тоже ставится возрастание.
Гиперпараметры (листья 15/31) выбираются ТОЛЬКО по валидации (3 seed: 42, 43, 44).
Тест — 5 seed (42–46) для выбранной конфигурации и для двух эталонов: случайный лес (протокол v2)
и LightGBM без монотонности и без признака (v7 lgb_plain без ограничений).

Выход: results/logs/v15_tuning_val.csv, v15_selected.json, v15_extrap_raw.csv
"""
import itertools, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
import v6_physics_rf as v6
from utils import regression_metrics

LOG = v6.LOG
FEATS = v6.FEATS


def make_X(df, law, use_law):
    X = df[FEATS].to_numpy(float)
    if use_law:
        X = np.column_stack([X, v6.law_log(law, df)])
    return X


def mono_vector(mono, use_law):
    mc = [1 if f == "wob_kN" else (1 if (mono == "wob+rpm" and f == "rpm") else 0) for f in FEATS]
    if use_law:
        mc.append(1 if mono in ("wob", "wob+rpm") else 0)
    return mc


def fit_predict(tr, evals, law, cfg, seed):
    use_law, mono, leaves = cfg["law"], cfg["mono"], cfg["leaves"]
    X = make_X(tr, law, use_law)
    mc = mono_vector(mono, use_law) if mono != "none" else None
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=leaves, min_child_samples=20,
                          reg_lambda=1.0, monotone_constraints=mc, subsample=0.8, subsample_freq=1,
                          colsample_bytree=1.0, random_state=seed, verbose=-1, n_jobs=2)
    m.fit(X, tr["rop_mh"].to_numpy(float))
    return [m.predict(make_X(d, law, use_law)) for d in evals]


def rf_predict(tr, evals, seed):
    m = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=1.0,
                              random_state=seed, n_jobs=2)
    m.fit(tr[FEATS].to_numpy(float), tr["rop_mh"].to_numpy(float))
    return [m.predict(d[FEATS].to_numpy(float)) for d in evals]


GRID = [{"law": l, "mono": mo, "leaves": lv}
        for l, mo, lv in itertools.product([False, True], ["wob", "wob+rpm"], [15, 31])]
# эталоны: без ограничений и без признака
REF = {"lgb_unconstrained": {"law": False, "mono": "none", "leaves": 15}}

if __name__ == "__main__":
    tune = []
    for seed in [42, 43, 44]:
        d = v6.prepare_datasets(v6.extrap_cfg(seed))
        tr, va = d["frames"]["train"], d["frames"]["val"]
        law = v6.fit_law(tr)
        for cfg in GRID:
            pv, = fit_predict(tr, [va], law, cfg, seed)
            tune.append({**cfg, "seed": seed, "val_RMSE": regression_metrics(va["rop_mh"].to_numpy(), pv)["RMSE"]})
    tune = pd.DataFrame(tune)
    g = tune.groupby(["law", "mono", "leaves"]).val_RMSE.mean().reset_index().sort_values("val_RMSE")
    g.to_csv(os.path.join(LOG, "v15_tuning_val.csv"), index=False)
    print(g.to_string(), flush=True)
    best = g.iloc[0]
    sel = {"law": bool(best["law"]), "mono": str(best["mono"]), "leaves": int(best["leaves"])}
    json.dump({"selected_monotone_physics": sel, **REF}, open(os.path.join(LOG, "v15_selected.json"), "w"), indent=1)
    print("selected:", sel, flush=True)

    res = []
    for seed in [42, 43, 44, 45, 46]:
        d = v6.prepare_datasets(v6.extrap_cfg(seed))
        tr, te = d["frames"]["train"], d["frames"]["test"]
        law = v6.fit_law(tr)
        y = te["rop_mh"].to_numpy(float)
        models = {"rf_v2": rf_predict(tr, [te], seed)[0],
                  "lgb_monotone_physics": fit_predict(tr, [te], law, sel, seed)[0],
                  "lgb_unconstrained": fit_predict(tr, [te], law, REF["lgb_unconstrained"], seed)[0]}
        for name, p in models.items():
            m = regression_metrics(y, p)
            res.append({"model": name, "seed": seed, "test_RMSE": m["RMSE"], "test_R2": m["R2"]})
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(LOG, "v15_extrap_raw.csv"), index=False)
    print(df.groupby("model").test_RMSE.agg(["mean", "std"]).round(3).to_string(), flush=True)
