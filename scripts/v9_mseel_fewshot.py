"""v9: калибровка на малых данных на новой скважине (MSEEL, leave-one-well-out).

Сценарий: новая скважина, мало размеченных точек k. Сравниваются:
  rf_zero      — RF, обученный на остальных скважинах (без адаптации);
  rf_pooled    — RF на остальных скважинах + k точек новой скважины;
  rf_local     — RF только на k точках новой скважины;
  law_zero     — физический закон, подогнанный на остальных скважинах;
  law_recal    — закон, перекалиброванный на k точках (старт с law_zero).
Метрика: RMSE на остальных точках новой скважины (не участвовавших в адаптации).
Сид: 5 (выбор k-точек). k ∈ {20, 100}.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from sklearn.ensemble import RandomForestRegressor

DF = pd.read_csv(os.path.join("data", "external", "mseel.csv"))
DF = DF[(DF.rop_mh > 0) & (DF.wob_kN > 0) & (DF.rpm > 0)].copy()
WELLS = sorted(DF.well.unique())
FE = ["wob_kN", "rpm", "tob_kNm", "db_m"]


def fit_law(d, p0=None):
    x = d.wob_kN.to_numpy() / d.db_m.to_numpy(); r = d.rpm.to_numpy(); y = np.log(d.rop_mh.to_numpy())
    def res(p):
        c, g, a, lw = p
        return c + g * np.log(r) + a * np.log(x) - np.log(x ** a + np.exp(lw)) - y
    p0 = [0, 0.5, 1.0, 0.0] if p0 is None else p0
    return least_squares(res, p0, bounds=([-50, 0, 0.05, -20], [50, 1.5, 3, 20]), max_nfev=400).x


def law_pred(p, d):
    c, g, a, lw = p
    x = d.wob_kN.to_numpy() / d.db_m.to_numpy(); r = d.rpm.to_numpy()
    return np.exp(c + g * np.log(r) + a * np.log(x) - np.log(x ** a + np.exp(lw)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


rows = []
for well in WELLS:
    tr_all = DF[DF.well != well]
    te_all = DF[DF.well == well]
    law0 = fit_law(tr_all)
    for k in [20, 100]:
        for seed in [42, 43, 44, 45, 46]:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(te_all))
            adapt, rest = te_all.iloc[idx[:k]], te_all.iloc[idx[k:]]
            y = rest.rop_mh.to_numpy()
            # RF на логарифме ROP
            rf0 = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=1.0, random_state=seed, n_jobs=2)
            rf0.fit(tr_all[FE].to_numpy(), np.log(tr_all.rop_mh.to_numpy()))
            p_zero = np.exp(rf0.predict(rest[FE].to_numpy()))
            pooled = pd.concat([tr_all, adapt])
            rf1 = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=1.0, random_state=seed, n_jobs=2)
            rf1.fit(pooled[FE].to_numpy(), np.log(pooled.rop_mh.to_numpy()))
            p_pool = np.exp(rf1.predict(rest[FE].to_numpy()))
            rf2 = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=1.0, random_state=seed, n_jobs=2)
            rf2.fit(adapt[FE].to_numpy(), np.log(adapt.rop_mh.to_numpy()))
            p_loc = np.exp(rf2.predict(rest[FE].to_numpy()))
            p_lz = law_pred(law0, rest)
            law1 = fit_law(adapt, p0=law0)
            p_lr = law_pred(law1, rest)
            for name, p in [("rf_zero", p_zero), ("rf_pooled", p_pool), ("rf_local", p_loc),
                            ("law_zero", p_lz), ("law_recal", p_lr)]:
                rows.append({"holdout": well, "k": k, "seed": seed, "model": name, "RMSE": rmse(y, p)})
    print("done", well, flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join("results", "logs", "v9_mseel_fewshot_raw.csv"), index=False)
print(df.groupby(["k", "model"]).RMSE.mean().round(2).to_string())
