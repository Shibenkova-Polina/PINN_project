"""v11: дополнительные проверки (протокол extrap, Volve, 5 seed).

Пункт 2 — многофакторный бейзлайн в духе Бурґойна–Янга (1974): логлинейная регрессия по ln ROP с глубиной,
  ln(WOB/Db), ln(RPM), ln(TOB), квадратом ln(WOB/Db) и взаимодействием ln RPM × ln WOB (OLS на train).
Пункт 3 — парный бутстрэп по точкам теста (2000 повторов) и поправка Холма по сравнениям с RF; 
  p-значения по seed (парный t-тест) тоже с поправкой Холма.
Пункт 4 — сплит-конформные интервалы (калибровка на val, уровень 90%) и покрытие на тесте экстраполяции.
Модели: rf, by (Бурґойн–Янг-подобная), hybrid (HybridPINN v2), seresnet (без физики).
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import numpy as np, pandas as pd
from scipy import stats
import v6_physics_rf as v6
import evaluate as ev
from data_loader import prepare_datasets
from utils import regression_metrics

LOG = v6.LOG
RNG = np.random.default_rng(0)

def by_design(d):
    lw = np.log(d.wob_kN.to_numpy(float) / d.db_m.to_numpy(float))
    lr = np.log(d.rpm.to_numpy(float)); lt = np.log(np.maximum(d.tob_kNm.to_numpy(float), 1e-3))
    dep = d.depth_m.to_numpy(float)
    return np.column_stack([np.ones(len(d)), dep, lw, lr, lt, lw ** 2, lr * lw])

def fit_by(tr):
    X = by_design(tr); y = np.log(np.maximum(tr.rop_mh.to_numpy(float), 1e-3))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta

def pred_by(beta, d):
    return np.exp(by_design(d) @ beta)

def holm(pvals):
    p = np.asarray(pvals); order = np.argsort(p); m = len(p); adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

if __name__ == "__main__":
    preds = []   # (model, seed, split, y, pred)
    for seed in [42, 43, 44, 45, 46]:
        cfg = v6.extrap_cfg(seed)
        d = prepare_datasets(cfg)
        tr, va, te = d["frames"]["train"], d["frames"]["val"], d["frames"]["test"]
        for split, fr in [("val", va), ("test", te)]:
            preds.append(pd.DataFrame({"model": "y", "seed": seed, "split": split, "y": fr.rop_mh.to_numpy(float), "pred": np.nan}))
        rf = v6.fit_variant(tr, v6.fit_law(tr), "base", 5, 1.0, seed)
        beta = fit_by(tr)
        law = v6.fit_law(tr)
        for name in ["rf", "by", "hybrid", "seresnet"]:
            for split, fr in [("val", va), ("test", te)]:
                if name == "rf":
                    p = rf.predict(fr[v6.FEATS].to_numpy(float))
                elif name == "by":
                    p = pred_by(beta, fr)
                else:
                    run = f"results/models/extrap_final_{'hybrid' if name == 'hybrid' else 'seresnet'}_s{seed}"
                    model = ev.load_pinn_from_run(run, d)
                    arr = ev.dataset_arrays(d["datasets"]["val" if split == "val" else "test"])
                    p = ev.predict_torch(model, arr)
                preds.append(pd.DataFrame({"model": name, "seed": seed, "split": split,
                                           "y": fr.rop_mh.to_numpy(float), "pred": np.asarray(p, float)}))
        print("seed", seed, "done", flush=True)
    P = pd.concat(preds, ignore_index=True)
    P = P[P.model != "y"]
    P.to_csv(os.path.join(LOG, "v11_predictions.csv"), index=False)

    # ---- пункт 2: сравнение моделей на тесте
    T = P[P.split == "test"]
    rm = T.groupby(["model", "seed"]).apply(lambda g: np.sqrt(np.mean((g.y - g.pred) ** 2))).rename("RMSE").reset_index()
    summ = rm.groupby("model").RMSE.agg(["mean", "std"]).round(3)
    summ.to_csv(os.path.join(LOG, "v11_test_summary.csv"))
    print(summ.to_string(), flush=True)

    # ---- пункт 3: парный бутстрэп по точкам теста (per seed) и парный t-тест по seed + Holm
    rows = []
    for m in ["by", "hybrid", "seresnet"]:
        diffs_boot, diffs_seed = [], []
        for seed in [42, 43, 44, 45, 46]:
            a = T[(T.model == m) & (T.seed == seed)]; b = T[(T.model == "rf") & (T.seed == seed)]
            ea = (a.y.to_numpy() - a.pred.to_numpy()) ** 2; eb = (b.y.to_numpy() - b.pred.to_numpy()) ** 2
            n = len(ea); idx = RNG.integers(0, n, size=(2000, n))
            bd = np.sqrt(ea[idx].mean(1)) - np.sqrt(eb[idx].mean(1))
            diffs_boot.append(bd)
            diffs_seed.append(np.sqrt(ea.mean()) - np.sqrt(eb.mean()))
        allb = np.concatenate(diffs_boot)
        dm = np.array(diffs_seed)
        rows.append({"model": m, "mean_diff_vs_RF": dm.mean(), "boot95_lo": np.percentile(allb, 2.5),
                     "boot95_hi": np.percentile(allb, 97.5), "t_p": stats.ttest_1samp(dm, 0).pvalue})
    R = pd.DataFrame(rows)
    R["t_p_holm"] = holm(R.t_p.to_numpy())
    R.to_csv(os.path.join(LOG, "v11_vs_rf_holm.csv"), index=False)
    print(R.round(4).to_string(), flush=True)

    # ---- пункт 4: сплит-конформные интервалы (калибровка на val, 90%) и покрытие на тесте
    rows = []
    for m in ["rf", "by", "hybrid", "seresnet"]:
        covs, widths = [], []
        for seed in [42, 43, 44, 45, 46]:
            v = P[(P.model == m) & (P.seed == seed) & (P.split == "val")]
            t = P[(P.model == m) & (P.seed == seed) & (P.split == "test")]
            score = np.abs(v.y.to_numpy() - v.pred.to_numpy())
            n = len(score); q = np.quantile(score, min(1.0, np.ceil((n + 1) * 0.9) / n))
            lo, hi = t.pred.to_numpy() - q, t.pred.to_numpy() + q
            covs.append(np.mean((t.y.to_numpy() >= lo) & (t.y.to_numpy() <= hi)))
            widths.append(2 * q)
        rows.append({"model": m, "coverage_test_mean": np.mean(covs), "coverage_sd": np.std(covs, ddof=1),
                     "half_width_mean": np.mean(widths)})
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(LOG, "v11_conformal.csv"), index=False)
    print(C.round(3).to_string(), flush=True)
    print("v11 done", flush=True)
