"""v4: проверка объединений PINN и деревьев на уже обученных моделях.

Протоколы: extrap (Volve, вложенная валидация, 5 seed, фиксированное разбиение),
scarcity 100% / 20% / 5% (Volve iid, 3 seed, разбиение зависит от seed).
Для каждого (протокол, seed): прогнозы на val и test для
  rf, gb, hgb_mono (монотонное по WOB и RPM дерево), hybrid (PINN из v2/v3).
Смеси PINN с деревом и ансамбль PINN по seed: веса выбираются ТОЛЬКО по val.
"""
import copy, os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); os.chdir(ROOT)
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, HistGradientBoostingRegressor
import evaluate as ev
from data_loader import prepare_datasets
from train import load_config
from utils import regression_metrics

LOG = os.path.join(ROOT, "results", "logs")
SEL = json.load(open(os.path.join(LOG, "v2_selected_extrap.json")))
cfg0 = load_config(os.path.join("configs", "config.yaml"))

def trees(feats, seed):
    mono = [1 if f in ("wob_kN", "rpm") else 0 for f in feats]
    return {
        "rf": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=1.0, random_state=seed, n_jobs=2),
        "gb": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8, random_state=seed),
        "hgb_mono": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                  l2_regularization=1.0, monotonic_cst=mono, random_state=seed),
    }

def run(proto, seed, frac=None, run_dir=None):
    c = copy.deepcopy(cfg0); c["seed"] = seed
    if proto == "extrap":
        c["data"]["split_mode"] = "wob_extrapolation"
        data = prepare_datasets(c)
    else:
        data = prepare_datasets(c, train_fraction=frac)
    feats = data["features"]; tr, va, te = data["frames"]["train"], data["frames"]["val"], data["frames"]["test"]
    out = {"y_val": va.rop_mh.to_numpy(), "y_test": te.rop_mh.to_numpy()}
    for name, m in trees(feats, seed).items():
        m.fit(tr[feats].to_numpy(), tr.rop_mh.to_numpy())
        out[f"{name}_val"] = m.predict(va[feats].to_numpy()); out[f"{name}_test"] = m.predict(te[feats].to_numpy())
    ad = ev.TorchAdapter(ev.load_pinn_from_run(run_dir, data), data["stats"], feats)
    out["hybrid_val"] = ad.predict_df(va); out["hybrid_test"] = ad.predict_df(te)
    # контроль: та же архитектура без физики
    rd_d = run_dir.replace("hybrid", "seresnet")
    ad2 = ev.TorchAdapter(ev.load_pinn_from_run(rd_d, data), data["stats"], feats)
    out["seresnet_val"] = ad2.predict_df(va); out["seresnet_test"] = ad2.predict_df(te)
    return out

def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))

def blend_select(d, a, b):
    """w*a + (1-w)*b, w по val."""
    best = None
    for w in np.linspace(0, 1, 21):
        v = rmse(d["y_val"], w * d[f"{a}_val"] + (1 - w) * d[f"{b}_val"])
        if best is None or v < best[0]: best = (v, w)
    w = best[1]
    return w, rmse(d["y_test"], w * d[f"{a}_test"] + (1 - w) * d[f"{b}_test"])

if __name__ == "__main__":
    rows, store = [], {}
    jobs = [("extrap", s, None, f"results/models/extrap_final_hybrid_s{s}") for s in [42, 43, 44, 45, 46]]
    for frac, tag in [(1.0, "10"), (0.2, "02"), (0.05, "005")]:
        jobs += [("scar" + tag, s, frac, f"results/models/v3_scar{tag}_hybrid_s{s}") for s in [42, 43, 44]]
    for proto, seed, frac, rd in jobs:
        d = run("extrap" if proto == "extrap" else "iid", seed, frac, rd)
        store[(proto, seed)] = d
        print("done", proto, seed, flush=True)
    for (proto, seed), d in store.items():
        r = {"protocol": proto, "seed": seed}
        for name in ["rf", "gb", "hgb_mono", "hybrid", "seresnet"]:
            r[name] = rmse(d["y_test"], d[f"{name}_test"])
        for a, b in [("hybrid", "rf"), ("seresnet", "rf"), ("hybrid", "hgb_mono")]:
            w, t = blend_select(d, a, b); r[f"{a}+{b}"] = t; r[f"w_{a}_{b}"] = w
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(LOG, "v4_blend_per_seed.csv"), index=False)
    print(df.round(3).to_string())
    from scipy import stats
    for proto in ["scar10", "scar02", "scar005"]:
        sub = df[df.protocol == proto]
        print(proto, "hybrid+rf vs rf:", round((sub["hybrid+rf"] - sub["rf"]).mean(), 3),
              "p=", round(stats.ttest_rel(sub["hybrid+rf"], sub["rf"]).pvalue, 3),
              "| seresnet+rf vs rf:", round((sub["seresnet+rf"] - sub["rf"]).mean(), 3),
              "p=", round(stats.ttest_rel(sub["seresnet+rf"], sub["rf"]).pvalue, 3),
              "| hybrid+rf vs seresnet+rf:", round((sub["hybrid+rf"] - sub["seresnet+rf"]).mean(), 3),
              "p=", round(stats.ttest_rel(sub["hybrid+rf"], sub["seresnet+rf"]).pvalue, 3))
    # ансамбль PINN по 5 seed на extrap (тест совпадает между seed)
    ex = [store[("extrap", s)] for s in [42, 43, 44, 45, 46]]
    ens = {k: np.mean([e[k] for e in ex], axis=0) for k in ["hybrid_val", "hybrid_test", "seresnet_val", "seresnet_test", "rf_val", "rf_test", "hgb_mono_val", "hgb_mono_test"]}
    ens.update({"y_val": ex[0]["y_val"], "y_test": ex[0]["y_test"]})
    print("EXTRAP ensemble-5 hybrid RMSE:", round(rmse(ens["y_test"], ens["hybrid_test"]), 3))
    print("EXTRAP ensemble-5 seresnet RMSE:", round(rmse(ens["y_test"], ens["seresnet_test"]), 3))
    for a, b in [("hybrid", "rf"), ("seresnet", "rf")]:
        w, t = blend_select(ens, a, b); print(f"EXTRAP ensemble {a}+{b}: w={w:.2f} test RMSE={t:.3f}")
    print("EXTRAP rf", round(rmse(ens["y_test"], ens["rf_test"]), 3), "hgb_mono", round(rmse(ens["y_test"], ens["hgb_mono_test"]), 3))
