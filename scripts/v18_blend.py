"""v18, гипотеза 2: вклад физики в смесь с лесом отдельно от эффекта ансамбля (extrap Volve, 5 seed).

Предрегистрация: results/preregistration/v18_model_improvement.md.
A — случайный лес; B — смесь RF и гибрида; C — смесь RF и сети без физики (контроль ансамбля).
Основной вес w = 0.5 (без выбора по данным); вспомогательный — w по валидации.
Аргумент: префикс прогонов гибрида (по умолчанию v18_hill_s; для формы X — v18_X_s). Контроль — v18_ctrl_seresnet_s.
Выход: results/logs/v18_blend_raw.csv, v18_blend_summary.txt.
"""
import copy, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src")); os.chdir(ROOT)
import numpy as np, pandas as pd
from scipy import stats
import evaluate as ev
import v4_blend as v4
from data_loader import prepare_datasets
from train import load_config

LOG = os.path.join(ROOT, "results", "logs")
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "v18_hill_s"   # прогоны гибрида: {PREFIX}{seed}
CTRL = "results/models/v18_ctrl_seresnet_s"                   # контроль без физики: {CTRL}{seed}
SEEDS = [42, 43, 44, 45, 46]
CFG0 = load_config(os.path.join("configs", "config.yaml"))
rmse = v4.rmse

def preds(seed):
    c = copy.deepcopy(CFG0); c["seed"] = seed; c["data"]["split_mode"] = "wob_extrapolation"
    data = prepare_datasets(c)
    feats = data["features"]; tr, va, te = data["frames"]["train"], data["frames"]["val"], data["frames"]["test"]
    out = {"y_val": va.rop_mh.to_numpy(), "y_test": te.rop_mh.to_numpy()}
    rf = v4.trees(feats, seed)["rf"].fit(tr[feats].to_numpy(), tr.rop_mh.to_numpy())
    out["rf_val"], out["rf_test"] = rf.predict(va[feats].to_numpy()), rf.predict(te[feats].to_numpy())
    for key, d in [("hybrid", f"results/models/{PREFIX}{seed}"), ("seresnet", f"{CTRL}{seed}")]:
        ad = ev.TorchAdapter(ev.load_pinn_from_run(d, data), data["stats"], feats)
        out[f"{key}_val"], out[f"{key}_test"] = ad.predict_df(va), ad.predict_df(te)
    return out

rows = []
for seed in SEEDS:
    d = preds(seed)
    y = d["y_test"]
    A = d["rf_test"]; B = 0.5 * d["rf_test"] + 0.5 * d["hybrid_test"]; C = 0.5 * d["rf_test"] + 0.5 * d["seresnet_test"]
    _, tB = v4.blend_select(d, "hybrid", "rf"); _, tC = v4.blend_select(d, "seresnet", "rf")
    rows.append({"seed": seed, "rf": rmse(y, A), "hyb_alone": rmse(y, d["hybrid_test"]), "sr_alone": rmse(y, d["seresnet_test"]),
                 "B_w05": rmse(y, B), "C_w05": rmse(y, C), "B_valw": tB, "C_valw": tC})
    print("seed", seed, "done", flush=True)
df = pd.DataFrame(rows)
tag = PREFIX.replace("results/models/", "").rstrip("_s")
df.to_csv(os.path.join(LOG, f"v18_blend_raw_{tag}.csv"), index=False)

def paired(a, b):
    diff = df[a] - df[b]
    t = stats.ttest_1samp(diff, 0.0)
    return diff.mean(), diff.std(ddof=1), t.pvalue

lines = [f"hybrid={PREFIX}* control={CTRL}*", df.round(3).to_string(index=False), ""]
for name, a, b in [("вклад физики (B-C, w=0.5)", "B_w05", "C_w05"),
                   ("эффект ансамбля (C-A, w=0.5)", "C_w05", "rf"),
                   ("смесь с гибридом против леса (B-A, w=0.5)", "B_w05", "rf"),
                   ("вклад физики (B-C, w по валидации)", "B_valw", "C_valw"),
                   ("смесь с гибридом против леса (B-A, w по валидации)", "B_valw", "rf")]:
    m, s, p = paired(a, b)
    lines.append(f"{name}: среднее {m:+.3f}, sd {s:.3f}, p (t, 5 seed) = {p:.3f}")
txt = "\n".join(lines)
open(os.path.join(LOG, f"v18_blend_summary_{tag}.txt"), "w", encoding="utf-8").write(txt + "\n")
print(txt)
