import os, numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(ROOT, "results/logs/v8_synthetic_raw.csv"))
lines = ["| N | сплит | шум | априор | RF | закон (без NN) | NN без физики | NN + физика | phys − nophys (Δ, p) |", "|---|---|---|---|---|---|---|---|---|"]
for (N, s, n, m), g in df.groupby(["N", "split", "noise", "misspec"], sort=False):
    cell = {k: g[g.model == k].sort_values("seed").RMSE.values for k in ["rf", "law_only", "nn_nophys", "nn_phys"]}
    f = lambda k: f"{cell[k].mean():.2f}±{cell[k].std(ddof=1):.2f}"
    d = cell["nn_phys"] - cell["nn_nophys"]
    p = stats.ttest_rel(cell["nn_phys"], cell["nn_nophys"]).pvalue
    lines.append(f"| {N} | {s} | {'10%' if n else '0'} | {'верный' if m == 0 else 'неверный'} | {f('rf')} | {f('law_only')} | {f('nn_nophys')} | {f('nn_phys')} | {d.mean():+.2f}, p={p:.3f} |")
out = "# v8: карта условий полезности физики (синтетика, 5 seed, RMSE ROP м/ч)\n\n" + "\n".join(lines) + "\n"
open(os.path.join(ROOT, "results/logs/v8_synthetic_summary.md"), "w", encoding="utf-8").write(out)
print(out)
