"""Сводка v6 + итоговые результаты всех исследованных подходов (только из файлов results/logs)."""
import os, json
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = os.path.join(ROOT, "results", "logs")
def ms(s): return f"{s.mean():.2f} ± {s.std(ddof=1):.2f}"
out = []
e = pd.read_csv(os.path.join(L, "v6_extrap_raw.csv"))
out.append("## v6. Физически-информированный RF — протокол extrap (Volve, тест WOB ≥ q85, 5 seed)\n")
out.append("| Модель | RMSE, среднее ± SD | R² |\n|---|---|---|")
order = ["base", "feat", "resid", "feat_resid"]
names = {"base": "RF (контроль)", "feat": "RF + признак закона", "resid": "RF на остатке закона", "feat_resid": "RF + признак + остаток"}
for m in order:
    s = e[e.model == m]
    out.append(f"| {names[m]} | {ms(s.test_RMSE)} | {s.test_R2.mean():.3f} |")
base = e[e.model == "base"].sort_values("seed").test_RMSE.values
for m in ["feat", "resid", "feat_resid"]:
    x = e[e.model == m].sort_values("seed").test_RMSE.values
    t, p = stats.ttest_rel(x, base)
    out.append(f"\nПарный t-тест {names[m]} vs RF: Δ={np.mean(x-base):+.3f}, p={p:.3f}")
d = pd.read_csv(os.path.join(L, "v6_diag_raw.csv"))
out.append("\n### Диагностика (тест extrap, 5 seed; не использовалась для выбора)\n")
out.append("| Вариант | RMSE |\n|---|---|")
for m, s in d.groupby("model", sort=False):
    out.append(f"| {m} | {ms(s.test_RMSE)} |")
sc = pd.read_csv(os.path.join(L, "v6_scarcity_raw.csv"))
out.append("\n## v6. Дефицит данных (iid, 3 seed, RMSE)\n")
out.append("| Доля train | " + " | ".join(names[m] for m in order) + " |\n|---|" + "---|" * len(order))
for f, g in sc.groupby("fraction", sort=False):
    out.append(f"| {int(f*100)}% | " + " | ".join(ms(g[g.model == m].RMSE) for m in order) + " |")
tr = pd.read_csv(os.path.join(L, "v6_transfer_raw.csv"))
out.append("\n## v6. Перенос MSEEL (leave-one-well-out, 3 seed, RMSE)\n")
out.append("| Holdout | " + " | ".join(names[m] for m in order) + " |\n|---|" + "---|" * len(order))
for h, g in tr.groupby("holdout", sort=False):
    out.append(f"| {h} | " + " | ".join(f"{g[g.model == m].RMSE.mean():.2f}" for m in order) + " |")
out.append("| **среднее по holdout** | " + " | ".join(f"{tr[tr.model == m].groupby('holdout').RMSE.mean().mean():.2f}" for m in order) + " |")
open(os.path.join(ROOT, "results", "RESULTS_SUMMARY.md"), "w", encoding="utf-8").write(
    "# Результаты экспериментов (сводка из results/logs)\n\n" + "\n".join(out) + "\n")
print("\n".join(out))
