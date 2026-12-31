"""v10: контроль качества по физике — ограничение MSE ≥ CCS (Тилл, 1965).

MSE(ROP) = A + B/ROP, A = WOB/Ab, B = 120·π·RPM·TOB/Ab (единицы: МПа, м/ч). Нарушение MSE < CCS означает,
что прогноз ROP завышен (физически MSE не может быть ниже прочности породы). Так как MSE убывает по ROP,
ограничение равносильно верхней границе ROP_max = B/(CCS − A) при CCS > A.

Проверяем на протоколе extrap (Volve, 5 seed), для трёх моделей:
  rf            — случайный лес (контроль без физики в обучении);
  pinn_hybrid   — HybridPINN (протокол v2, extrap_final_hybrid_s{seed});
  seresnet      — сеть без физики (extrap_final_seresnet_s{seed}).
Измеряем: долю нарушений, RMSE на нарушениях и вне их, и RMSE после проекции ROP ← min(ROP, ROP_max).
Если проекция улучшает RF так же, как PINN, то это свойство постобработки, а не преимущество PINN.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import numpy as np, pandas as pd
import v6_physics_rf as v6
import evaluate as ev
from data_loader import prepare_datasets
from utils import regression_metrics

LOG = v6.LOG
def ab(db): return np.pi * db ** 2 / 4
def A_B(wob, rpm, tob, db):
    a = ab(db)
    return wob * 1000 / a / 1e6, 120 * np.pi * rpm * tob * 1000 / a / 1e6
def mse_pred(wob, rpm, tob, db, rop):
    A, B = A_B(wob, rpm, tob, db)
    return A + B / np.maximum(rop, 1e-6)
def rop_max(wob, rpm, tob, db, ccs):
    A, B = A_B(wob, rpm, tob, db)
    with np.errstate(divide="ignore", invalid="ignore"):
        ub = np.where(ccs > A, B / (ccs - A), np.inf)
    return ub

def summarize(name, seed, y, p, wob, rpm, tob, db, ccs, rows):
    viol = mse_pred(wob, rpm, tob, db, p) < ccs
    pc = np.minimum(p, rop_max(wob, rpm, tob, db, ccs))
    r = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else np.nan
    rows.append({"model": name, "seed": seed, "RMSE": r(y, p), "viol_rate": viol.mean(),
                 "RMSE_viol": r(y[viol], p[viol]), "RMSE_ok": r(y[~viol], p[~viol]),
                 "RMSE_clipped": r(y, pc), "clip_changed": float((pc != p).mean())})

rows = []
for seed in [42, 43, 44, 45, 46]:
    cfg = v6.extrap_cfg(seed)
    d = prepare_datasets(cfg)
    tr, te, ccs = d["frames"]["train"], d["frames"]["test"], d["stats"]["ccs"]
    y = te["rop_mh"].to_numpy(float)
    wob, rpm, tob, db = (te[c].to_numpy(float) for c in ["wob_kN", "rpm", "tob_kNm", "db_m"])
    # истина: доля истинных точек, удовлетворяющих ограничению (проверка согласованности единиц)
    truth_ok = (mse_pred(wob, rpm, tob, db, y) >= ccs).mean()
    rows.append({"model": "truth_check", "seed": seed, "RMSE": 0.0, "viol_rate": 1 - truth_ok,
                 "RMSE_viol": np.nan, "RMSE_ok": np.nan, "RMSE_clipped": np.nan, "clip_changed": np.nan})
    # RF
    rf = v6.fit_variant(tr, v6.fit_law(tr), "base", 5, 1.0, seed)
    p_rf = v6.predict(rf, te, v6.fit_law(tr), "base", 1.0)
    summarize("rf", seed, y, p_rf, wob, rpm, tob, db, ccs, rows)
    # HybridPINN и сеть без физики из протокола v2
    for name, run in [("pinn_hybrid", f"results/models/extrap_final_hybrid_s{seed}"),
                      ("seresnet", f"results/models/extrap_final_seresnet_s{seed}")]:
        model = ev.load_pinn_from_run(run, d)
        arrays = ev.dataset_arrays(d["datasets"]["test"])
        p = ev.predict_torch(model, arrays)
        summarize(name, seed, y, p, wob, rpm, tob, db, ccs, rows)
    print("seed", seed, "done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(LOG, "v10_mse_qc_raw.csv"), index=False)
print(df.groupby("model")[["RMSE", "viol_rate", "RMSE_viol", "RMSE_ok", "RMSE_clipped", "clip_changed"]].mean().round(3).to_string())
