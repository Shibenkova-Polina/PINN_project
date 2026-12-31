"""v6 диагностика: чистый физический закон (lam=0) и остаточные модели с разными lam на тесте extrap (5 seed).
Выбор lam здесь НЕ используется для итоговых результатов — только для понимания причин."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import v6_physics_rf as v6
from utils import regression_metrics
rows = []
for seed in [42, 43, 44, 45, 46]:
    d = v6.prepare_datasets(v6.extrap_cfg(seed))
    tr, te, ccs = d["frames"]["train"], d["frames"]["test"], d["stats"]["ccs"]
    law = v6.fit_law(tr)
    yt = te["rop_mh"].to_numpy()
    rows.append({"model": "law_only", "seed": seed, "test_RMSE": regression_metrics(yt, np.exp(v6.law_log(law, te)))["RMSE"]})
    for v in ["resid", "feat_resid"]:
        rf = v6.fit_variant(tr, law, v, 5, 1.0, seed)
        for lam in [0.0, 0.25, 0.5, 1.0]:
            p = v6.predict(rf, te, law, v, lam)
            rows.append({"model": f"{v}_lam{lam}", "seed": seed, "test_RMSE": regression_metrics(yt, p)["RMSE"]})
    print("seed", seed, "law params c,g,a,logWh =", np.round(law, 3), flush=True)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(v6.LOG, "v6_diag_raw.csv"), index=False)
print(df.groupby("model").test_RMSE.agg(["mean", "std"]).round(3).to_string())
