"""v12: leave-one-well-out на 6 скважинах Volve (USROP, прореженных до ≤15 тыс. строк на скважину).

Конфигурации заморожены из протокола v2 (extrap), без подбора на тесте:
  rf — RandomForest (leaf 5, mf 1.0; seed 42, 43, 44);
  by — Бурґойн–Янг-подобная логлинейная регрессия (детерминированная);
  hybrid — HybridPINN (hill, corr_bound 0.5, w_mse 0.05; seed 42 — ограничение по времени);
  seresnet — сеть без физики (dataonly; seed 42).
Выход: results/logs/v12_usrop_transfer_raw.csv
"""
import copy, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import numpy as np, pandas as pd
import compare_models as cm
import v11_extra as v11
from data_loader import prepare_datasets
from train import load_config
from utils import load_json, regression_metrics, setup_logger

LOG = os.path.join(ROOT, "results", "logs")
logger = setup_logger("v12", LOG, "v12.log")
cm.logger = logger
CFG = load_config(os.path.join("configs", "config.yaml"))
SEL = load_json(os.path.join(LOG, "v2_selected_extrap.json"))
WELLS = ["F-9A", "F-9", "F-14", "F-15", "F-15S", "F-5"]
FEAT = CFG["data"]["features"]

if __name__ == "__main__":
    rows = []
    for well in WELLS:
        c = copy.deepcopy(CFG)
        c["data"]["processed_file"] = os.path.join("data", "external", "usrop_sub.csv")
        c["data"]["split_mode"] = "holdout_well"
        c["data"]["test_well"] = well
        data = prepare_datasets(c)
        tr, te = data["frames"]["train"], data["frames"]["test"]
        y = te["rop_mh"].to_numpy(float)
        logger.info("holdout %s: train %d, test %d", well, len(tr), len(te))
        for seed in [42, 43, 44]:
            rf = cm.make_rf(SEL["rf"], seed=seed).fit(tr[FEAT].to_numpy(float), tr["rop_mh"].to_numpy(float))
            m = regression_metrics(y, rf.predict(te[FEAT].to_numpy(float)))
            rows.append({"holdout": well, "model": "rf", "seed": seed, "RMSE": m["RMSE"], "R2": m["R2"]})
        beta = v11.fit_by(tr)
        m = regression_metrics(y, v11.pred_by(beta, te))
        rows.append({"holdout": well, "model": "by", "seed": 42, "RMSE": m["RMSE"], "R2": m["R2"]})
        h = SEL["hybrid"]
        r = cm.nn_run(cm.hybrid_cfg(c, h["shape"], h["bound"], h["w_mse"], seed=42), data, f"usrop_{well}_hybrid_s42")
        rows.append({"holdout": well, "model": "hybrid", "seed": 42, "RMSE": r["test_RMSE"], "R2": r["test_R2"]})
        d = SEL["seresnet"]
        r = cm.nn_run(cm.dataonly_cfg(c, d["hidden"], d["blocks"], seed=42), data, f"usrop_{well}_seresnet_s42")
        rows.append({"holdout": well, "model": "seresnet", "seed": 42, "RMSE": r["test_RMSE"], "R2": r["test_R2"]})
        pd.DataFrame(rows).to_csv(os.path.join(LOG, "v12_usrop_transfer_raw.csv"), index=False)
        logger.info("holdout %s done", well)
    df = pd.DataFrame(rows)
    print(df.groupby(["holdout", "model"]).RMSE.mean().unstack().round(2).to_string(), flush=True)
    print("v12 done", flush=True)
