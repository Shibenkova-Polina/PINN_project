"""v14: HybridPINN на ПОЛНЫХ данных USROP (без прореживания) на двух холдаутах, где расхождение было сильнее всего.
Конфигурация заморожена из протокола v2 (hill, corr_bound 0.5, w_mse 0.05), seed 42.
Сравнение: v12 (прорежено) и v13 (RF/BY на полных данных). Выход: v14_full_hybrid_raw.csv."""
import copy, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import pandas as pd
import compare_models as cm
from data_loader import prepare_datasets
from train import load_config
from utils import load_json, setup_logger

LOG = os.path.join(ROOT, "results", "logs")
logger = setup_logger("v14", LOG, "v14.log")
cm.logger = logger
CFG = load_config(os.path.join("configs", "config.yaml"))
SEL = load_json(os.path.join(LOG, "v2_selected_extrap.json"))
rows = []
for well in ["F-9", "F-9A"]:
    c = copy.deepcopy(CFG)
    c["data"].update({"processed_file": os.path.join("data", "external", "usrop.csv"),
                      "split_mode": "holdout_well", "test_well": well})
    data = prepare_datasets(c)
    logger.info("holdout %s (полные данные): train %d, test %d", well, len(data["frames"]["train"]), len(data["frames"]["test"]))
    h = SEL["hybrid"]
    r = cm.nn_run(cm.hybrid_cfg(c, h["shape"], h["bound"], h["w_mse"], seed=42), data, f"full_{well}_hybrid_s42")
    rows.append({"holdout": well, "model": "hybrid_full", "seed": 42, "RMSE": r["test_RMSE"], "R2": r["test_R2"]})
    pd.DataFrame(rows).to_csv(os.path.join(LOG, "v14_full_hybrid_raw.csv"), index=False)
    logger.info("holdout %s done: RMSE %.3f", well, r["test_RMSE"])
print("v14 done", flush=True)
