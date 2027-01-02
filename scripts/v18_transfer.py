"""v18: перенос формы на USROP полные данные, холдауты F-9 и F-9A, seed 42 (предрегистрация, поправка 1).
Аргумент: форма (exp или quad). Выход: results/logs/v18_transfer_raw.csv (добавляется по строкам)."""
import copy, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import pandas as pd
import compare_models as cm
from data_loader import prepare_datasets
from train import load_config
from utils import setup_logger

LOG = os.path.join(ROOT, "results", "logs")
SHAPE = sys.argv[1]
logger = setup_logger("v18_transfer", LOG, f"v18_transfer_{SHAPE}.log")
cm.logger = logger
CFG = load_config(os.path.join("configs", "config.yaml"))
OUT = os.path.join(LOG, "v18_transfer_raw.csv")
rows = pd.read_csv(OUT).to_dict("records") if os.path.exists(OUT) else []
for well in ["F-9", "F-9A"]:
    c = copy.deepcopy(CFG)
    c["data"].update({"processed_file": os.path.join("data", "external", "usrop.csv"),
                      "split_mode": "holdout_well", "test_well": well})
    data = prepare_datasets(c)
    logger.info("holdout %s: train %d, test %d", well, len(data["frames"]["train"]), len(data["frames"]["test"]))
    r = cm.nn_run(cm.hybrid_cfg(c, SHAPE, 0.5, 0.05, seed=42), data, f"v18_full_{well}_{SHAPE}_s42")
    rows.append({"shape": SHAPE, "holdout": well, "seed": 42, "RMSE": r["test_RMSE"], "R2": r["test_R2"]})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    logger.info("holdout %s done: RMSE %.3f", well, r["test_RMSE"])
print("v18 transfer done", flush=True)
