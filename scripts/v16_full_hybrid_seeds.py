"""v16 (пункт 3 плана): HybridPINN на ПОЛНЫХ данных USROP, дополнительные seed 43 и 44.

Та же конфигурация, что в v14 (hill, corr_bound 0.5, w_mse 0.05, заморожена из протокола v2),
на двух холдаутах F-9 и F-9A. Seed 42 уже получен в v14; здесь добавляются 43 и 44,
чтобы получить 3 seed на каждом холдауте. Выход: results/logs/v16_full_hybrid_seeds_raw.csv.
"""
import copy, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import pandas as pd
import compare_models as cm
from data_loader import prepare_datasets
from train import load_config
from utils import load_json, setup_logger

LOG = os.path.join(ROOT, "results", "logs")
logger = setup_logger("v16", LOG, "v16.log")
cm.logger = logger
CFG = load_config(os.path.join("configs", "config.yaml"))
SEL = load_json(os.path.join(LOG, "v2_selected_extrap.json"))
rows = []
for well in ["F-9", "F-9A"]:
    c = copy.deepcopy(CFG)
    c["data"].update({"processed_file": os.path.join("data", "external", "usrop.csv"),
                      "split_mode": "holdout_well", "test_well": well})
    data = prepare_datasets(c)
    logger.info("holdout %s (полные данные): train %d, test %d", well,
                len(data["frames"]["train"]), len(data["frames"]["test"]))
    h = SEL["hybrid"]
    for seed in [43, 44]:
        r = cm.nn_run(cm.hybrid_cfg(c, h["shape"], h["bound"], h["w_mse"], seed=seed), data,
                      f"full_{well}_hybrid_s{seed}")
        rows.append({"holdout": well, "model": "hybrid_full", "seed": seed,
                     "RMSE": r["test_RMSE"], "R2": r["test_R2"]})
        pd.DataFrame(rows).to_csv(os.path.join(LOG, "v16_full_hybrid_seeds_raw.csv"), index=False)
        logger.info("holdout %s seed %d done: RMSE %.3f", well, seed, r["test_RMSE"])
print("v16 done", flush=True)
