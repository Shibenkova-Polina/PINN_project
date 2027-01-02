"""v18: контроль без физики для H2 — SE-ResNet (dataonly h64 b2, конфигурация v2), extrap Volve, 5 seed.
Переобучение: веса прогонов extrap_final_seresnet_s* отсутствуют в рабочем каталоге (файлы .pt в .gitignore).
Выход: results/models/v18_ctrl_seresnet_s{seed}, results/logs/v18_control_raw.csv."""
import copy, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import pandas as pd
import compare_models as cm
from data_loader import prepare_datasets
from train import load_config
from utils import setup_logger

LOG = os.path.join(ROOT, "results", "logs")
logger = setup_logger("v18_control", LOG, "v18_control.log")
cm.logger = logger
CFG = load_config(os.path.join("configs", "config.yaml"))
rows = []
for seed in [42, 43, 44, 45, 46]:
    c = copy.deepcopy(CFG); c["seed"] = seed
    c["data"]["split_mode"] = "wob_extrapolation"
    data = prepare_datasets(c)
    r = cm.nn_run(cm.dataonly_cfg(c, 64, 2, seed=seed), data, f"v18_ctrl_seresnet_s{seed}")
    rows.append({"seed": seed, "test_RMSE": r["test_RMSE"], "test_R2": r["test_R2"]})
    pd.DataFrame(rows).to_csv(os.path.join(LOG, "v18_control_raw.csv"), index=False)
    logger.info("control seed %d test %.3f", seed, r["test_RMSE"])
print("v18 control done", flush=True)
