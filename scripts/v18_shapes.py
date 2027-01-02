"""v18, гипотеза 1: форма физической основы на экстраполяции Volve (5 seed).

Предрегистрация: results/preregistration/v18_model_improvement.md.
Все формы обучаются с теми же гиперпараметрами, что текущий гибрид (hill, corr_bound 0.5, w_mse 0.05).
Выход: results/logs/v18_shapes_extrap_raw.csv (val и test RMSE по форме и seed).
Аргументы: список форм (по умолчанию hill exp quad).
"""
import copy, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import pandas as pd
import compare_models as cm
from data_loader import prepare_datasets
from train import load_config
from utils import setup_logger

LOG = os.path.join(ROOT, "results", "logs")
SHAPES = sys.argv[1:] or ["hill", "exp", "quad"]
SEEDS = [42, 43, 44, 45, 46]
logger = setup_logger("v18_shapes", LOG, "v18_shapes.log")
cm.logger = logger
CFG = load_config(os.path.join("configs", "config.yaml"))
OUT = os.path.join(LOG, "v18_shapes_extrap_raw.csv")
rows = pd.read_csv(OUT).to_dict("records") if os.path.exists(OUT) else []
done = {(r["shape"], r["seed"]) for r in rows}

for seed in SEEDS:
    c = copy.deepcopy(CFG); c["seed"] = seed
    c["data"]["split_mode"] = "wob_extrapolation"
    data = prepare_datasets(c)
    for shape in SHAPES:
        if (shape, seed) in done:
            continue
        cc = cm.hybrid_cfg(c, shape, 0.5, 0.05, seed=seed)
        r = cm.nn_run(cc, data, f"v18_{shape}_s{seed}")
        rows.append({"shape": shape, "seed": seed, "val_RMSE": r["val_RMSE"], "test_RMSE": r["test_RMSE"], "test_R2": r["test_R2"]})
        pd.DataFrame(rows).to_csv(OUT, index=False)
        logger.info("shape %s seed %d: val %.3f test %.3f", shape, seed, r["val_RMSE"], r["test_RMSE"])
print("v18 shapes done", flush=True)
