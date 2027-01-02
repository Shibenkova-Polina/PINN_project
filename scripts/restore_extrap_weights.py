"""Восстановление весов best.pt для финальных прогонов протокола extrap (v2).

Веса extrap_final_hybrid_s42..46 и extrap_final_seresnet_s42..46 отсутствуют
в рабочем каталоге (причина не установлена), а журналы и test_metrics.json сохранились.
Скрипт переобучает те же конфигурации (берутся из config_used.json сохранённых
прогонов, seed тот же) под временными именами rst_*, сравнивает тестовый RMSE
с закоммиченным results/logs/v2_final_raw_extrap.csv и только при совпадении
переносит best.pt на место исходного прогона. Журналы v2 не перезаписываются.

Запуск: python scripts/restore_extrap_weights.py
"""
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

import pandas as pd

from data_loader import prepare_datasets
from train import train_model
from utils import setup_logger

LOG_DIR = os.path.join(ROOT, "results", "logs")
MODELS = os.path.join(ROOT, "results", "models")
SEEDS = [42, 43, 44, 45, 46]
FAMILIES = {"hybrid_pinn": "extrap_final_hybrid_s{}", "seresnet_dataonly": "extrap_final_seresnet_s{}"}
TOL = 1e-6

logger = setup_logger("restore_extrap_weights", LOG_DIR, "v2_restore_weights.log")
ref = pd.read_csv(os.path.join(LOG_DIR, "v2_final_raw_extrap.csv"))
ref = ref.set_index(["model", "seed"])["RMSE"]

rows = []
base_cfg = json.load(open(os.path.join(MODELS, "extrap_final_hybrid_s42", "config_used.json")))
base_cfg["data"]["split_mode"] = "wob_extrapolation"
data = prepare_datasets(base_cfg)
logger.info("data meta: %s", data["meta"])

for fam, pattern in FAMILIES.items():
    for seed in SEEDS:
        orig = pattern.format(seed)
        orig_dir = os.path.join(MODELS, orig)
        cfg = json.load(open(os.path.join(orig_dir, "config_used.json")))
        cfg["seed"] = seed
        cfg["paths"] = {"results_root": "results"}
        cfg["data"]["split_mode"] = "wob_extrapolation"
        name = "rst_" + orig
        res = train_model(cfg, name, data=data, logger=logger)
        rmse = res["metrics"]["RMSE"]
        expected = float(ref.loc[(fam, seed)])
        diff = abs(rmse - expected)
        ok = diff < TOL
        logger.info("%s seed %d: restored %.10f expected %.10f diff %.2e ok=%s",
                    fam, seed, rmse, expected, diff, ok)
        rows.append({"model": fam, "seed": seed, "RMSE_restored": rmse,
                     "RMSE_logged": expected, "abs_diff": diff, "match": ok})
        if ok:
            src = os.path.join(MODELS, name, "best.pt")
            shutil.move(src, os.path.join(orig_dir, "best.pt"))
            shutil.rmtree(os.path.join(MODELS, name))
            logger.info("moved best.pt -> %s", orig_dir)
        else:
            logger.info("NOT moved: %s (rerun dir kept as %s)", orig, name)

out = pd.DataFrame(rows)
out.to_csv(os.path.join(LOG_DIR, "v2_restore_weights_check.csv"), index=False)
logger.info("summary:\n%s", out.to_string())
