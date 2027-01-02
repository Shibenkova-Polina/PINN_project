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
# второй аргумент (необязательный): список seed через запятую, по умолчанию 42 (поправка 1);
# поправка 2 добавляет seed 43,44 для exp. Уже выполненные строки пропускаются.
SEEDS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [42]
logger = setup_logger("v18_transfer", LOG, f"v18_transfer_{SHAPE}.log")
cm.logger = logger
CFG = load_config(os.path.join("configs", "config.yaml"))
OUT = os.path.join(LOG, "v18_transfer_raw.csv")
rows = pd.read_csv(OUT).to_dict("records") if os.path.exists(OUT) else []
done = {(r["shape"], r["holdout"], int(r["seed"])) for r in rows}
for well in ["F-9", "F-9A"]:
    c = copy.deepcopy(CFG)
    c["data"].update({"processed_file": os.path.join("data", "external", "usrop.csv"),
                      "split_mode": "holdout_well", "test_well": well})
    data = prepare_datasets(c)
    logger.info("holdout %s: train %d, test %d", well, len(data["frames"]["train"]), len(data["frames"]["test"]))
    for seed in SEEDS:
        if (SHAPE, well, seed) in done:
            logger.info("skip %s %s seed %d (уже есть)", SHAPE, well, seed)
            continue
        r = cm.nn_run(cm.hybrid_cfg(c, SHAPE, 0.5, 0.05, seed=seed), data, f"v18_full_{well}_{SHAPE}_s{seed}")
        rows.append({"shape": SHAPE, "holdout": well, "seed": seed, "RMSE": r["test_RMSE"], "R2": r["test_R2"]})
        pd.DataFrame(rows).to_csv(OUT, index=False)
        logger.info("holdout %s seed %d done: RMSE %.3f", well, seed, r["test_RMSE"])
print("v18 transfer done", flush=True)
