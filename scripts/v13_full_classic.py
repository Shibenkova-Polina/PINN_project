"""v13: RF (3 seed) и BY-подобная регрессия на ПОЛНЫХ данных USROP (без прореживания), 6 холдаутов.
Конфигурации как в v12_usrop_transfer.py. Выход: v13_full_classic_raw.csv.
Сравнение с прореженными данными (v12) — проверка, не зависят ли выводы от прореживания."""
import copy, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import pandas as pd
import compare_models as cm
import v11_extra as v11
from data_loader import prepare_datasets
from train import load_config
from utils import load_json, regression_metrics
LOG = os.path.join(ROOT, "results", "logs")
CFG = load_config(os.path.join("configs", "config.yaml"))
SEL = load_json(os.path.join(LOG, "v2_selected_extrap.json"))
FEAT = CFG["data"]["features"]
rows = []
for well in ["F-9A", "F-9", "F-14", "F-15", "F-15S", "F-5"]:
    c = copy.deepcopy(CFG)
    c["data"].update({"processed_file": os.path.join("data", "external", "usrop.csv"),
                      "split_mode": "holdout_well", "test_well": well})
    data = prepare_datasets(c)
    tr, te = data["frames"]["train"], data["frames"]["test"]
    y = te["rop_mh"].to_numpy(float)
    for seed in [42, 43, 44]:
        rf = cm.make_rf(SEL["rf"], seed=seed).fit(tr[FEAT].to_numpy(float), tr["rop_mh"].to_numpy(float))
        rows.append({"holdout": well, "model": "rf", "seed": seed,
                     "RMSE": regression_metrics(y, rf.predict(te[FEAT].to_numpy(float)))["RMSE"]})
    rows.append({"holdout": well, "model": "by", "seed": 42,
                 "RMSE": regression_metrics(y, v11.pred_by(v11.fit_by(tr), te))["RMSE"]})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(LOG, "v13_full_classic_raw.csv"), index=False)
print(df.groupby(["holdout", "model"]).RMSE.mean().unstack().round(2).to_string())
