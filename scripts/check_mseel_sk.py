"""Проверка переноса MSEEL для RF и GB в текущей среде против results/logs/v2_transfer.csv.
Запуск: python scripts/check_mseel_sk.py (нужен data/external/mseel.csv, см. scripts/prepare_mseel.py).
"""
import sys, copy, os
ROOT='/home/user/PINN_project'; sys.path.insert(0, ROOT+'/src'); sys.path.insert(0, ROOT+'/scripts'); os.chdir(ROOT)
import compare_models as cm
from data_loader import prepare_datasets
from train import load_config
from utils import load_json
import pandas as pd
cfg = load_config('configs/config.yaml')
sel = load_json('results/logs/v2_selected_extrap.json')
ref = pd.read_csv('results/logs/v2_transfer.csv').set_index(['holdout','model'])['RMSE_mean']
rows=[]
for well in cm.MSEEL_WELLS:
    c = copy.deepcopy(cfg)
    c['data'].update({'processed_file': 'data/external/mseel.csv', 'split_mode': 'holdout_well', 'test_well': well})
    data = prepare_datasets(c)
    for name, m in [('rf', cm.make_rf(sel['rf'])), ('gb', cm.make_gb(sel['gb']))]:
        r = cm.sk_eval(data, m)
        rows.append({'holdout': well, 'model': name, 'restored': r['test_RMSE'], 'logged': float(ref.loc[(well, name)]), })
df = pd.DataFrame(rows); df['diff'] = df.restored - df.logged
print(df.to_string())
df.to_csv(ROOT+'/results/logs/v2_transfer_sk_check.csv', index=False)
