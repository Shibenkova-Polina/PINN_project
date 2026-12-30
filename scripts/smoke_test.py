#!/usr/bin/env python3
"""Быстрая проверка работоспособности пайплайна (smoke test).

Запускает обучение на синтетических данных за 1-2 минуты для проверки,
что всё работает перед полным запуском.
"""

import sys
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

def run(cmd):
    print(f">>> {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    return result.returncode == 0

def main():
    print("=" * 60)
    print("SMOKE TEST: быстрая проверка пайплайна")
    print("=" * 60)

    # 1. Проверка окружения
    print("\n1. Проверка импортов...")
    try:
        import torch, numpy, pandas, sklearn, matplotlib, yaml
        print(f"   torch {torch.__version__}, device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
        print(f"   numpy {numpy.__version__}, pandas {pandas.__version__}")
    except ImportError as e:
        print(f"   [ERROR] Не хватает пакета: {e}")
        print("   Запустите: pip install -r requirements.txt")
        return 1

    # 2. Генерация синтетики (если нет)
    print("\n2. Генерация синтетических данных...")
    if not run("python scripts/make_synthetic_data.py --n 5000 --out data/processed/test_smoke.csv"):
        return 1

    # 3. Быстрое обучение (10 эпох, малая модель)
    print("\n3. Тестовое обучение (10 эпох, hidden_dim=16)...")
    test_config = """
seed: 42
device: cpu
paths:
  results_root: results
data:
  processed_file: data/processed/test_smoke.csv
  train_ratio: 0.7
  val_ratio: 0.15
  outlier_sigma: 3.0
  use_ratios: true
  use_rolling: true
  rolling_window: 5
  features:
    - wob_kN
    - rpm
    - tob_kNm
    - db_m
    - s_MPa
    - wob_per_rpm
    - tob_per_wob
    - wob_kN_rmean
    - rpm_rmean
    - tob_kNm_rmean
model:
  use_physics: true
  hidden_dim: 16
  num_blocks: 1
  dropout: 0.0
  se_reduction: 4
training:
  epochs: 10
  batch_size: 64
  lr: 0.001
  lr_patience: 5
  early_stopping_patience: 10
  grad_clip: 1.0
physics:
  wear_factor: 1.0
  gamma: 0.5
  alpha: 0.8
  eps_rop: 1.0e-06
weighting:
  mode: gradnorm
  alpha: 0.5
  interval: 5
  init_weights: [0.3333, 0.3333, 0.3334]
experiments:
  noise_levels: [10]
  train_fractions: [0.5]
"""
    with open("configs/test_smoke.yaml", "w") as f:
        f.write(test_config)

    if not run("python src/train.py --config configs/test_smoke.yaml --run-name smoke_test"):
        return 1

    # 4. Проверка результатов
    print("\n4. Проверка артефактов...")
    artifacts = [
        "results/models/smoke_test/best.pt",
        "results/models/smoke_test/test_metrics.json",
        "results/models/smoke_test/history.csv",
        "results/figures/smoke_test/predictions.png",
        "results/figures/smoke_test/learning_curves.png",
    ]
    for a in artifacts:
        if os.path.exists(a):
            print(f"   [OK] {a}")
        else:
            print(f"   [MISSING] {a}")

    # 5. Показать метрики
    import json
    with open("results/models/smoke_test/test_metrics.json") as f:
        metrics = json.load(f)
    print("\n5. Метрики тестового прогона:")
    for k, v in metrics.items():
        print(f"   {k}: {v:.4f}" if isinstance(v, float) else f"   {k}: {v}")

    print("=" * 60)
    print("[PASS] SMOKE TEST PASSED — пайплайн работает!")
    print("Теперь можно запустить полный эксперимент:")
    print("   python scripts/run_experiments.py --stage all")
    print("=" * 60)
    return 0

if __name__ == "__main__":
    sys.exit(main())