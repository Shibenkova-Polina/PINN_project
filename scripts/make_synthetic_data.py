"""Генерация физически-обоснованного синтетического датасета бурения.

Модель данных: ROP генерируется по модели Соареса с гладко меняющейся
прочностью породы; крутящий момент выводится из уравнения MSE (Тилла),
что гарантирует согласованность данных с обеими физическими моделями.
Назначение - проверка пайплайна и отладка. Результаты на синтетике
НЕ заменяют эксперименты на реальных промысловых данных.

Запуск:
    python scripts/make_synthetic_data.py [--n 20000] [--out data/processed/synthetic_drilling.csv]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

SEED = 7
DB = 0.2159
G_TRUE = 5.5
GAMMA_TRUE = 0.5
ALPHA_TRUE = 0.8
WEAR_TRUE = 1.0


def _random_walk(rng, n, start, lo, hi, step):
    out = np.empty(n)
    out[0] = start
    for i in range(1, n):
        out[i] = np.clip(out[i - 1] + rng.normal(0.0, step), lo, hi)
    return out


def generate(n: int = 20000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    s = _random_walk(rng, n, start=45.0, lo=20.0, hi=80.0, step=0.15)
    wob = _random_walk(rng, n, start=15.0, lo=8.0, hi=25.0, step=0.2)
    rpm = _random_walk(rng, n, start=150.0, lo=80.0, hi=220.0, step=1.5)

    rop_true = (WEAR_TRUE * G_TRUE * rpm ** GAMMA_TRUE
                * (wob / DB) ** ALPHA_TRUE / s)
    rop_process = rop_true * rng.normal(1.0, 0.05, size=n)

    ab = np.pi * DB ** 2 / 4.0
    mse_total = s * rng.uniform(2.0, 3.5, size=n)
    mse_rot = np.maximum(mse_total * 1e6 - wob * 1000.0 / ab, 1e5)
    tob_true = mse_rot * ab * rop_process / (120.0 * np.pi * rpm) / 1000.0
    tob_true = np.maximum(tob_true, 0.3)

    df = pd.DataFrame({
        "depth_m": np.cumsum(rop_process / 3600.0 * 30.0),
        "wob_kN": wob * rng.normal(1.0, 0.02, size=n),
        "rpm": rpm * rng.normal(1.0, 0.02, size=n),
        "tob_kNm": tob_true * rng.normal(1.0, 0.05, size=n),
        "rop_mh": np.maximum(rop_process * rng.normal(1.0, 0.05, size=n), 0.5),
        "db_m": DB,
        "s_MPa": s,
    })
    nan_idx = rng.choice(n, size=max(int(0.005 * n), 1), replace=False)
    df.loc[nan_idx, "tob_kNm"] = np.nan
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--out", default=os.path.join("data", "processed",
                                                      "synthetic_drilling.csv"))
    args = parser.parse_args()
    df = generate(n=args.n)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} rows -> {args.out}")
    print(df.describe().round(3))


if __name__ == "__main__":
    main()
