"""Подготовка данных MSEEL из копии в репозитории Otto-Destiny/rop_prediction_with_machine_learning
(каталог datasets/). Исходный набор опубликован в EDX (https://edx.netl.doe.gov/dataset/mseel);
лицензия копии не указана, поэтому сырые файлы в репозиторий проекта не включаются.

Пять секций трёх скважин: MIP-3H (Bottom, Top), MIP-5H (Bottom, Top), MIP-SW.
Единицы в исходных файлах различаются между секциями, поэтому используются явные правила:
    ROP: ft/h -> m/h (x0.3048); WOB: klbf -> kN (x4.44822) во всех секциях;
    крутящий момент: нижние секции (Bottom) — kft-lbs -> kN*m (x1355.82 * 1e-3),
                     верхние (Top) и SW — ft-lbs -> kN*m (x1.35582e-3);
    диаметр долота: 0.2159 м (8.5") — допущение (в исходных файлах не указан);
                    его влияние поглощается калибровкой физики внутри каждой скважины.
Значения -999.25 считаются пропусками.

Запуск: python scripts/prepare_mseel.py --src <путь к клону репозитория> --out data/external/mseel.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

FT_TO_M = 0.3048
KLBF_TO_KN = 4.44822
KFTLBF_TO_KNM = 1.35582
FTLBF_TO_KNM = 1.35582e-3
DB = 0.2159

SECTIONS = [
    # имя, файл, коэффициент момента (в kN*m на единицу исходного столбца)
    ("MIP-3H-Bottom", "MIP-3H Bottom.csv", KFTLBF_TO_KNM),
    ("MIP-5H-Bottom", "MIP-5H Bottom.csv", KFTLBF_TO_KNM),
    ("MIP-3H-Top", "MIP-3H Top.csv", FTLBF_TO_KNM),
    ("MIP-5H-Top", "MIP-5H Top.csv", FTLBF_TO_KNM),
    ("MIP-SW", "MIP-SW.csv", FTLBF_TO_KNM),
]


def clean_section(path, name, tq_factor):
    df = pd.read_csv(path, encoding="latin1", low_memory=False)
    num = lambda c: pd.to_numeric(df[c], errors="coerce").mask(lambda x: x <= -999)
    out = pd.DataFrame({
        "well": name,
        "depth_m": num("Hole Depth") * FT_TO_M,
        "wob_kN": num("Weight on Bit") * KLBF_TO_KN,
        "rpm": num("Rotary RPM"),
        "tob_kNm": num("Rotary Torque") * tq_factor,
        "rop_mh": num("Rate Of Penetration") * FT_TO_M,
        "db_m": DB,
    })
    out = out.dropna(subset=["wob_kN", "rpm", "tob_kNm", "rop_mh"])
    out = out[(out.wob_kN > 0) & (out.rpm > 0) & (out.tob_kNm > 0) & (out.rop_mh > 0)]
    return out.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="клон Otto-Destiny/rop_prediction_with_machine_learning")
    parser.add_argument("--out", default=os.path.join("data", "external", "mseel.csv"))
    args = parser.parse_args()
    frames = []
    for name, fname, tq in SECTIONS:
        df = clean_section(os.path.join(args.src, "datasets", fname), name, tq)
        print(f"{name}: {len(df)} строк, ROP median {df.rop_mh.median():.1f} m/h, "
              f"WOB median {df.wob_kN.median():.1f} kN, TOB median {df.tob_kNm.median():.2f} kN*m")
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)
    print("saved", args.out, len(out))


if __name__ == "__main__":
    main()
