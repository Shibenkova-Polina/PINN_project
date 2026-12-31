"""Подготовка USROP (Tunkiel et al., 2020; CC BY-NC-SA 4.0; Volve, Equinor Open Data Licence).

Источник: github.com/AndrzejTunkiel/USROP (клон в /tmp/usrop, не в репозитории проекта).
Преобразования:
  WOB: kkgf -> kN (×9.80665); диаметр: мм -> м; глубина: м; ROP: м/ч; RPM; момент: кН·м.
  Удаляются строки с WOB, RPM, ROP или моментом ≤ 0.
  F-7 удаляется: 6106 из 6389 строк совпадают с F-9 по (глубина, ROP) — дубликат (см. H2002mu/rop_ml_volve).
Результат: data/external/usrop.csv (не коммитится; data/external/ в .gitignore).
"""
import os, sys
import pandas as pd
SRC = sys.argv[1] if len(sys.argv) > 1 else "/tmp/usrop"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "external", "usrop.csv")
FILES = {"F-9A": "USROP_A 0 N-NA_F-9_Ad.csv", "F-14": "USROP_A 2 N-SH_F-14d.csv",
         "F-15": "USROP_A 3 N-SH-F-15d.csv", "F-15S": "USROP_A 4 N-SH_F-15Sd.csv",
         "F-5": "USROP_A 5 N-SH-F-5d.csv", "F-9": "USROP_A 6 N-SH_F-9d.csv"}
KKGF_TO_KN = 9.80665
parts = []
for well, fn in FILES.items():
    d = pd.read_csv(os.path.join(SRC, fn))
    out = pd.DataFrame({
        "well": well,
        "depth_m": d["Measured Depth m"],
        "wob_kN": d["Weight on Bit kkgf"] * KKGF_TO_KN,
        "rpm": d["Average Rotary Speed rpm"],
        "tob_kNm": d["Average Surface Torque kN.m"],
        "db_m": d["Diameter mm"] / 1000.0,
        "rop_mh": d["Rate of Penetration m/h"],
    })
    n0 = len(out)
    out = out[(out.wob_kN > 0) & (out.rpm > 0) & (out.rop_mh > 0) & (out.tob_kNm > 0)]
    print(well, n0, "->", len(out))
    parts.append(out)
df = pd.concat(parts, ignore_index=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
df.to_csv(OUT, index=False)
print("written", OUT, df.shape, df.well.value_counts().to_dict())

# Прореженная версия для нейросетей: равномерный шаг, ≤15 тыс. строк на скважину (ограничение CPU).
import math
SUB = os.path.join(os.path.dirname(OUT), "usrop_sub.csv")
sub = pd.concat([g.iloc[::math.ceil(len(g) / 15000)] for _, g in df.groupby("well")], ignore_index=True)
sub.to_csv(SUB, index=False)
print("written", SUB, len(sub), sub.well.value_counts().to_dict())
