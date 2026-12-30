"""Конвертация реальных данных бурения (Volve / DataDrill / любой CSV)
в канонический формат проекта.

Запуск:
    python scripts/prepare_real_data.py --input data/raw/volve_drilling.csv \
        --source volve --output volve.csv
После конвертации укажите data.processed_file в configs/config.yaml.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from data_loader import CANONICAL_COLUMNS  # noqa: E402

REQUIRED = ["wob_kN", "rpm", "tob_kNm", "rop_mh", "db_m"]

PREFERRED_SOURCE = {
    "wob_kN": ["Weight on Bit kkgf", "Corrected Surface Weight on Bit kkgf", "Averaged WOB kkgf"],
    "rpm": ["Average Rotary Speed rpm", "Averaged RPM rpm"],
    "tob_kNm": ["Average Surface Torque kN.m", "Averaged TRQ kN.m"],
    "rop_mh": ["Rate of Penetration m/h", "Rate of penetration m/h", "Rate of Penetration (5ft avg) m/h"],
    "depth_m": ["Measured Depth m", "Bit Depth m", "Hole depth (MD) m"],
    "flow_l_s": ["Mud Flow In L/min", "Flow Pumps L/min"],
}


def load_alias_map(map_file: str, source: str) -> dict:
    with open(map_file, "r", encoding="utf-8") as f:
        maps = yaml.safe_load(f)
    if source not in maps:
        raise SystemExit(f"Источник '{source}' отсутствует в {map_file}; "
                         f"доступны: {list(maps)}")
    return maps[source]


def pick_best_column(df: pd.DataFrame, alias: dict, target: str) -> str | None:
    """Выбирает лучший исходный столбец для целевого по приоритету."""
    preferred = PREFERRED_SOURCE.get(target, [])
    for src in preferred:
        if src in alias and alias[src] == target and src in df.columns:
            return src
    for src, dst in alias.items():
        if dst == target and src in df.columns:
            return src
    return None


def convert(input_csv: str, alias: dict, output_csv: str) -> pd.DataFrame:
    df = pd.read_csv(input_csv)

    for target in CANONICAL_COLUMNS:
        src = pick_best_column(df, alias, target)
        if src:
            df[target] = df[src]

    keep = [c for c in CANONICAL_COLUMNS if c in df.columns]
    df = df[keep].copy()
    for c in keep:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    missing = [c for c in REQUIRED if c not in df.columns and c != "db_m"]
    if missing:
        raise SystemExit(f"В {input_csv} не нашлись колонки {missing}. "
                         f"Отредактируйте column_map.yaml под заголовки вашего файла. "
                         f"Найденные колонки: {list(df.columns)}")

    if "depth_m" in df.columns:
        df = df.sort_values("depth_m")

    if "wob_kN" in df.columns:
        src = pick_best_column(df, alias, "wob_kN")
        if src and "kkgf" in src.lower():
            df["wob_kN"] = df["wob_kN"] * 9.80665
            print(f"WOB: конвертирован из kkgf -> kN (×9.80665) [источник: {src}]")

    if "db_m" not in df.columns:
        df["db_m"] = 0.31115
        print("db_m не найден: подставлен 0.31115 м (12.25\") для Volve F-9A")

    df = df.dropna(subset=REQUIRED)
    df["db_m"] = df["db_m"].fillna(0.31115)

    # Remove ROP outliers (IQR method)
    Q1, Q3 = df["rop_mh"].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    upper = Q3 + 3 * IQR
    lower = max(Q1 - 1.5 * IQR, 0.5)
    df = df[(df["rop_mh"] >= lower) & (df["rop_mh"] <= upper)]
    print(f"ROP filter [{lower:.1f}, {upper:.1f}]: kept {len(df)} rows")

    # Drilling mode detection: ROP > 3 m/h AND WOB > 2 kN AND RPM > 40
    df["is_drilling"] = (df["rop_mh"] > 3) & (df["wob_kN"] > 2) & (df["rpm"] > 40)
    drilling_pct = df["is_drilling"].mean() * 100
    print(f"Drilling mode: {drilling_pct:.1f}% of data")
    df = df[df["is_drilling"]].copy()
    df = df.drop(columns=["is_drilling"])

    df = df[(df["rop_mh"] > 0) & (df["wob_kN"] > 0) & (df["rpm"] > 0)
            & (df["tob_kNm"] > 0) & (df["db_m"] > 0)]
    df = df.reset_index(drop=True)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} rows -> {output_csv}")
    print(df[REQUIRED].describe().round(3))
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--source", default="volve",
                        help="ключ карты колонок в column_map.yaml (volve/datadrill/...)")
    parser.add_argument("--map-file",
                        default=os.path.join("scripts", "column_map.yaml"))
    parser.add_argument("--output", required=True,
                        help="имя файла в data/processed, например volve.csv")
    args = parser.parse_args()
    alias = load_alias_map(args.map_file, args.source)
    out_path = os.path.join("data", "processed", args.output)
    convert(args.input, alias, out_path)


if __name__ == "__main__":
    main()