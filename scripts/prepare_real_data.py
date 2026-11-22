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


def load_alias_map(map_file: str, source: str) -> dict:
    with open(map_file, "r", encoding="utf-8") as f:
        maps = yaml.safe_load(f)
    if source not in maps:
        raise SystemExit(f"Источник '{source}' отсутствует в {map_file}; "
                         f"доступны: {list(maps)}")
    return maps[source]


def convert(input_csv: str, alias: dict, output_csv: str) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    rename = {src: dst for src, dst in alias.items() if src in df.columns}
    df = df.rename(columns=rename)
    keep = [c for c in CANONICAL_COLUMNS if c in df.columns]
    df = df[keep].copy()
    for c in keep:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"В {input_csv} не нашлись колонки {missing}. "
                         f"Отредактируйте column_map.yaml под заголовки вашего файла. "
                         f"Найденные колонки: {list(df.columns)}")
    if "depth_m" in df.columns:
        df = df.sort_values("depth_m")
    if "db_m" not in df.columns:
        df["db_m"] = 0.2159
        print("db_m не найден: подставлен 0.2159 м (8.5\"). Проверьте фактический диаметр долота!")
    df = df.dropna(subset=REQUIRED)
    df["db_m"] = df["db_m"].fillna(0.2159)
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
