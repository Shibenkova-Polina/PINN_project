#!/usr/bin/env python3
"""Автоматическая загрузка и подготовка реальных данных Volve для диплома.

Скачивает drilling data с GitHub Equinor (если доступно), конвертирует в
канонический формат проекта и сохраняет в data/processed/volve.csv.

Запуск:
    python scripts/fetch_volve_data.py
"""

import os
import sys
import urllib.request
import zipfile
import tempfile
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from prepare_real_data import convert

VOLVE_URLS = [
    # Основной репозиторий Equinor Volve Data
    "https://github.com/equinor/volve-data/archive/refs/heads/main.zip",
    # Альтернативный зеркало с drilling данными
    "https://github.com/OPEN-CLS/volve-drilling-data/archive/refs/heads/main.zip",
]

CANONICAL_COLUMNS = ["wob_kN", "rpm", "tob_kNm", "rop_mh", "db_m",
                     "s_MPa", "depth_m", "flow_l_s"]

REQUIRED = ["wob_kN", "rpm", "tob_kNm", "rop_mh", "db_m"]


def download_and_extract(url: str, dest_dir: Path) -> Path:
    """Скачивает zip и распаковывает."""
    print(f"Downloading {url}...")
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        urllib.request.urlretrieve(url, tmp.name)
        with zipfile.ZipFile(tmp.name, "r") as zf:
            zf.extractall(dest_dir)
    os.unlink(tmp.name)
    # Возвращаем путь к распакованной папке
    extracted = list(dest_dir.glob("*"))
    return extracted[0] if extracted else dest_dir


def find_drilling_csv(root: Path) -> Path:
    """Ищет файл с данными бурения в распакованном репозитории."""
    candidates = list(root.rglob("*drilling*.csv")) + \
                 list(root.rglob("*drill*.csv")) + \
                 list(root.rglob("*.csv"))
    for c in candidates:
        if c.stat().st_size > 1000:  # не пустой
            print(f"Found candidate: {c} ({c.stat().st_size} bytes)")
            return c
    raise FileNotFoundError("Не найден подходящий CSV файл в репозитории Volve")


def main():
    data_root = Path(__file__).parent.parent / "data"
    raw_dir = data_root / "raw"
    processed_dir = data_root / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    output_csv = processed_dir / "volve.csv"

    # Если уже есть — не качаем
    if output_csv.exists():
        print(f"Файл уже существует: {output_csv}")
        print("Удалите его, чтобы скачать заново.")
        return

    # Пробуем скачать с разных источников
    for url in VOLVE_URLS:
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                extracted = download_and_extract(url, Path(tmpdir))
                csv_file = find_drilling_csv(extracted)
                print(f"Конвертирую {csv_file} -> {output_csv}")
                
                # Карта колонок для Volve (стандартные названия)
                alias_map = {
                    "WOBA": "wob_kN", "WOB": "wob_kN",
                    "RPMA": "rpm", "RPM": "rpm",
                    "TQA": "tob_kNm", "TORQA": "tob_kNm",
                    "ROPA": "rop_mh", "ROP": "rop_mh",
                    "DEA": "depth_m", "DBTM": "depth_m",
                    "HWIF": "flow_l_s",
                    "BTOR": "tob_kNm",  # альтернативные названия
                    "WOBK": "wob_kN",
                }
                
                convert(str(csv_file), alias_map, str(output_csv))
                print(f"Готово! Данные сохранены в {output_csv}")
                
                # Обновляем config.yaml
                config_path = Path(__file__).parent.parent / "configs" / "config.yaml"
                if config_path.exists():
                    import yaml
                    with open(config_path, "r", encoding="utf-8") as f:
                        cfg = yaml.safe_load(f)
                    cfg["data"]["processed_file"] = "data/processed/volve.csv"
                    with open(config_path, "w", encoding="utf-8") as f:
                        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
                    print(f"Обновлён {config_path}: processed_file = data/processed/volve.csv")
                
                return
                
        except Exception as e:
            print(f"Источник {url} не сработал: {e}")
            continue

    print("\n❌ Не удалось скачать автоматически.")
    print("Скачайте вручную с https://github.com/equinor/volve-data")
    print("Положите CSV в data/raw/volve_drilling.csv")
    print("Запустите: python scripts/prepare_real_data.py --input data/raw/volve_drilling.csv --source volve --output volve.csv")
    sys.exit(1)


if __name__ == "__main__":
    main()