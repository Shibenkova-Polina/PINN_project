"""Вспомогательные функции: seed, логирование, чекпоинты, метрики."""

import csv
import json
import logging
import os
import random
import sys

import numpy as np
import torch

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_logger(name: str, log_dir: str = None, filename: str = "run.log") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger
    fmt = logging.Formatter(LOG_FORMAT)
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(log_dir, filename), encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class HistoryLogger:
    """Пишет построчно метрики эпох в CSV, дописывает при resume."""

    def __init__(self, path: str, fieldnames):
        self.path = path
        self.fieldnames = list(fieldnames)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._new = not os.path.exists(path)
        if not self._new:
            with open(path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames:
                    self.fieldnames = reader.fieldnames

    def append(self, row: dict) -> None:
        for key in self.fieldnames:
            row.setdefault(key, "")
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            if self._new:
                writer.writeheader()
                self._new = False
            writer.writerow(row)

    def read_all(self):
        rows = []
        if not os.path.exists(self.path):
            return rows
        with open(self.path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rows.append(row)
        return rows


def regression_metrics(y_true, y_pred):
    """RMSE, MAE, MAPE, R2 по массивам numpy."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mask = np.abs(y_true) > 1.0
    if mask.sum() > 0:
        mape = float(100.0 * np.mean(np.abs(err[mask]) / np.abs(y_true[mask])))
    else:
        mape = float("nan")
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}


def format_metrics(metrics: dict) -> str:
    return " | ".join(f"{k}={v:.4f}" for k, v in metrics.items())
