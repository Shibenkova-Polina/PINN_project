"""Обучение PINN / SE-ResNet: цикл по эпохам, GradNorm, ранняя остановка,
контрольные точки и возобновление прогона (resume) на CPU.

Запуск:
    python src/train.py --config configs/config.yaml --run-name pinn_gradnorm
    python src/train.py --config configs/config.yaml --run-name r5 --fraction 0.05 --resume
"""

import argparse
import copy
import os
import sys
import tempfile
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evaluate as ev
from data_loader import prepare_datasets, subset_train_dataset
from model import LOSS_ORDER, PINN, GradNormWeighting
from utils import HistoryLogger, get_device, regression_metrics, save_json, set_seed, setup_logger


def safe_torch_save(obj, path, max_retries=3, retry_delay=0.5):
    """Save with retry on Windows file lock errors."""
    for attempt in range(max_retries):
        try:
            tmp = path + f".tmp.{os.getpid()}"
            torch.save(obj, tmp)
            os.replace(tmp, path)
            return
        except (RuntimeError, OSError, PermissionError) as e:
            if attempt == max_retries - 1:
                raise
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass
            time.sleep(retry_delay)

HISTORY_FIELDS = ["epoch", "train_loss", "val_loss", "val_l_data", "val_l_mse",
                  "val_l_soares", "val_rmse", "val_r2", "lr",
                  "lambda_data", "lambda_mse", "lambda_soares"]


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_dir_of(results_root: str, run_name: str) -> str:
    return os.path.join(results_root, "models", run_name)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


@torch.no_grad()
def validate(model, loader, device, lambdas, use_physics) -> dict:
    model.eval()
    sums = {"total": 0.0, "l_data": 0.0, "l_mse": 0.0, "l_soares": 0.0}
    n = 0
    y_true_all, y_pred_all = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        comps = model.compute_components(batch)
        if use_physics:
            total = sum(lambdas[k] * comps[name] for k, name in enumerate(LOSS_ORDER))
        else:
            total = comps["l_data"]
        bs = len(batch["y_norm"])
        for key, val in [("total", total), ("l_data", comps["l_data"]),
                         ("l_mse", comps["l_mse"]), ("l_soares", comps["l_soares"])]:
            sums[key] += float(val) * bs
        n += bs
        y_true_all.append(batch["y_norm"].numpy())
        y_pred_all.append(comps["rop_norm"].numpy())
    metrics = regression_metrics(np.concatenate(y_true_all), np.concatenate(y_pred_all))
    return {k: v / n for k, v in sums.items()} | {"val_rmse": metrics["RMSE"],
                                                  "val_r2": metrics["R2"]}


def train_model(cfg: dict, run_name: str, fraction: float = 1.0,
                resume: bool = False, overrides: dict = None,
                data: dict = None, logger=None) -> dict:
    """Полный цикл обучения одного прогона; возвращает путь к директории прогона."""
    rdir = run_dir_of(cfg["paths"]["results_root"], run_name)
    os.makedirs(rdir, exist_ok=True)
    logger = logger or setup_logger(run_name, rdir, "train.log")
    device = torch.device(cfg.get("device", "cpu"))
    if overrides:
        cfg = copy.deepcopy(cfg)
        for section, vals in overrides.items():
            cfg.setdefault(section, {}).update(vals)
    if data is None:
        data = prepare_datasets(cfg)

    tcfg, mcfg, wcfg = cfg["training"], cfg["model"], cfg["weighting"]
    use_physics = bool(mcfg.get("use_physics", True))
    weighting_mode = wcfg.get("mode", "gradnorm") if use_physics else "fixed"

    set_seed(cfg.get("seed", 42))

    train_ds = data["datasets"]["train"]
    train_loader = data["loaders"]["train"]
    if fraction < 1.0:
        train_ds, train_loader = subset_train_dataset(
            data, fraction, batch_size=tcfg["batch_size"], seed=cfg.get("seed", 42))
        logger.info("Train subset: fraction=%.2f, n=%d", fraction, len(train_ds))

    st = data["stats"]
    model = PINN(len(data["features"]), st["y_mean"], st["y_std"],
                 hidden_dim=mcfg["hidden_dim"], num_blocks=mcfg["num_blocks"],
                 dropout=mcfg.get("dropout", 0.0), se_reduction=mcfg.get("se_reduction", 8),
                 mse_mean=st["mse_mean"], mse_std=st["mse_std"],
                 soares_mean=st["soares_mean"], soares_std=st["soares_std"],
                 use_apg=mcfg.get("use_apg", True)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=tcfg.get("lr_patience", 15))
    weighting = GradNormWeighting(init_weights=wcfg.get("init_weights", [1 / 3] * 3),
                                  alpha=wcfg.get("alpha", 0.5),
                                  interval=wcfg.get("interval", 10))
    weighting.mode = weighting_mode

    start_epoch, best_val, bad_epochs, global_step = 1, float("inf"), 0, 0
    ckpt_path = os.path.join(rdir, "checkpoint.pt")
    if resume and os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        weighting.lambdas = state["lambdas"]
        start_epoch = state["epoch"] + 1
        best_val = state["best_val"]
        bad_epochs = state["bad_epochs"]
        global_step = state["global_step"]
        logger.info("Resumed from epoch %d (best_val=%.4f)", state["epoch"], best_val)

    history = HistoryLogger(os.path.join(rdir, "history.csv"), HISTORY_FIELDS)
    save_json(cfg, os.path.join(rdir, "config_used.json"))
    save_json({"features": data["features"],
               "soares_params": data["soares_params"],
               "stats": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                          for k, v in st.items()},
               "meta": data["meta"], "fraction": fraction},
              os.path.join(rdir, "meta.json"))

    lambdas = weighting.lambdas.to(device)
    max_epochs = overrides and overrides.get("training", {}).get("epochs") or tcfg["epochs"]
    patience = tcfg.get("early_stopping_patience", 30)

    logger.info("Run=%s | n_train=%d | n_val=%d | features=%s | physics=%s | weighting=%s",
                run_name, len(train_ds), len(data["datasets"]["val"]),
                data["features"], use_physics, weighting_mode)

    for epoch in range(start_epoch, max_epochs + 1):
        set_seed(cfg.get("seed", 42) + epoch)
        model.train()
        epoch_losses, nb = 0.0, 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            comps = model.compute_components(batch)
            if use_physics and weighting_mode == "gradnorm":
                global_step += 1
                weighting.maybe_update(global_step, comps, model)
                lambdas = weighting.lambdas.to(device)
            if use_physics:
                total = sum(lambdas[k] * comps[name] for k, name in enumerate(LOSS_ORDER))
            else:
                total = comps["l_data"]
            optimizer.zero_grad()
            total.backward()
            if tcfg.get("grad_clip", 0) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            optimizer.step()
            epoch_losses += float(total.detach())
            nb += 1

        val = validate(model, data["loaders"]["val"], device, lambdas, use_physics)
        scheduler.step(val["total"])
        train_loss = epoch_losses / max(nb, 1)
        lam = weighting.lambdas.tolist() if use_physics else [1.0, 0.0, 0.0]
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val["total"], "val_l_data": val["l_data"],
                        "val_l_mse": val["l_mse"], "val_l_soares": val["l_soares"],
                        "val_rmse": val["val_rmse"], "val_r2": val["val_r2"],
                        "lr": optimizer.param_groups[0]["lr"],
                        "lambda_data": lam[0], "lambda_mse": lam[1],
                        "lambda_soares": lam[2]})
        improved = val["total"] < best_val - 1e-6
        if improved:
            best_val, bad_epochs = val["total"], 0
            safe_torch_save({"model": model.state_dict(), "epoch": epoch,
                        "best_val": best_val}, os.path.join(rdir, "best.pt"))
        else:
            bad_epochs += 1
        safe_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "lambdas": weighting.lambdas,
                    "epoch": epoch, "best_val": best_val, "bad_epochs": bad_epochs,
                    "global_step": global_step}, ckpt_path)
        if weighting.history and use_physics:
            save_json(weighting.history, os.path.join(rdir, "lambdas.json"))
        logger.info("Epoch %3d | train=%.4f | val=%.4f | val_rmse=%.3f | R2=%.3f | "
                    "lam=(%.2f/%.2f/%.2f) | lr=%.1e | bad=%d",
                    epoch, train_loss, val["total"], val["val_rmse"], val["val_r2"],
                    lam[0], lam[1], lam[2], optimizer.param_groups[0]["lr"], bad_epochs)
        if bad_epochs >= patience:
            logger.info("Early stopping at epoch %d (best_val=%.4f)", epoch, best_val)
            break

    metrics = ev.evaluate_run(rdir, data)
    logger.info("Test metrics: %s", metrics)
    return {"run_dir": rdir, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="доля train-данных (эксперимент дефицита данных)")
    parser.add_argument("--no-physics", action="store_true",
                        help="SE-ResNet без физических потерь (абляция)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    overrides = {}
    if args.epochs:
        overrides["training"] = {"epochs": args.epochs}
    if args.no_physics:
        overrides["model"] = {"use_physics": False}
    result = train_model(cfg, args.run_name, fraction=args.fraction,
                         resume=args.resume, overrides=overrides)
    print("Run completed:", result["run_dir"])


if __name__ == "__main__":
    main()
