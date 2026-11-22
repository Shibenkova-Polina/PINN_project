"""Оркестратор экспериментов главы 4: последовательные этапы с маркерами
выполнения (можно останавливать и продолжать; повторный запуск пропускает
уже выполненные этапы).

Этапы:
    data       - подготовка обработанных данных (при отсутствии - синтетика);
    baselines  - Соарес, Ridge, Random Forest, Gradient Boosting;
    main       - PINN+GradNorm, SE-ResNet (без физики), PINN с фикс. весами;
    scarcity   - те же модели при 50% / 10% / 5% обучающих данных;
    noise      - устойчивость к шуму 5-20%;
    report     - сводная таблица и итоговые графики.

Запуск:  python scripts/run_experiments.py --stage all
         python scripts/run_experiments.py --stage main
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import baselines
import evaluate as ev
from data_loader import prepare_datasets
from train import load_config, run_dir_of, train_model
from utils import load_json, save_json, setup_logger

logger = setup_logger("experiments", os.path.join(ROOT, "results", "logs"),
                      "experiments.log")


def marker_path(stage: str) -> str:
    return os.path.join(ROOT, "results", "logs", f".stage_{stage}.done")


def stage_done(stage: str, force: bool) -> bool:
    return os.path.exists(marker_path(stage)) and not force


def finish_stage(stage: str) -> None:
    with open(marker_path(stage), "w", encoding="utf-8") as f:
        f.write("done\n")


def run_completed(run_name: str, results_root: str) -> bool:
    return os.path.exists(os.path.join(run_dir_of(results_root, run_name),
                                       "test_metrics.json"))


def ensure_data(cfg: dict, force: bool) -> None:
    if stage_done("data", force) or os.path.exists(cfg["data"]["processed_file"]):
        print("data: OK")
        return
    from make_synthetic_data import generate
    df = generate()
    os.makedirs(os.path.dirname(cfg["data"]["processed_file"]), exist_ok=True)
    df.to_csv(cfg["data"]["processed_file"], index=False)
    logger.info("Синтетический датасет сгенерирован: %d строк", len(df))
    finish_stage("data")


def stage_baselines(cfg: dict, data: dict, force: bool) -> None:
    if stage_done("baselines", force):
        print("baselines: уже выполнено")
        return
    result = baselines.fit_all_baselines(cfg, data, logger)
    logger.info("Бейзлайны обучены: %s", {k: round(v["RMSE"], 3)
                                          for k, v in result["rows"].items()})
    finish_stage("baselines")


def train_run(cfg: dict, data: dict, run_name: str, fraction: float = 1.0,
              overrides: dict = None, force: bool = False) -> None:
    if not force and run_completed(run_name, cfg["paths"]["results_root"]):
        logger.info("Прогон %s уже завершён - пропускаю", run_name)
        return
    train_model(cfg, run_name, fraction=fraction, overrides=overrides,
                data=data, logger=logger)


def stage_main(cfg: dict, data: dict, force: bool) -> None:
    if stage_done("main", force):
        print("main: уже выполнено")
        return
    train_run(cfg, data, "pinn_gradnorm", force=force)
    train_run(cfg, data, "seresnet_dataonly",
              overrides={"model": {"use_physics": False}}, force=force)
    train_run(cfg, data, "pinn_fixed",
              overrides={"weighting": {"mode": "fixed"}}, force=force)
    finish_stage("main")


def stage_scarcity(cfg: dict, data: dict, force: bool) -> None:
    if stage_done("scarcity", force):
        print("scarcity: уже выполнено")
        return
    for fraction in cfg["experiments"]["train_fractions"]:
        tag = str(fraction).replace(".", "")
        train_run(cfg, data, f"seresnet_dataonly_f{tag}", fraction=fraction,
                  overrides={"model": {"use_physics": False}}, force=force)
        train_run(cfg, data, f"pinn_gradnorm_f{tag}", fraction=fraction,
                  force=force)
    finish_stage("scarcity")


def stage_noise(cfg: dict, data: dict, force: bool) -> None:
    if stage_done("noise", force):
        print("noise: уже выполнено")
        return
    test_df = data["frames"]["test"]
    adapters = baselines.load_baselines(cfg, data)
    for name in ["pinn_gradnorm", "seresnet_dataonly", "pinn_fixed"]:
        rdir = run_dir_of(cfg["paths"]["results_root"], name)
        if not os.path.exists(os.path.join(rdir, "best.pt")):
            continue
        model = ev.load_pinn_from_run(rdir, data)
        adapters[name] = ev.TorchAdapter(model, data["stats"], data["features"])
    train_std = {c: float(data["frames"]["train"][c].std(ddof=0))
                 for c in ["wob_kN", "rpm", "tob_kNm"]}
    engineer_cfg = {k: cfg["data"].get(k, True) for k in
                    ["use_ratios", "use_rolling"]} | \
                   {"rolling_window": cfg["data"].get("rolling_window", 5)}
    table = ev.noise_robustness_table(
        adapters, test_df, cfg["experiments"]["noise_levels"], train_std,
        engineer_cfg, data["soares_params"],
        float(test_df["db_m"].mean()))
    out_csv = os.path.join(ROOT, "results", "logs", "noise_robustness.csv")
    table.to_csv(out_csv, index=False)
    ev.plot_noise_robustness(table, os.path.join(ROOT, "results", "figures",
                                                 "noise_robustness.png"))
    logger.info("Таблица шума сохранена: %s", out_csv)
    finish_stage("noise")


def stage_report(cfg: dict, data: dict, force: bool) -> None:
    if stage_done("report", force):
        print("report: уже выполнено")
        return
    baseline_metrics = load_json(os.path.join(ROOT, "results", "models",
                                              "baselines", "metrics.json"))
    rows = [{"model": name, **m} for name, m in baseline_metrics.items()]
    run_names = ["pinn_gradnorm", "seresnet_dataonly", "pinn_fixed"]
    for fraction in cfg["experiments"]["train_fractions"]:
        tag = str(fraction).replace(".", "")
        run_names += [f"seresnet_dataonly_f{tag}", f"pinn_gradnorm_f{tag}"]
    run_dirs = [run_dir_of(cfg["paths"]["results_root"], n) for n in run_names]
    summary = ev.build_summary(run_dirs, rows)
    summary_path = os.path.join(ROOT, "results", "logs", "summary.csv")
    summary.to_csv(summary_path, index=False)
    logger.info("Сводная таблица:\n%s", summary.to_string(index=False))

    fig_dir = os.path.join(ROOT, "results", "figures")
    main_df = summary[~summary["model"].str.contains(r"_f\d+$", regex=True)]
    x = np.arange(len(main_df))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2, main_df["RMSE"], width, label="RMSE, m/h")
    ax2 = ax.twinx()
    ax2.bar(x + width / 2, main_df["R2"], width, color="orange", label="R2")
    ax.set_xticks(x)
    ax.set_xticklabels(main_df["model"], rotation=20, ha="right")
    ax.set_ylabel("RMSE, m/h")
    ax2.set_ylabel("R2")
    ax.set_title("Model comparison on test set")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "model_comparison.png"), dpi=150)
    plt.close(fig)

    scar_rows = []
    for model_prefix, label in [("pinn_gradnorm", "PINN+GradNorm"),
                                ("seresnet_dataonly", "SE-ResNet (data-only)")]:
        for fraction in [1.0] + list(cfg["experiments"]["train_fractions"]):
            tag = "" if fraction == 1.0 else f"_f{str(fraction).replace('.', '')}"
            rdir = run_dir_of(cfg["paths"]["results_root"], model_prefix + tag)
            mpath = os.path.join(rdir, "test_metrics.json")
            if os.path.exists(mpath):
                m = load_json(mpath)
                scar_rows.append({"model": label, "fraction": fraction,
                                  "RMSE": m["RMSE"], "R2": m["R2"]})
    if scar_rows:
        scar_df = pd.DataFrame(scar_rows)
        scar_df.to_csv(os.path.join(ROOT, "results", "logs", "scarcity.csv"),
                       index=False)
        ev.plot_scarcity(scar_df, os.path.join(fig_dir, "scarcity.png"))
    finish_stage("report")
    logger.info("Отчёт готов: results/logs/summary.csv, results/figures/")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join("configs", "config.yaml"))
    parser.add_argument("--stage", default="all",
                        choices=["all", "data", "baselines", "main",
                                 "scarcity", "noise", "report"])
    parser.add_argument("--force", action="store_true",
                        help="повторить этапы, даже если маркеры выполнения есть")
    args = parser.parse_args()
    cfg = load_config(args.config)
    stages = (["data", "baselines", "main", "scarcity", "noise", "report"]
              if args.stage == "all" else [args.stage])
    data = prepare_datasets(cfg)
    logger.info("Данные: %s", data["meta"])
    for stage in stages:
        logger.info("=== Этап: %s ===", stage)
        if stage == "data":
            ensure_data(cfg, args.force)
        elif stage == "baselines":
            stage_baselines(cfg, data, args.force)
        elif stage == "main":
            stage_main(cfg, data, args.force)
        elif stage == "scarcity":
            stage_scarcity(cfg, data, args.force)
        elif stage == "noise":
            stage_noise(cfg, data, args.force)
        elif stage == "report":
            stage_report(cfg, data, args.force)


if __name__ == "__main__":
    main()
