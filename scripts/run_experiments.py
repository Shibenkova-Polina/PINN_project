"""Оркестратор вычислительных экспериментов главы 4.

Этапы (с маркерами завершения, поддерживается прерывание/продолжение):
    data       - проверка/подготовка обработанных данных;
    baselines  - Соарес, Ridge, Random Forest, Gradient Boosting;
    main       - абляционная лестница PINN и SE-ResNet (data-only);
    scarcity   - 50% / 10% / 5% train с калибровкой физики только по подвыборке;
    noise      - устойчивость к шуму 0/5/10/15/20% в сырых каналах;
    report     - сводная таблица, графики и numerical diagnostics для диплома.

Запуск:  python scripts/run_experiments.py --stage all
         python scripts/run_experiments.py --stage main --force
"""

import argparse
import os
import sys
import time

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

# Итоговые прогоны (v2, протокол extrap): гибрид HybridPINN (hill, corr_bound 0.5, w_mse 0.05)
# и контроль SE-ResNet. Старые ступени абляции (APG/GradNorm) сохранены для истории, но в
# итоговой таблице не используются: по результатам они не превосходят базовые модели.
HYBRID_OVERRIDES = {"model": {"arch": "hybrid", "shape": "hill", "corr_bound": 0.5},
                    "weighting": {"mode": "fixed", "init_weights": [1.0, 0.05, 0.0]},
                    "data": {"split_mode": "wob_extrapolation"}}  # протокол extrap
MAIN_RUNS = ["pinn_naive", "seresnet_dataonly", "pinn_gradnorm",
             "pinn_apg_gradnorm", "pinn_apg"]
MAIN_LABELS = {
    "pinn_naive": "PINN (фиксированная физика, без APG)",
    "seresnet_dataonly": "SE-ResNet (data-only)",
    "pinn_gradnorm": "PINN + learnable physics + GradNorm",
    "pinn_apg_gradnorm": "PINN + APG + GradNorm",
    "pinn_apg": "PINN + APG (предлагаемая модель)",
}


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
    """Реальные данные Volve: data/processed/volve.csv (Equinor Open Data Licence).

    Синтетический генератор не используется: его больше нет в проекте. Если файла нет,
    выполнение останавливается с понятной ошибкой, а не подменяет данные.
    """
    path = os.path.join(ROOT, cfg["data"]["processed_file"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"Нет обработанных данных: {path}. Подготовьте Volve 15/9-F-9A.")
    print(f"data: OK ({path})")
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
        logger.info("Прогон %s уже завершён — пропускаю", run_name)
        return
    t0 = time.time()
    train_model(cfg, run_name, fraction=fraction, overrides=overrides,
                data=data if fraction >= 1.0 else None, logger=logger)
    logger.info("Прогон %s завершён за %.1f с", run_name, time.time() - t0)


def stage_main(cfg: dict, data: dict, force: bool) -> None:
    if stage_done("main", force):
        print("main: уже выполнено")
        return
    train_run(cfg, data, "pinn_naive", force=force,
              overrides={"model": {"use_apg": False, "learnable_physics": False,
                                   "a_priori_physics": True},
                         "weighting": {"mode": "fixed"}})
    train_run(cfg, data, "seresnet_dataonly", force=force,
              overrides={"model": {"use_physics": False, "use_apg": False}})
    train_run(cfg, data, "pinn_gradnorm", force=force,
              overrides={"model": {"use_apg": False, "learnable_physics": True},
                         "weighting": {"mode": "gradnorm"}})
    train_run(cfg, data, "pinn_apg_gradnorm", force=force,
              overrides={"model": {"use_apg": True, "learnable_physics": True},
                         "weighting": {"mode": "gradnorm"}})
    train_run(cfg, data, "pinn_apg", force=force,
              overrides={"model": {"use_apg": True, "learnable_physics": True},
                         "weighting": {"mode": "fixed"}})
    # Протокол extrap: данные готовятся внутри train_model (передача data отключена, иначе
    # переопределение split_mode было бы проигнорировано).
    if force or not run_completed("hybrid_extrap", cfg["paths"]["results_root"]):
        train_model(cfg, "hybrid_extrap", overrides=HYBRID_OVERRIDES, data=None, logger=logger)
    finish_stage("main")


def stage_scarcity(cfg: dict, data: dict, force: bool) -> None:
    if stage_done("scarcity", force):
        print("scarcity: уже выполнено")
        return
    for fraction in cfg["experiments"]["train_fractions"]:
        tag = str(fraction).replace(".", "")
        train_run(cfg, data, f"seresnet_dataonly_f{tag}", fraction=fraction, force=force,
                  overrides={"model": {"use_physics": False, "use_apg": False}})
        train_run(cfg, data, f"pinn_apg_f{tag}", fraction=fraction, force=force,
                  overrides={"model": {"use_apg": True, "learnable_physics": True},
                             "weighting": {"mode": "fixed"}})
    finish_stage("scarcity")


def stage_noise(cfg: dict, data: dict, force: bool) -> None:
    if stage_done("noise", force):
        print("noise: уже выполнено")
        return
    test_df = data["frames"]["test"]
    adapters = baselines.load_baselines(cfg, data)
    for name in MAIN_RUNS:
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
        adapters, test_df, [0] + list(cfg["experiments"]["noise_levels"]),
        train_std, engineer_cfg, data["soares_params"],
        float(test_df["db_m"].mean()))
    out_csv = os.path.join(ROOT, "results", "logs", "noise_robustness.csv")
    table.to_csv(out_csv, index=False)
    ev.plot_noise_robustness(table, os.path.join(ROOT, "results", "figures",
                                                 "noise_robustness.png"))
    logger.info("Таблица шума сохранена: %s", out_csv)
    finish_stage("noise")


def compute_diagnostics(cfg: dict, data: dict) -> dict:
    """Все количественные показатели, упоминаемые в дипломе, из реальных артефактов."""
    test_df = data["frames"]["test"]
    arrays = ev.dataset_arrays(data["datasets"]["test"])
    diag = {
        "dataset": data["meta"],
        "soares_params": data["soares_params"],
        "main": {},
        "inference": {},
    }
    for name in MAIN_RUNS:
        rdir = run_dir_of(cfg["paths"]["results_root"], name)
        if not os.path.exists(os.path.join(rdir, "best.pt")):
            continue
        cfg_run = load_json(os.path.join(rdir, "config_used.json"))
        model = ev.load_pinn_from_run(rdir, data)
        y_pred = ev.predict_torch(model, arrays)
        n_params = sum(p.numel() for p in model.parameters())
        t0 = time.perf_counter()
        for _ in range(20):
            ev.predict_torch(model, arrays)
        infer_ms_1000 = 1000.0 * (time.perf_counter() - t0) / 20 * (1000 / len(arrays["x"]))
        entry = {
            "label": MAIN_LABELS[name],
            "n_parameters": int(n_params),
            "inference_ms_per_1000": round(infer_ms_1000, 2),
            "residuals": ev.residual_diagnostics(arrays["y_true"], y_pred),
            "physics_params": {k: float(v) for k, v in model.get_physics_params().items()},
        }
        if cfg_run["model"].get("use_apg", False):
            entry["apg_gate"] = ev.apg_regime_gate(model, test_df,
                                                   data["features"], data["stats"])
        if name == "pinn_apg":
            adapter = ev.TorchAdapter(model, data["stats"], data["features"])
            entry["permutation_importance"] = ev.permutation_importance(
                adapter, test_df, data["features"])
        diag["main"][name] = entry

    # Диагностика базовых моделей
    adapters = baselines.load_baselines(cfg, data)
    for name, adapter in adapters.items():
        y_pred = adapter.predict_df(test_df)
        diag["main"][name] = {
            "label": name,
            "residuals": ev.residual_diagnostics(arrays["y_true"], y_pred),
        }
    return diag


def stage_report(cfg: dict, data: dict, force: bool) -> None:
    if stage_done("report", force):
        print("report: уже выполнено")
        return
    baseline_metrics = load_json(os.path.join(ROOT, "results", "models",
                                              "baselines", "metrics.json"))
    rows = [{"model": name, **m} for name, m in baseline_metrics.items()]
    run_names = list(MAIN_RUNS)
    for fraction in cfg["experiments"]["train_fractions"]:
        tag = str(fraction).replace(".", "")
        run_names += [f"seresnet_dataonly_f{tag}", f"pinn_apg_f{tag}"]
    run_dirs = [run_dir_of(cfg["paths"]["results_root"], n) for n in run_names]
    summary = ev.build_summary(run_dirs, rows)
    summary.to_csv(os.path.join(ROOT, "results", "logs", "summary.csv"), index=False)
    logger.info("Сводная таблица:\n%s", summary.to_string(index=False))

    fig_dir = os.path.join(ROOT, "results", "figures")
    main_df = summary[summary["model"].isin(MAIN_RUNS) |
                      summary["model"].isin(baseline_metrics)].copy()
    main_df["label"] = main_df["model"].map(lambda m: MAIN_LABELS.get(m, m))
    x = np.arange(len(main_df))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2, main_df["RMSE"], width, label="RMSE, m/h")
    ax2 = ax.twinx()
    ax2.bar(x + width / 2, main_df["R2"], width, color="orange", label="R2")
    ax.set_xticks(x)
    ax.set_xticklabels(main_df["label"], rotation=25, ha="right")
    ax.set_ylabel("RMSE, m/h")
    ax2.set_ylabel("R2")
    ax.set_title("Model comparison on test set")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "model_comparison.png"), dpi=150)
    plt.close(fig)

    scar_rows = []
    for model_prefix, label in [("pinn_apg", "PINN + APG (предлагаемая)"),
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

    diag = compute_diagnostics(cfg, data)
    save_json(diag, os.path.join(ROOT, "results", "logs", "diagnostics.json"))
    finish_stage("report")
    logger.info("Отчёт готов: results/logs/summary.csv, scarcity.csv, diagnostics.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join("configs", "config.yaml"))
    parser.add_argument("--stage", default="all",
                        choices=["all", "data", "baselines", "main",
                                 "scarcity", "noise", "report"])
    parser.add_argument("--force", action="store_true")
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
