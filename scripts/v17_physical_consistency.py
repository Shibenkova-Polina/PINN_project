"""v17: физическая согласованность прогнозов на экстраполяции Volve (протокол v2).

Проверяется поведение прогноза ПРИ ИЗМЕНЕНИИ ВХОДА на тестовых точках (а не только точность):
  - монотонность по нагрузке: WOB * 1.1 не должна снижать прогноз скорости проходки;
  - монотонность по оборотам: RPM * 1.1 не должна снижать прогноз;
  - положительность: прогноз ROP > 0.
Производные признаки пересчитываются точно (wob_per_rpm, tob_per_wob, скользящие средние линейны по сырым каналам).
Модели: случайный лес и градиентный бустинг (параметры протокола v2), SE-ResNet без физики (h64 b2),
гибрид (hill, b0.5, w_mse 0.05), формула Соареса–Грея (калибровка на train). Нейросети переобучаются (веса
не сохранились); seed 42, 43, 44. Аргументы командной строки — список seed (по умолчанию 42 43 44).
Выход: results/logs/v17_physical_consistency_seeds_<список>.csv.
"""
import copy, os, sys
SEEDS = [int(x) for x in sys.argv[1:]] or [42, 43, 44]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import numpy as np, pandas as pd
import compare_models as cm
import physics
from data_loader import prepare_datasets
from evaluate import TorchAdapter, SklearnAdapter, load_pinn_from_run
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from train import train_model, load_config
from utils import setup_logger, load_json, regression_metrics

LOG = os.path.join(ROOT, "results", "logs")
logger = setup_logger("v17", LOG, "v17_" + "_".join(map(str, [int(x) for x in sys.argv[1:]] or [42, 43, 44])) + ".log")
cm.logger = logger
CFG = load_config(os.path.join("configs", "config.yaml"))
FACTOR = 1.1


def scale(df, wob=1.0, rpm=1.0):
    d = df.copy()
    d["wob_kN"] = d["wob_kN"] * wob
    d["rpm"] = d["rpm"] * rpm
    d["wob_per_rpm"] = d["wob_per_rpm"] * wob / rpm
    d["tob_per_wob"] = d["tob_per_wob"] / wob
    d["wob_kN_rmean"] = d["wob_kN_rmean"] * wob
    d["rpm_rmean"] = d["rpm_rmean"] * rpm
    return d


def checks(name, pred, te, seed):
    """pred(df) -> ROP. Возвращает метрики согласованности по тестовым точкам."""
    base = pred(te)
    up_w = pred(scale(te, wob=FACTOR))
    up_r = pred(scale(te, rpm=FACTOR))
    dw, dr = up_w - base, up_r - base
    out = []
    for nm, d in [("wob_up_drop", dw), ("rpm_up_drop", dr)]:
        viol = d < 0
        out.append({"model": name, "seed": seed, "check": nm,
                    "violation_share": float(np.mean(viol)),
                    "median_drop_if_violated": float(np.median(-d[viol])) if viol.any() else 0.0})
    out.append({"model": name, "seed": seed, "check": "nonpositive_share",
                "violation_share": float(np.mean(base <= 0)), "median_drop_if_violated": 0.0})
    m = regression_metrics(te["rop_mh"].to_numpy(), base)
    out.append({"model": name, "seed": seed, "check": "test_RMSE", "violation_share": m["RMSE"],
                "median_drop_if_violated": 0.0})
    return out


if __name__ == "__main__":
    rows = []
    for seed in SEEDS:
        c = copy.deepcopy(CFG); c["seed"] = seed
        c["data"]["split_mode"] = "wob_extrapolation"
        data = prepare_datasets(c)
        tr, te = data["frames"]["train"], data["frames"]["test"]
        feats = data["features"]
        logger.info("seed %d: train %d, test %d", seed, len(tr), len(te))

        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=1.0,
                                   random_state=seed, n_jobs=2).fit(tr[feats].to_numpy(), tr["rop_mh"].to_numpy())
        gb = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=5,
                                       subsample=0.8, random_state=seed).fit(tr[feats].to_numpy(), tr["rop_mh"].to_numpy())
        rows += checks("rf", SklearnAdapter(rf, feats).predict_df, te, seed)
        rows += checks("gb", SklearnAdapter(gb, feats).predict_df, te, seed)

        db = float(te["db_m"].mean())
        sx = lambda df: physics.soares_rop_numpy(df["wob_kN"].to_numpy(), df["rpm"].to_numpy(), bit_diameter=db,
                                                 rock_strength=data["stats"]["ccs"], params=data["soares_params"])
        rows += checks("soares_physics", sx, te, seed)

        for name, cfg in [("seresnet_nophys", cm.dataonly_cfg(c, 64, 2, seed=seed)),
                          ("hybrid_pinn", cm.hybrid_cfg(c, "hill", 0.5, 0.05, seed=seed))]:
            res = train_model(cfg, f"v17_{name}_s{seed}", data=data, logger=logger)
            rdir = res["run_dir"]
            model = load_pinn_from_run(rdir, data)
            ad = TorchAdapter(model, data["stats"], feats)
            rows += checks(name, ad.predict_df, te, seed)
            pd.DataFrame(rows).to_csv(os.path.join(LOG, "v17_physical_consistency_seeds_" + "_".join(map(str, SEEDS)) + ".csv"), index=False)
            logger.info("%s seed %d done", name, seed)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(LOG, "v17_physical_consistency_seeds_" + "_".join(map(str, SEEDS)) + ".csv"), index=False)
    print(df.groupby(["model", "check"]).agg(share=("violation_share", "mean"),
                                           drop=("median_drop_if_violated", "mean")).round(4).to_string(), flush=True)
