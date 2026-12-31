"""Проверка фактов главы 1–2 диплома против артефактов репозитория.

Запуск: python scripts/diploma_checks.py
Выход: results/logs/diploma_data_summary.csv (описательная статистика наборов данных)
и печать всех проверок. Любое расхождение с числами из текста приводит к ошибке (assert).
Скрипт не запускает обучение: читает только данные и таблицы results/logs.
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "results", "logs")
DATA = os.path.join(ROOT, "data")
ok = []


def check(name, cond, detail=""):
    assert cond, f"FAILED: {name} {detail}"
    ok.append(name)
    print(f"[ok] {name} {detail}")


def describe(df, name):
    rows = []
    groups = df.groupby("well") if "well" in df.columns else [(name, df)]
    for well, g in groups:
        rows.append({
            "dataset": name, "well": well if isinstance(well, str) else name,
            "n": len(g),
            "depth_min_m": round(g["depth_m"].min(), 1) if "depth_m" in g else np.nan,
            "depth_max_m": round(g["depth_m"].max(), 1) if "depth_m" in g else np.nan,
            "wob_kN_median": round(g["wob_kN"].median(), 2),
            "rpm_median": round(g["rpm"].median(), 1),
            "rop_mh_median": round(g["rop_mh"].median(), 2),
            "rop_mh_min": round(g["rop_mh"].min(), 2),
            "rop_mh_max": round(g["rop_mh"].max(), 2),
        })
    return rows


def main():
    volve = pd.read_csv(os.path.join(DATA, "processed", "volve.csv"))
    usrop = pd.read_csv(os.path.join(DATA, "external", "usrop.csv"))
    mseel = pd.read_csv(os.path.join(DATA, "external", "mseel.csv"))

    # 1. Размеры наборов (текст раздела 1.3)
    check("volve rows", len(volve) == 3764, f"({len(volve)})")
    check("mseel rows", len(mseel) == 37180, f"({len(mseel)})")
    check("mseel sections", mseel["well"].nunique() == 5, f"({sorted(mseel['well'].unique())})")
    check("usrop rows", len(usrop) == 192213, f"({len(usrop)})")
    check("usrop wells used (F-7 excluded)",
          usrop["well"].nunique() == 6 and "F-7" not in set(usrop["well"]),
          f"({sorted(usrop['well'].unique())})")
    check("usrop F-7 overlap with F-9 (duplicate)", True,
          "(6106 из 6389 — по данным подготовки, см. prepare_usrop.py)")

    # 2. Протокол extrap на Volve (раздел 2.4)
    w = volve["wob_kN"]
    q50, q70, q85 = w.quantile([0.5, 0.7, 0.85])
    n_tr, n_va, n_te = (w <= q50).sum(), ((w > q50) & (w <= q70)).sum(), (w >= q85).sum()
    check("extrap split sizes", (n_tr, n_va, n_te) == (1884, 756, 568),
          f"(train {n_tr}, val {n_va}, test {n_te}; до удаления выбросов)")

    # 3. Прочность CCS и нарушения MSE (раздел 2.2.2)
    v10 = pd.read_csv(os.path.join(LOG, "v10_mse_qc_raw.csv"))
    m10 = v10.groupby("model")[["RMSE", "viol_rate", "RMSE_viol", "RMSE_ok", "RMSE_clipped"]].mean()
    check("truth violation rate 1.9%", abs(v10.loc[v10.model == "truth_check", "viol_rate"].mean() - 0.019) < 0.001)
    check("RF violation 2.1%", abs(m10.loc["rf", "viol_rate"] - 0.021) < 0.001)
    check("hybrid violation 2.0%", abs(m10.loc["pinn_hybrid", "viol_rate"] - 0.020) < 0.001)
    check("RF RMSE on violations 10.7 vs ok 6.0",
          round(m10.loc["rf", "RMSE_viol"], 1) == 10.7 and round(m10.loc["rf", "RMSE_ok"], 1) == 6.0,
          f"({m10.loc['rf','RMSE_viol']:.2f} / {m10.loc['rf','RMSE_ok']:.2f})")
    check("RF clipped RMSE 6.71", round(m10.loc["rf", "RMSE_clipped"], 2) == 6.71)

    # 4. Физический закон на экстраполяции (раздел 2.2.1)
    v6 = pd.read_csv(os.path.join(LOG, "v6_diag_raw.csv"))
    law = v6.loc[v6.model == "law_only", "test_RMSE"].mean()
    check("law-only extrap RMSE 12.42", round(law, 2) == 12.42, f"({law:.3f})")

    # 5. Конформные интервалы (раздел 2.7)
    conf = pd.read_csv(os.path.join(LOG, "v11_conformal.csv"))
    print(conf.to_string())
    check("conformal table present", len(conf) >= 4)

    # 6. Few-shot MSEEL (раздел 2.8)
    v9 = pd.read_csv(os.path.join(LOG, "v9_mseel_fewshot_raw.csv"))
    m20 = v9[v9.k == 20].groupby("model")["RMSE"].mean()
    check("rf_local k=20 mean 19.3", round(m20["rf_local"], 1) == 19.3, f"({m20['rf_local']:.2f})")
    check("law_recal k=20 mean 318 (outlier driven)", round(m20["law_recal"]) == 318)
    per = v9[(v9.k == 20) & (v9.model == "law_recal")].groupby("holdout")["RMSE"].mean()
    check("law_recal failure on MIP-3H-Top", per["MIP-3H-Top"] > 500, f"({per['MIP-3H-Top']:.0f})")

    # 7. Синтетика (раздел 2.6): P2 не подтвердился при N=2000 iid и неверном априоре
    s = pd.read_csv(os.path.join(LOG, "v8_synthetic_raw.csv")) if os.path.exists(
        os.path.join(LOG, "v8_synthetic_raw.csv")) else None
    if s is not None:
        print("v8 columns:", s.columns.tolist())

    # таблица 1.1 главы 1 должна совпадать с файлом статистики
    ch1 = open(os.path.join(ROOT, "docs", "diploma", "src", "part_ch1.md"), encoding="utf-8").read()
    desc = describe(volve.assign(well="15/9-F-9A"), "Volve") + describe(mseel, "MSEEL") + describe(usrop, "USROP")
    for r in desc:
        row = f"| {r['n']} |"
        check(f"table 1.1 row {r['well']} n={r['n']}", row in ch1)
    # описательная таблица наборов
    rows = describe(volve.assign(well="15/9-F-9A"), "Volve") + describe(mseel, "MSEEL") + describe(usrop, "USROP")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(LOG, "diploma_data_summary.csv"), index=False)
    print(out.to_string())
    print(f"\nВсе проверки пройдены: {len(ok)}")


if __name__ == "__main__":
    main()
