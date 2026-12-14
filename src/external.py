"""Эксперименты с внешними CPI других стран и расширенной историей.

1. ``compare_external_cpi`` — добавляет к SARIMAX инфляцию других стран
   (OECD KEI, y/y, с лагом 1) и сравнивает варианты на базовой истории
   (с 2013-09) и основном тесте 2015-01 … 2021-12 (84 точки).
2. ``compare_extended_history`` — сравнивает начала истории 2013-09, 2008-01,
   2005-01 и 2000-01 на одном тестовом периоде.
3. ``compare_external_on_extended`` — внешние CPI поверх истории с 2005-01.

Сборка расширенных датасетов живёт в ``src/dataset.py``; основной датасет
(``dataset_merged.csv``) использует ``config.MAIN_HISTORY_START`` (2005-01).
"""

import pandas as pd

from . import config
from .dataset import build_base_dataset, build_extended_dataset, load_external_cpi
from .models import evaluate, evaluate_models, run_sarimax
from .splits import rolling_origin_splits, validate_splits


def _lagged_base(df: pd.DataFrame, lag: int) -> pd.DataFrame:
    df = df.copy()
    for col in config.EXOG_COLS:
        df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


# ---------- 1. ВНЕШНИЕ CPI ----------
def compare_external_cpi(df: pd.DataFrame | None = None, save: bool = True) -> pd.DataFrame:
    """Сравнить SARIMAX с базовыми экзогенными и с добавлением внешних CPI."""
    if df is None:
        # для эксперимента с внешними CPI по умолчанию берём базовую историю,
        # чтобы отделить эффект внешних рядов от эффекта длины истории
        df = build_base_dataset()
    splits = rolling_origin_splits(df)
    validate_splits(splits, verbose=False)

    prepared = _lagged_base(df, config.EXOG_LAG).merge(load_external_cpi(), on="date", how="left")
    ext_cols = [c for c in prepared.columns if c.startswith("cpi_")]
    for col in ext_cols:
        prepared[f"{col}_lag{config.EXOG_LAG}"] = prepared[col].shift(config.EXOG_LAG)

    base_cols = [f"{c}_lag{config.EXOG_LAG}" for c in config.EXOG_COLS]
    rows = []
    for name, extra in config.EXTERNAL_SCHEMES:
        exog_cols = base_cols + [f"{c}_lag{config.EXOG_LAG}" for c in extra]
        run = run_sarimax(prepared, splits, exog_cols, verbose=False)
        res = evaluate(run["name"], run["y_true"], run["y_pred"], run["y_prev"])
        res = {"scheme": name, **res, "exog_count": len(exog_cols), "fallback": run["failed"]}
        rows.append(res)

    out = pd.DataFrame(rows)[
        ["scheme", "model", "exog_count", "RMSE", "MAE", "DirAcc", "DirAcc_n", "n", "fallback"]]
    if save:
        config.ensure_dirs()
        out.to_csv(config.EXTERNAL_RESULTS_CSV, index=False)
        print(f"Сохранено в {config.EXTERNAL_RESULTS_CSV.relative_to(config.ROOT)}")

    print(f"Тестовых точек: {len(splits)}; история с {df['date'].min().date()}; "
          f"модель — SARIMAX с exog на лаге 1")
    print("\n=== ВЛИЯНИЕ ВНЕШНИХ CPI (SARIMAX) ===")
    print(out.to_string(index=False))
    return out


# ---------- 2. РАСШИРЕННАЯ ИСТОРИЯ ----------
def compare_external_on_extended(save: bool = True) -> pd.DataFrame:
    """Проверить внешние CPI поверх расширенной истории (с 2005-01)."""
    df = build_extended_dataset(config.EXTERNAL_HISTORY_START)
    out = compare_external_cpi(df=df, save=False)
    if save:
        config.ensure_dirs()
        out.to_csv(config.EXTERNAL_HISTORY_RESULTS_CSV, index=False)
        print(f"Сохранено в {config.EXTERNAL_HISTORY_RESULTS_CSV.relative_to(config.ROOT)}")
    return out


def compare_extended_history(base_df: pd.DataFrame | None = None, save: bool = True) -> pd.DataFrame:
    """Прогнать baseline при разных началах истории на одном тесте 2015-2021."""
    base = build_base_dataset() if base_df is None else base_df
    rows = []
    for start in config.HISTORY_STARTS:
        df = base.copy() if start == "2013-09-01" else build_extended_dataset(start)
        if start != "2013-09-01" and df[["inflation", "rate", "brent", "usd_rub"]].isna().any().any():
            print(f"  ВНИМАНИЕ: пропуски в расширенном ряде с {start}")
        splits = rolling_origin_splits(df)
        validate_splits(splits, verbose=False)
        res, _, runs = evaluate_models(df, splits, verbose=False)
        fb = {r["name"]: r["failed"] for r in runs}
        res.insert(0, "history_start", start)
        res["train_months_before_test"] = splits[0]["train_end"]
        res["fallback"] = res["model"].map(fb).fillna(0).astype(int)
        rows.append(res)
        print(f"  история с {start}: {len(df)} месяцев, первый тест {splits[0]['test_date'].date()}, "
              f"обучающих месяцев до него: {splits[0]['train_end']}", flush=True)

    out = pd.concat(rows, ignore_index=True)
    extended_full = build_extended_dataset(config.HISTORY_STARTS[-1])
    if save:
        config.ensure_dirs()
        extended_full.to_csv(config.EXTENDED_DATASET_CSV, index=False)
        out.to_csv(config.HISTORY_RESULTS_CSV, index=False)
        print(f"Сохранено в {config.EXTENDED_DATASET_CSV.relative_to(config.ROOT)} "
              f"и {config.HISTORY_RESULTS_CSV.relative_to(config.ROOT)}")
    print("\n=== ВЛИЯНИЕ ДЛИНЫ ИСТОРИИ (те же 84 точки, 2015-01…2021-12) ===")
    print(out[["history_start", "train_months_before_test", "model",
               "RMSE", "MAE", "DirAcc", "DirAcc_n"]].to_string(index=False))
    return out
