"""Сравнительные проверки устойчивости: окна обучения, лаги экзогенных и
пост-шоковый период.

Все проверки используют одни и те же функции метрик и моделей из ``models``,
поэтому цифры сопоставимы с основным baseline.
"""

import pandas as pd

from . import config
from .dataset import load_dataset
from .models import evaluate_models
from .splits import rolling_origin_splits, validate_splits


def _load(df: pd.DataFrame | None) -> pd.DataFrame:
    return load_dataset() if df is None else df


def _common_test_start(df: pd.DataFrame, earliest_idx: int) -> pd.Timestamp:
    """Начало общего теста: не раньше, чем самой длинной схеме хватает истории."""
    earliest = pd.to_datetime(df["date"]).iloc[earliest_idx]
    return max(pd.Timestamp(config.TEST_START), earliest)


def compare_windows(df: pd.DataFrame | None = None, save: bool = True) -> pd.DataFrame:
    """Сравнить схемы окна обучения на общем тестовом периоде.

    Схемы с длинным окном имеют меньше истории в начале, поэтому все схемы
    оцениваются там, где каждая имеет полное окно обучения: от даты индекса
    max(размер окна) до TEST_END.
    """
    df = _load(df)
    dates = pd.to_datetime(df["date"])

    rolling_sizes = [w for _, w in config.WINDOW_SCHEMES if w is not None]
    max_window = max(rolling_sizes) if rolling_sizes else 0
    test_start = _common_test_start(df, max_window)

    print(f"Окна обучения: {', '.join(n for n, _ in config.WINDOW_SCHEMES)}")
    print(f"Общий тестовый период: {test_start.date()} … {config.TEST_END}")

    rows = []
    for name, window in config.WINDOW_SCHEMES:
        splits = rolling_origin_splits(df, window=window,
                                       test_start=test_start.isoformat(),
                                       test_end=config.TEST_END)
        if not splits:
            print(f"  {name}: пропущено (нет тестовых точек)")
            continue
        validate_splits(splits, window=window, test_start=test_start.isoformat(),
                        test_end=config.TEST_END, verbose=False)
        res, _, _ = evaluate_models(df, splits, verbose=False)
        res.insert(0, "window", name)
        res.insert(1, "window_size", "expanding" if window is None else window)
        res["test_from"] = splits[0]["test_date"].date().isoformat()
        res["test_to"] = splits[-1]["test_date"].date().isoformat()
        rows.append(res)
        print(f"  {name}: {len(splits)} тестовых точек")

    out = pd.concat(rows, ignore_index=True)
    if save:
        config.ensure_dirs()
        out.to_csv(config.WINDOW_RESULTS_CSV, index=False)
        print(f"Сохранено в {config.WINDOW_RESULTS_CSV.relative_to(config.ROOT)}")

    print("\n=== СРАВНЕНИЕ ОКОН ОБУЧЕНИЯ (RMSE / MAE / DirAcc) ===")
    print(out.to_string(index=False))
    return out


def compare_lags(df: pd.DataFrame | None = None, save: bool = True) -> pd.DataFrame:
    """Проверить чувствительность SARIMAX к лагам экзогенных.

    Все схемы оцениваются на общем тестовом периоде, где даже самому длинному
    лагу хватает истории внутри 12-месячного окна. RandomWalk и ARIMA от лагов
    не зависят, поэтому в таблицу попадает только SARIMAX.
    """
    df = _load(df)
    dates = pd.to_datetime(df["date"])

    max_lag = max(max(lags.values()) for _, lags in config.LAG_SCHEMES)
    # столько истории нужно, чтобы даже самому длинному лагу хватило
    # MIN_TRAIN_MONTHS пригодных строк обучения
    earliest_idx = config.MIN_TRAIN_MONTHS + max_lag
    test_start = _common_test_start(df, earliest_idx)

    print(f"Лаги экзогенных: {', '.join(n for n, _ in config.LAG_SCHEMES)}")
    print(f"Общий тестовый период: {test_start.date()} … {config.TEST_END}")

    rows = []
    for name, lags in config.LAG_SCHEMES:
        splits = rolling_origin_splits(df, test_start=test_start.isoformat(),
                                       test_end=config.TEST_END)
        validate_splits(splits, test_start=test_start.isoformat(),
                        test_end=config.TEST_END, verbose=False)
        res, _, runs = evaluate_models(df, splits, exog_lags=lags, verbose=False)
        sarimax = res[res["model"].str.startswith("SARIMAX")].copy()
        sarimax.insert(0, "lags", name)
        sarimax.insert(1, "lag_spec", ", ".join(f"{k}={lags[k]}" for k in config.EXOG_COLS))
        sarimax["test_from"] = splits[0]["test_date"].date().isoformat()
        sarimax["test_to"] = splits[-1]["test_date"].date().isoformat()
        rows.append(sarimax)
        print(f"  {name}: {len(splits)} тестовых точек, "
              f"fallback SARIMAX={runs[1]['failed']}")

    out = pd.concat(rows, ignore_index=True)
    if save:
        config.ensure_dirs()
        out.to_csv(config.LAG_RESULTS_CSV, index=False)
        print(f"Сохранено в {config.LAG_RESULTS_CSV.relative_to(config.ROOT)}")

    print("\n=== СРАВНЕНИЕ ЛАГОВ ЭКЗОГЕННЫХ (только SARIMAX) ===")
    print(out.to_string(index=False))
    return out


def check_postshock(df: pd.DataFrame | None = None, save: bool = True) -> pd.DataFrame:
    """Посчитать baseline на пост-шоковом периоде новым правилом DirAcc."""
    df = _load(df)
    splits = rolling_origin_splits(df, test_start=config.POSTSHOCK_START,
                                   test_end=config.POSTSHOCK_END)
    validate_splits(splits, test_start=config.POSTSHOCK_START,
                    test_end=config.POSTSHOCK_END, verbose=False)
    print(f"Пост-шоковый период: {splits[0]['test_date'].date()} … "
          f"{splits[-1]['test_date'].date()} ({len(splits)} точек)")

    res, _, runs = evaluate_models(df, splits, verbose=False)
    failures = ", ".join(f"{r['name']}={r['failed']}" for r in runs if r["failed"])
    print(f"Fallback (не сошлось): {failures or 'нет'}")

    if save:
        config.ensure_dirs()
        res.to_csv(config.POSTSHOCK_RESULTS_CSV, index=False)
        print(f"Сохранено в {config.POSTSHOCK_RESULTS_CSV.relative_to(config.ROOT)}")

    print("\n=== РЕЗУЛЬТАТЫ НА ПОСТ-ШОКОВОМ ПЕРИОДЕ ===")
    print(res.to_string(index=False))
    return res
