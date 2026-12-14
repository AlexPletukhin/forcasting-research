"""Baseline-модели, метрики и rolling-origin оценка."""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from . import config
from .dataset import load_dataset
from .splits import rolling_origin_splits

warnings.filterwarnings("ignore")


# ---------- МЕТРИКИ ----------
def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))


def directional_accuracy(y_true, y_pred, y_prev):
    """Доля верно предсказанных направлений изменения инфляции.

    Правило:
    - наблюдаемые значения без изменения (y_true == y_prev) исключаются:
      у фактического изменения нет направления, сравнивать не с чем;
    - оставшиеся точки оцениваются все: прогноз «без изменений»
      (y_pred == y_prev) считается промахом, потому что движение произошло.

    Возвращает (accuracy, n_used). Для RandomWalk, который всегда прогнозирует
    y_prev, это даёт 0.0 на всех точках с движением — явный результат вместо NaN:
    наивная модель просто не делает направленных прогнозов.
    """
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    y_prev = np.array(y_prev, dtype=float)
    true_dir = np.sign(y_true - y_prev)
    pred_dir = np.sign(y_pred - y_prev)
    mask = true_dir != 0
    n_used = int(mask.sum())
    if n_used == 0:
        return float("nan"), 0
    return float(np.mean(true_dir[mask] == pred_dir[mask])), n_used


def evaluate(name: str, y_true, y_pred, y_prev) -> dict:
    acc, n_dir = directional_accuracy(y_true, y_pred, y_prev)
    return {
        "model": name,
        "RMSE": round(rmse(y_true, y_pred), 4),
        "MAE": round(mae(y_true, y_pred), 4),
        "DirAcc": round(acc, 4),
        "DirAcc_n": n_dir,
        "n": len(y_true),
    }


# ---------- ЭКЗОГЕННЫЕ ----------
def _exog_lags(exog_lags: dict[str, int] | None) -> dict[str, int]:
    if exog_lags is None:
        return {col: config.EXOG_LAG for col in config.EXOG_COLS}
    return exog_lags


def exog_columns(exog_lags: dict[str, int] | None = None) -> list[str]:
    """Имена столбцов экзогенных с учётом лагов."""
    lags = _exog_lags(exog_lags)
    return [f"{col}_lag{lags[col]}" for col in config.EXOG_COLS]


def _prepare(df: pd.DataFrame, exog_lags: dict[str, int] | None = None) -> pd.DataFrame:
    """Добавить экзогенные переменные с нужными лагами."""
    lags = _exog_lags(exog_lags)
    df = df.copy()
    for col in config.EXOG_COLS:
        df[f"{col}_lag{lags[col]}"] = df[col].shift(lags[col])
    return df


# ---------- МОДЕЛИ ----------
def run_random_walk(df: pd.DataFrame, splits: list[dict]) -> dict:
    """Наивный прогноз: значение предыдущего месяца."""
    y_true, y_pred, y_prev = [], [], []
    for s in splits:
        t = s["test_idx"]
        y_true.append(df["inflation"].iloc[t])
        y_pred.append(df["inflation"].iloc[t - 1])
        y_prev.append(df["inflation"].iloc[t - 1])
    return {"name": "RandomWalk", "y_true": y_true, "y_pred": y_pred, "y_prev": y_prev,
            "failed": 0}


def run_sarimax(df: pd.DataFrame, splits: list[dict], exog_cols: list[str],
                verbose: bool = False) -> dict:
    """SARIMAX с экзогенными переменными на заданных лагах."""
    y_true, y_pred, y_prev = [], [], []
    failed = 0
    for i, s in enumerate(splits):
        train = df.iloc[s["train_start"]:s["train_end"]]
        t = s["test_idx"]
        y_train = train["inflation"].to_numpy(dtype=float)
        X_train = train[exog_cols].to_numpy(dtype=float)
        # первые строки расширяющегося окна могут не иметь лагированных значений
        usable = np.isfinite(y_train) & np.all(np.isfinite(X_train), axis=1)
        y_train = y_train[usable]
        X_train = X_train[usable]
        X_test = df[exog_cols].iloc[[t]].to_numpy(dtype=float)
        try:
            if len(y_train) < 3 or not np.all(np.isfinite(X_test)):
                raise ValueError("недостаточно данных для оценки SARIMAX")
            model = SARIMAX(y_train, exog=X_train, order=config.SARIMAX_ORDER,
                            enforce_stationarity=False, enforce_invertibility=False)
            pred = float(model.fit(disp=False).forecast(exog=X_test)[0])
        except Exception:
            pred = float(y_train[-1])
            failed += 1
        y_true.append(df["inflation"].iloc[t])
        y_pred.append(pred)
        y_prev.append(df["inflation"].iloc[t - 1])
        if verbose and (i + 1) % 10 == 0:
            print(f"  SARIMAX: {i + 1}/{len(splits)}")
    return {"name": f"SARIMAX{config.SARIMAX_ORDER}+exog", "y_true": y_true,
            "y_pred": y_pred, "y_prev": y_prev, "failed": failed}


def run_arima(df: pd.DataFrame, splits: list[dict], verbose: bool = False) -> dict:
    """ARIMA без экзогенных переменных."""
    y_true, y_pred, y_prev = [], [], []
    failed = 0
    for i, s in enumerate(splits):
        train = df.iloc[s["train_start"]:s["train_end"]]
        t = s["test_idx"]
        y_train = train["inflation"].to_numpy(dtype=float)
        try:
            pred = float(ARIMA(y_train, order=config.ARIMA_ORDER).fit().forecast(steps=1)[0])
        except Exception:
            pred = float(y_train[-1])
            failed += 1
        y_true.append(df["inflation"].iloc[t])
        y_pred.append(pred)
        y_prev.append(df["inflation"].iloc[t - 1])
        if verbose and (i + 1) % 10 == 0:
            print(f"  ARIMA: {i + 1}/{len(splits)}")
    return {"name": f"ARIMA{config.ARIMA_ORDER}", "y_true": y_true,
            "y_pred": y_pred, "y_prev": y_prev, "failed": failed}


def evaluate_models(df: pd.DataFrame, splits: list[dict],
                    exog_lags: dict[str, int] | None = None,
                    verbose: bool = False):
    """Прогнать все три модели на заданной схеме.

    Возвращает (таблица метрик, поточечные прогнозы, список прогонов).
    """
    prepared = _prepare(df, exog_lags)
    exog_cols = exog_columns(exog_lags)
    runs = [
        run_random_walk(prepared, splits),
        run_sarimax(prepared, splits, exog_cols, verbose=verbose),
        run_arima(prepared, splits, verbose=verbose),
    ]
    results = [evaluate(r["name"], r["y_true"], r["y_pred"], r["y_prev"]) for r in runs]
    preds_df = pd.DataFrame({
        "test_date": [s["test_date"] for s in splits],
        "y_true": runs[0]["y_true"],
        "y_prev": runs[0]["y_prev"],
        "pred_random_walk": runs[0]["y_pred"],
        "pred_sarimax": runs[1]["y_pred"],
        "pred_arima": runs[2]["y_pred"],
    })
    return pd.DataFrame(results), preds_df, runs


def run_baselines(df: pd.DataFrame | None = None, save: bool = True):
    """Прогнать baseline на основной конфигурации и вернуть (метрики, прогнозы)."""
    config.ensure_dirs()
    if df is None:
        df = load_dataset()
    splits = rolling_origin_splits(df)
    print(f"Тестовых точек: {len(splits)}")

    res_df, preds_df, runs = evaluate_models(df, splits, verbose=True)

    print("\n=== РЕЗУЛЬТАТЫ BASELINE ===")
    print(res_df.to_string(index=False))
    failures = ", ".join(f"{r['name']}={r['failed']}" for r in runs if r["failed"])
    print(f"\nFallback (не сошлось): {failures or 'нет'}")

    if save:
        res_df.to_csv(config.RESULTS_CSV, index=False)
        preds_df.to_csv(config.PREDICTIONS_CSV, index=False)
        print(f"Сохранено в {config.RESULTS_CSV.relative_to(config.ROOT)} "
              f"и {config.PREDICTIONS_CSV.relative_to(config.ROOT)}")
    return res_df, preds_df
