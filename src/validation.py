"""Валидационная настройка нейросетевых моделей.

Выбор гиперпараметров (lookback, ёмкость d_model, early stopping) делается
только на валидационном периоде 2013-01 … 2014-12 — до теста
2015-01 … 2021-12. Тестовые точки в выборе не участвуют. Сетка фиксирована:
lookback-варианты считаются при исходной ёмкости VALID_BASE_D_MODEL,
варианты ёмкости — при лучшем lookback, early stopping — при лучшем lookback
и исходной ёмкости. Это делает перезапуск настройки воспроизводимым независимо
от текущих значений NEURAL_D_MODEL / MAMBA_D_MODEL в конфиге.
"""

import pandas as pd

from . import config, mamba, neural
from .dataset import load_dataset
from .splits import rolling_origin_splits, validate_splits


def _cfg_and_factory(model_name: str, lookback: int, early_stopping: bool,
                     d_model: int | None = None):
    if model_name == "ITransformer":
        cfg = neural._model_config()
        cfg["lookback"] = lookback
        cfg["seq_len"] = lookback
        cfg["early_stopping"] = early_stopping
        if d_model is not None:
            cfg["d_model"] = d_model

        def factory():
            return neural.ITransformer(
                cfg["seq_len"], cfg["d_model"], cfg["n_heads"], cfg["n_layers"],
                cfg["d_ff"], cfg["dropout"])
    else:
        cfg = mamba._mamba_config()
        cfg["lookback"] = lookback
        cfg["early_stopping"] = early_stopping
        if d_model is not None:
            cfg["d_model"] = d_model

        def factory():
            return mamba.TimeSeriesMamba(
                len(cfg["variables"]), cfg["d_model"], cfg["d_state"],
                cfg["d_conv"], cfg["expand"], cfg["n_layers"], cfg["dropout"])
    return cfg, factory


def _validation_run(model_name: str, df: pd.DataFrame, splits: list[dict],
                    lookback: int, early_stopping: bool,
                    d_model: int | None = None) -> dict:
    print(f"\n>>> {model_name}: lookback={lookback}, d_model={d_model}, "
          f"early_stopping={early_stopping}", flush=True)
    cfg, factory = _cfg_and_factory(model_name, lookback, early_stopping, d_model)
    res_df, _ = neural.run_neural_model(
        model_name, cfg, factory, None, None, "pred", df=df, splits=splits, save=False)
    row = res_df.iloc[0]
    return {
        "model": model_name,
        "lookback": lookback,
        "d_model": int(cfg["d_model"]),
        "early_stopping": early_stopping,
        "RMSE": float(row["RMSE"]),
        "MAE": float(row["MAE"]),
        "DirAcc": float(row["DirAcc"]),
        "DirAcc_n": int(row["DirAcc_n"]),
        "n": int(row["n"]),
    }


def tune_models(df: pd.DataFrame | None = None, save: bool = True):
    """Подобрать lookback, ёмкость и early stopping для ITransformer и Mamba."""
    if df is None:
        df = load_dataset()
    splits = rolling_origin_splits(df, test_start=config.VALID_START,
                                   test_end=config.VALID_END)
    validate_splits(splits, test_start=config.VALID_START,
                    test_end=config.VALID_END, verbose=False)
    print(f"Валидационный период: {splits[0]['test_date'].date()} … "
          f"{splits[-1]['test_date'].date()} ({len(splits)} точек)")
    print(f"Кандидаты lookback: {config.VALID_LOOKBACKS}; ёмкости: "
          f"{config.VALID_CAPACITIES}; early stopping — "
          f"val_size={config.EARLY_STOPPING_VAL_SIZE}, "
          f"patience={config.EARLY_STOPPING_PATIENCE}")

    rows = []
    selected = {}
    for model_name in ("ITransformer", "Mamba"):
        base_dm = config.VALID_BASE_D_MODEL[model_name]

        # 1) lookback при исходной ёмкости
        fixed_rows = []
        for lookback in config.VALID_LOOKBACKS:
            row = _validation_run(model_name, df, splits, lookback, False,
                                  d_model=base_dm)
            fixed_rows.append(row)
            rows.append(row)

        best_fixed = min(fixed_rows, key=lambda r: (r["RMSE"], r["MAE"]))
        best_lookback = int(best_fixed["lookback"])

        # 2) варианты ёмкости при лучшем lookback
        capacity_rows = []
        for dm in config.VALID_CAPACITIES[model_name]:
            if dm == base_dm:
                continue
            row = _validation_run(model_name, df, splits, best_lookback, False,
                                  d_model=dm)
            capacity_rows.append(row)
            rows.append(row)

        # 3) early stopping при лучшем lookback и исходной ёмкости
        es_row = _validation_run(model_name, df, splits, best_lookback, True,
                                 d_model=base_dm)
        rows.append(es_row)

        candidates = fixed_rows + capacity_rows + [es_row]
        best = min(candidates, key=lambda r: (r["RMSE"], r["MAE"]))
        selected[model_name] = {
            "lookback": int(best["lookback"]),
            "d_model": int(best["d_model"]),
            "early_stopping": bool(best["early_stopping"]),
        }

    out = pd.DataFrame(rows)[
        ["model", "lookback", "d_model", "early_stopping",
         "RMSE", "MAE", "DirAcc", "DirAcc_n", "n"]]
    out["best_on_fold"] = False
    for idx, row in out.iterrows():
        sel = selected[row["model"]]
        if int(row["lookback"]) == sel["lookback"] and \
                int(row["d_model"]) == sel["d_model"] and \
                bool(row["early_stopping"]) == sel["early_stopping"]:
            out.at[idx, "best_on_fold"] = True

    if save:
        config.ensure_dirs()
        out.to_csv(config.VALIDATION_RESULTS_CSV, index=False)
        print(f"\nСохранено в {config.VALIDATION_RESULTS_CSV.relative_to(config.ROOT)}")

    print("\n=== ВАЛИДАЦИОННАЯ НАСТРОЙКА (2013-01 … 2014-12) ===")
    print(out.to_string(index=False))
    print("\nЛучшие на валидационном окне (best_on_fold):")
    for model_name, cfg_sel in selected.items():
        print(f"  {model_name}: lookback={cfg_sel['lookback']}, "
              f"d_model={cfg_sel['d_model']}, "
              f"early_stopping={cfg_sel['early_stopping']}")
    return out, selected


def check_robustness(save: bool = True) -> pd.DataFrame:
    """Проверить выбранную ёмкость на втором валидационном окне 2011-01…2012-12."""
    df = load_dataset()
    splits = rolling_origin_splits(df, test_start=config.VALID_ROBUST_START,
                                   test_end=config.VALID_ROBUST_END)
    validate_splits(splits, test_start=config.VALID_ROBUST_START,
                    test_end=config.VALID_ROBUST_END, verbose=False)
    print(f"Второе валидационное окно: {splits[0]['test_date'].date()} … "
          f"{splits[-1]['test_date'].date()} ({len(splits)} точек)")
    lookback = config.NEURAL_LOOKBACK

    rows = []
    for model_name in ("ITransformer", "Mamba"):
        for dm in config.VALID_ROBUSTNESS_CAPACITIES[model_name]:
            rows.append(_validation_run(model_name, df, splits, lookback, False,
                                        d_model=dm))
    out = pd.DataFrame(rows)[
        ["model", "lookback", "d_model", "early_stopping",
         "RMSE", "MAE", "DirAcc", "DirAcc_n", "n"]]
    if save:
        config.ensure_dirs()
        out.to_csv(config.VALID_ROBUSTNESS_CSV, index=False)
        print(f"\nСохранено в {config.VALID_ROBUSTNESS_CSV.relative_to(config.ROOT)}")
    print("\n=== ПРОВЕРКА УСТОЙЧИВОСТИ (2011-01 … 2012-12) ===")
    print(out.to_string(index=False))
    return out
