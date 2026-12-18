"""Единая точка входа: python main.py <шаг>.

Основной пайплайн:
    all        весь пайплайн (merge -> splits -> baseline -> plots)
    merge      сборка dataset_merged.csv из сырых xlsx
    splits     rolling-origin схема валидации
    baseline   RandomWalk / SARIMAX / ARIMA + метрики
    plots      графики

Проверки устойчивости:
    windows    сравнение скользящих и расширяющегося окна обучения
    lags       чувствительность SARIMAX к лагам экзогенных
    postshock  baseline на пост-шоковом периоде (2022-01 … 2026-09)

Нейросетевые модели:
    itransformer  ITransformer на основном протоколе сплитов
    mamba         Mamba (selective SSM) на основном протоколе сплитов
    validation    валидационный выбор lookback/early stopping/ёмкости (2013–2014)
    validation_robustness  проверка ёмкости на втором окне (2011–2012)

Внешние данные:
    external          влияние внешних CPI других стран (SARIMAX)
    history           влияние расширенной истории обучения (2000–2008+)
    external_history  внешние CPI поверх расширенной истории (с 2005-01)
"""

import argparse

from src import (config, dataset, experiments, external, mamba, models, neural,
                 plots, splits, validation)


def step_merge() -> None:
    dataset.build_dataset()


def step_splits() -> None:
    splits.build_splits(dataset.load_dataset())


def step_baseline() -> None:
    models.run_baselines()


def step_plots() -> None:
    plots.make_plots()


STEPS = {
    "merge": ("Сборка датасета", step_merge),
    "splits": ("Нарезка rolling-origin", step_splits),
    "baseline": ("Baseline-модели", step_baseline),
    "plots": ("Графики", step_plots),
    "windows": ("Сравнение окон обучения", experiments.compare_windows),
    "lags": ("Проверка лагов экзогенных", experiments.compare_lags),
    "postshock": ("Baseline на пост-шоковом периоде", experiments.check_postshock),
    "itransformer": ("ITransformer", neural.run_itransformer),
    "mamba": ("Mamba", mamba.run_mamba),
    "validation": ("Валидационная настройка нейросетей", validation.tune_models),
    "validation_robustness": ("Проверка устойчивости валидации", validation.check_robustness),
    "external": ("Внешние CPI других стран", external.compare_external_cpi),
    "history": ("Расширенная история обучения", external.compare_extended_history),
    "external_history": ("Внешние CPI на расширенной истории", external.compare_external_on_extended),
}
ORDER = ["merge", "splits", "baseline", "plots"]


def run_step(name: str) -> None:
    title, fn = STEPS[name]
    print(f"\n{'=' * 60}\n== {title}\n{'=' * 60}")
    fn()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Прогноз инфляции РФ: сборка данных, валидация, baseline-модели "
                    "и проверки устойчивости.")
    parser.add_argument("step", nargs="?", default="all",
                        choices=["all", *STEPS],
                        help="какой шаг выполнить (по умолчанию all)")
    args = parser.parse_args(argv)

    config.ensure_dirs()
    for name in (ORDER if args.step == "all" else [args.step]):
        run_step(name)
    print("\nГотово.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
