"""Rolling-origin схема валидации: единая реализация для всего проекта."""

import pandas as pd

from . import config


def rolling_origin_splits(df: pd.DataFrame,
                          window: int | None = config.MAIN_WINDOW,
                          horizon: int = config.HORIZON,
                          test_start: str = config.TEST_START,
                          test_end: str = config.TEST_END) -> list[dict]:
    """Пары (обучающее окно, тестовая точка) для rolling-origin evaluation.

    window — размер скользящего окна обучения в месяцах; ``None`` означает
    расширяющееся окно (обучение на всех месяцах с начала ряда до теста).
    Тестовыми считаются месяцы с датой в [test_start, test_end]; для каждого
    такого месяца train_end — индекс предсказываемого месяца, train_start —
    начало окна.

    Возвращает список словарей с ключами:
    train_start, train_end, test_idx, train_dates, test_date.
    """
    dates = pd.to_datetime(df["date"])
    start, end = pd.Timestamp(test_start), pd.Timestamp(test_end)

    first_t = window if window is not None else 1
    splits = []
    for t in range(first_t, len(df) - horizon + 1):
        test_idx = t + horizon - 1
        test_date = dates.iloc[test_idx]
        if test_date < start or test_date > end:
            continue
        splits.append({
            "train_start": 0 if window is None else t - window,
            "train_end": t,
            "test_idx": test_idx,
            "train_dates": (dates.iloc[0 if window is None else t - window], dates.iloc[t - 1]),
            "test_date": test_date,
        })
    return splits


def validate_splits(splits: list[dict],
                    window: int | None = config.MAIN_WINDOW,
                    test_start: str = config.TEST_START,
                    test_end: str = config.TEST_END,
                    verbose: bool = True) -> None:
    """Проверить, что схема не содержит look-ahead bias и разрывов."""
    def say(msg: str) -> None:
        if verbose:
            print(msg)

    assert splits, "пустая схема: ни один месяц не попал в тестовый период"
    for s in splits:
        assert s["train_end"] <= s["test_idx"], "Train заходит в тест!"
    say("\nOK: train всегда строго до test (нет look-ahead bias)")

    if window is None:
        for s in splits:
            assert s["train_start"] == 0, "Расширяющееся окно должно начинаться с начала ряда"
        say("OK: расширяющееся окно стартует с начала ряда")
    else:
        for s in splits:
            assert s["train_end"] - s["train_start"] == window
        say(f"OK: каждое окно ровно {window} месяцев")

    test_indices = [s["test_idx"] for s in splits]
    assert test_indices == list(range(test_indices[0], test_indices[0] + len(splits)))
    say("OK: тестовые точки идут подряд")

    start, end = pd.Timestamp(test_start), pd.Timestamp(test_end)
    assert all(start <= s["test_date"] <= end for s in splits)
    say(f"OK: все тестовые месяцы внутри {start.date()} … {end.date()}")


def build_splits(df: pd.DataFrame, save: bool = True) -> list[dict]:
    """Построить схему для основной конфигурации, проверить и сохранить в CSV."""
    config.ensure_dirs()

    splits = rolling_origin_splits(df)
    window_desc = ("расширяющееся (вся история до теста)"
                   if config.MAIN_WINDOW is None
                   else f"{config.MAIN_WINDOW} месяцев (скользящее)")
    print(f"Всего месяцев в данных: {len(df)}")
    print(f"Окно обучения: {window_desc}, горизонт: {config.HORIZON}")
    print(f"Тестовая выборка: {config.TEST_START} … {config.TEST_END}")
    print(f"Тестовых точек (прогнозов): {len(splits)}")
    print(f"Первый прогноз: обучаемся на {splits[0]['train_dates'][0].date()}–"
          f"{splits[0]['train_dates'][1].date()}, "
          f"предсказываем {splits[0]['test_date'].date()}")
    print(f"Последний прогноз: обучаемся на {splits[-1]['train_dates'][0].date()}–"
          f"{splits[-1]['train_dates'][1].date()}, "
          f"предсказываем {splits[-1]['test_date'].date()}")

    validate_splits(splits)

    if save:
        pd.DataFrame(splits).to_csv(config.SPLITS_CSV, index=False)
        print(f"\nSplits сохранены в {config.SPLITS_CSV.relative_to(config.ROOT)}")
    return splits
