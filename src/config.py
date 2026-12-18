"""Единая конфигурация проекта: пути и параметры эксперимента.

Все пути абсолютные и вычисляются от корня репозитория, поэтому скрипты
можно запускать из любого каталога.
"""

from pathlib import Path

# ---------- ПУТИ ----------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ASSETS = ROOT / "assets"

# Сырые источники
INFLATION_FILE = DATA_RAW / "inflation_cb.xlsx"
BRENT_FILE = DATA_RAW / "DCOILBRENTEU.xlsx"
USD_FILE = DATA_RAW / "RC_F01_01_2013_T02_12_2026.xlsx"

# Промежуточные и итоговые данные
DATASET_CSV = DATA_PROCESSED / "dataset_merged.csv"
SPLITS_CSV = DATA_PROCESSED / "splits.csv"
RESULTS_CSV = DATA_PROCESSED / "baseline_results.csv"
PREDICTIONS_CSV = DATA_PROCESSED / "baseline_predictions.csv"

# Результаты проверок устойчивости
WINDOW_RESULTS_CSV = DATA_PROCESSED / "window_comparison.csv"
LAG_RESULTS_CSV = DATA_PROCESSED / "lag_comparison.csv"
POSTSHOCK_RESULTS_CSV = DATA_PROCESSED / "postshock_results.csv"

# Нейросетевые модели
ITRANSFORMER_RESULTS_CSV = DATA_PROCESSED / "itransformer_results.csv"
ITRANSFORMER_PREDICTIONS_CSV = DATA_PROCESSED / "itransformer_predictions.csv"
MAMBA_RESULTS_CSV = DATA_PROCESSED / "mamba_results.csv"
MAMBA_PREDICTIONS_CSV = DATA_PROCESSED / "mamba_predictions.csv"

# Графики
TIMESERIES_FIG = ASSETS / "fig_timeseries.png"
CORR_FIG = ASSETS / "fig_corr.png"

# ---------- СХЕМА ВАЛИДАЦИИ ----------
# Основное окно обучения: None — расширяющееся (модель обучается на всей истории
# до теста). Проверка `windows` показала, что длинные окна лучше короткого
# 12-месячного: на общем периоде 2016-09…2021-12 расширяющееся окно дало лучшие
# RMSE/MAE у SARIMAX и ARIMA.
MAIN_WINDOW: int | None = None
MIN_TRAIN_MONTHS = 12        # минимум истории для проверок с лагами
HORIZON = 1                  # на сколько месяцев вперёд прогноз
# Тест — только период до шока 2022 года: 2015-01 … 2021-12 (84 точки).
# Месяцы с 2022-01 по 2026-09 обучение видит, но не оценивает: тест на них
# смешивал бы спокойный режим с пост-шоковым.
TEST_START = "2015-01-01"    # первый тестируемый месяц
TEST_END = "2021-12-01"      # последний тестируемый месяц

# ---------- ВНЕШНИЕ ДАННЫЕ И РАСШИРЕННАЯ ИСТОРИЯ ----------
EXTERNAL_DIR = DATA_RAW / "external"
EXTERNAL_CPI_CSV = EXTERNAL_DIR / "oecd_cpi_yoy.csv"
EXTERNAL_FX_CSV = EXTERNAL_DIR / "oecd_usd_rub_monthly.csv"
REFINANCING_CSV = EXTERNAL_DIR / "cbr_refinancing_rate.csv"
EXTERNAL_RESULTS_CSV = DATA_PROCESSED / "external_exog_comparison.csv"
EXTERNAL_HISTORY_RESULTS_CSV = DATA_PROCESSED / "external_exog_extended_history.csv"
HISTORY_RESULTS_CSV = DATA_PROCESSED / "extended_history_results.csv"
EXTENDED_DATASET_CSV = DATA_PROCESSED / "dataset_extended.csv"
EXTERNAL_HISTORY_START = "2005-01-01"   # начало истории для комбинированной проверки

# Схемы добавления внешних CPI (имена колонок после переименования в cpi_*)
EXTERNAL_SCHEMES = (
    ("base", []),
    ("+usa", ["cpi_usa"]),
    ("+ea20", ["cpi_ea20"]),
    ("+chn", ["cpi_chn"]),
    ("+tur", ["cpi_tur"]),
    ("+bra", ["cpi_bra"]),
    ("+oecd", ["cpi_oecd"]),
    ("+g20", ["cpi_g20"]),
    ("+all4", ["cpi_usa", "cpi_ea20", "cpi_chn", "cpi_tur"]),
)

# Начало истории основного датасета. 2013-09 — минимальная дата исходных
# данных ЦБ; более ранняя дата означает сборку расширенной истории из внешних
# источников (OECD CPI/курс, ставка рефинансирования ЦБ) до этого месяца.
MAIN_HISTORY_START = "2005-01-01"

# Начала истории для сравнения (2013-09 — базовый датасет, остальные — расширенные)
HISTORY_STARTS = ("2013-09-01", "2008-01-01", "2005-01-01", "2000-01-01")

# ---------- ВАЛИДАЦИОННАЯ НАСТРОЙКА ----------
# Период выбора гиперпараметров нейросетей — строго до теста 2015-01…2021-12.
VALID_START = "2013-01-01"
VALID_END = "2014-12-01"
VALID_LOOKBACKS = (6, 12, 24)
# Исходная (до настройки) ёмкость и кандидаты ёмкости (d_model)
VALID_BASE_D_MODEL = {"ITransformer": 32, "Mamba": 32}
VALID_CAPACITIES = {"ITransformer": (16, 32, 64), "Mamba": (16, 32)}
EARLY_STOPPING_VAL_SIZE = 12     # последние 12 origin'ов обучения — внутренняя валидация
EARLY_STOPPING_PATIENCE = 15
VALIDATION_RESULTS_CSV = DATA_PROCESSED / "validation_results.csv"

# Второе валидационное окно для проверки устойчивости выбора ёмкости
VALID_ROBUST_START = "2011-01-01"
VALID_ROBUST_END = "2012-12-01"
VALID_ROBUSTNESS_CAPACITIES = {"ITransformer": (32, 64), "Mamba": (32, 16)}
VALID_ROBUSTNESS_CSV = DATA_PROCESSED / "validation_robustness.csv"

# ---------- ПРОВЕРКИ УСТОЙЧИВОСТИ ----------
# Схемы окна обучения: (название, размер окна; None — расширяющееся).
WINDOW_SCHEMES = (
    ("rolling_12", 12),
    ("rolling_24", 24),
    ("rolling_36", 36),
    ("expanding", None),
)

# Схемы лагов экзогенных: (название, {колонка: лаг}).
# Лаг 6 для Brent — как раз та корреляция, которая растёт на полной выборке;
# проверяем, помогает ли она на до-шоковом тесте.
LAG_SCHEMES = (
    ("all_lag1", {"rate": 1, "brent": 1, "usd_rub": 1}),
    ("brent_lag6", {"rate": 1, "brent": 6, "usd_rub": 1}),
    ("all_lag6", {"rate": 6, "brent": 6, "usd_rub": 6}),
)

# Пост-шоковый период: проверка метрик новым правилом DirAcc.
POSTSHOCK_START = "2022-01-01"
POSTSHOCK_END = "2026-09-01"

# ---------- МОДЕЛИ ----------
SARIMAX_ORDER = (1, 1, 0)
ARIMA_ORDER = (1, 0, 0)
EXOG_COLS = ["rate", "brent", "usd_rub"]
EXOG_LAG = 1           # экзогенные берём с лагом, чтобы не заглядывать в будущее

# ---------- ITransformer ----------
# Переменные-токены (все ряды на входе) и оцениваемая переменная.
NEURAL_VARIABLES = ["inflation", "rate", "brent", "usd_rub"]
NEURAL_TARGET = "inflation"
NEURAL_LOOKBACK = 12        # длина входного окна (месяцев), подтверждена на валидации
NEURAL_D_MODEL = 32         # ёмкость: альтернативы на валидации не дали устойчивого выигрыша
NEURAL_N_HEADS = 4
NEURAL_N_LAYERS = 2
NEURAL_D_FF = 64
NEURAL_DROPOUT = 0.1
NEURAL_LR = 1e-3
NEURAL_WEIGHT_DECAY = 1e-4
NEURAL_EPOCHS = 100
NEURAL_BATCH_SIZE = 16
NEURAL_SEED = 42
NEURAL_EARLY_STOPPING = False

# ---------- Mamba ----------
# Гиперпараметры заданы априорно, в том же масштабе, что у ITransformer.
MAMBA_LOOKBACK = 12
MAMBA_D_MODEL = 32           # ёмкость: альтернативы на валидации не дали устойчивого выигрыша
MAMBA_D_STATE = 16
MAMBA_D_CONV = 4
MAMBA_EXPAND = 2
MAMBA_N_LAYERS = 2
MAMBA_DROPOUT = 0.1
MAMBA_LR = 1e-3
MAMBA_WEIGHT_DECAY = 1e-4
MAMBA_EPOCHS = 100
MAMBA_BATCH_SIZE = 16
MAMBA_SEED = 42
MAMBA_EARLY_STOPPING = False

# ---------- ВИЗУАЛИЗАЦИЯ ----------
STRUCTURAL_BREAKS = ("2014-12-01", "2022-02-01")
TARGET_INFLATION = 4.0

ALL_DIRS = (DATA_RAW, DATA_PROCESSED, ASSETS)


def ensure_dirs() -> None:
    """Создать каталоги вывода, если их нет."""
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)
