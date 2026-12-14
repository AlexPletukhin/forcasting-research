"""Загрузка сырых источников и сборка единого месячного ряда."""

import warnings

import numpy as np
import pandas as pd

from . import config

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

INFLATION_COLUMNS = {
    "Дата": "date_raw",
    "Ключевая ставка, % годовых": "rate",
    "Инфляция, % г/г": "inflation",
    "Цель по инфляции": "target",
}


def _month_start(date_raw: pd.Series) -> pd.Series:
    """Разобрать даты вида float 9.2026 (месяц.год) в первое число месяца."""
    month = date_raw.apply(lambda x: int(round(x)))
    year = date_raw.apply(lambda x: int(round((x - int(x)) * 10000)))
    return pd.to_datetime(dict(year=year, month=month, day=1))


def load_inflation() -> pd.DataFrame:
    """Месячный ряд ЦБ: инфляция % г/г, ключевая ставка, цель."""
    infl = pd.read_excel(config.INFLATION_FILE, sheet_name=0).rename(columns=INFLATION_COLUMNS)
    infl["date"] = _month_start(infl["date_raw"])
    infl = infl[["date", "inflation", "rate", "target"]]
    infl = infl.sort_values("date").reset_index(drop=True)
    print("Инфляция: период", infl["date"].min().date(), "—", infl["date"].max().date(),
          "| месяцев:", len(infl))
    return infl


def load_brent() -> pd.DataFrame:
    """Среднемесячная нефть Brent из дневной серии."""
    brent = pd.read_excel(config.BRENT_FILE, sheet_name="Daily")
    brent = brent.rename(columns={"observation_date": "date", "DCOILBRENTEU": "brent"})
    brent["date"] = pd.to_datetime(brent["date"])
    brent = brent.dropna(subset=["brent"])
    brent_m = (brent.set_index("date")["brent"]
               .resample("MS").mean()
               .rename("brent")
               .reset_index())
    print("Brent: период", brent["date"].min().date(), "—", brent["date"].max().date())
    return brent_m


def load_usd_rub() -> pd.DataFrame:
    """Среднемесячный курс USD/RUB из дневной серии ЦБ."""
    usd = pd.read_excel(config.USD_FILE, sheet_name="RC")
    usd = usd.rename(columns={"data": "date", "curs": "usd_rub"})
    usd["date"] = pd.to_datetime(usd["date"])
    usd = usd.dropna(subset=["usd_rub"])
    usd_m = (usd.set_index("date")["usd_rub"]
             .resample("MS").mean()
             .rename("usd_rub")
             .reset_index())
    print("Курс: период", usd["date"].min().date(), "—", usd["date"].max().date())
    return usd_m


def load_external_cpi() -> pd.DataFrame:
    """Внешние CPI y/y по странам: date + cpi_<страна>."""
    df = pd.read_csv(config.EXTERNAL_CPI_CSV)
    df["date"] = pd.to_datetime(df["month"].astype(str) + "-01")
    value_cols = [c for c in df.columns if c not in ("month", "date")]
    df = df.rename(columns={c: f"cpi_{c}" for c in value_cols})
    return df[["date"] + [f"cpi_{c}" for c in value_cols]].sort_values("date").reset_index(drop=True)


def _refinancing_monthly(end: str = "2013-08-01") -> pd.Series:
    """Ставка рефинансирования ЦБ на конец месяца (до перехода на ключевую ставку)."""
    ref = pd.read_csv(config.REFINANCING_CSV, parse_dates=["start", "end"])
    ref = ref.dropna(subset=["rate"]).sort_values("start").reset_index(drop=True)

    months = pd.period_range("1992-01", end, freq="M")
    vals = []
    for p in months:
        eom = pd.Timestamp(p.end_time).normalize()
        active = ref[ref["start"] <= eom]
        if active.empty:
            vals.append(np.nan)
            continue
        row = active.iloc[-1]
        if pd.notna(row["end"]) and row["end"] < eom:
            vals.append(np.nan)
        else:
            vals.append(row["rate"])
    return pd.Series(vals, index=months.to_timestamp(how="start"), name="rate_refin")


def build_base_dataset(save: bool = False) -> pd.DataFrame:
    """Собрать базовый датасет (только исходные данные ЦБ и Brent, с 2013-09)."""
    config.ensure_dirs()

    infl = load_inflation()
    brent_m = load_brent()
    usd_m = load_usd_rub()

    df = infl.merge(brent_m, on="date", how="left").merge(usd_m, on="date", how="left")
    print("\nБазовый ряд:", df["date"].min().date(), "—", df["date"].max().date(),
          "| месяцев:", len(df))

    if save:
        df.to_csv(config.DATASET_CSV, index=False)
    return df


def build_extended_dataset(start: str = "2005-01-01") -> pd.DataFrame:
    """Собрать датасет с историей с ``start`` до конца базового ряда.

    Для месяцев до 2013-09 берутся: инфляция — OECD CPI y/y Россия, курс —
    среднемесячный OECD (национальная валюта за USD), ставка — ставка
    рефинансирования ЦБ на конец месяца. Brent — дневной ряд с 1987 года.
    С сентября 2013 используются значения базового датасета (ЦБ РФ).
    """
    base = build_base_dataset().set_index("date").sort_index()
    dates = pd.date_range(start, base.index.max(), freq="MS")
    idx = pd.DatetimeIndex(dates)

    ext_cpi = load_external_cpi().set_index("date")
    brent = load_brent().set_index("date")["brent"]
    fx = pd.read_csv(config.EXTERNAL_FX_CSV)
    fx["date"] = pd.to_datetime(fx["month"].astype(str) + "-01")
    fx = fx.set_index("date")["usd_rub_oecd"]
    refin = _refinancing_monthly()

    inflation = base["inflation"].reindex(idx).fillna(ext_cpi["cpi_rus"].reindex(idx))
    rate = base["rate"].reindex(idx).fillna(refin.reindex(idx))
    usd_rub = base["usd_rub"].reindex(idx).fillna(fx.reindex(idx))
    out = pd.DataFrame({
        "date": idx,
        "inflation": inflation.to_numpy(),
        "rate": rate.to_numpy(),
        "target": base["target"].reindex(idx).to_numpy(),
        "brent": brent.reindex(idx).to_numpy(),
        "usd_rub": usd_rub.to_numpy(),
    })
    return out


def build_dataset(save: bool = True) -> pd.DataFrame:
    """Собрать основной датасет и (опционально) сохранить результат.

    Начало истории — ``config.MAIN_HISTORY_START``. Если оно раньше сентября
    2013, недостающие месяцы добираются из внешних источников.
    """
    config.ensure_dirs()
    base = build_base_dataset()
    if pd.Timestamp(config.MAIN_HISTORY_START) < base["date"].min():
        df = build_extended_dataset(config.MAIN_HISTORY_START)
        print(f"Расширенная история: с {config.MAIN_HISTORY_START} "
              f"(до 2013-09 — OECD CPI/курс и ставка рефинансирования ЦБ)")
    else:
        df = base

    print("\nОсновной ряд:", df["date"].min().date(), "—", df["date"].max().date())
    print("Число месяцев:", len(df))
    print("\nПропуски:\n", df.isna().sum())

    if save:
        df.to_csv(config.DATASET_CSV, index=False)
        print(f"\nСохранено в {config.DATASET_CSV.relative_to(config.ROOT)}")
    return df


def load_dataset() -> pd.DataFrame:
    """Прочитать уже собранный ряд."""
    return (pd.read_csv(config.DATASET_CSV, parse_dates=["date"])
            .sort_values("date")
            .reset_index(drop=True))
