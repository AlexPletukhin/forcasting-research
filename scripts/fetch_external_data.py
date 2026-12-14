"""Загрузка внешних данных для экспериментов.

Источники:
- OECD Key Short-Term Economic Indicators (KEI) через DBnomics API:
  CPI y/y (CPALTT01.<LOCATION>.GY.M) и среднемесячный курс USD/RUB
  (CCUSMA02.RUS.ST.M).
- Банк России: история ставки рефинансирования (до 2016 года; далее она
  равна ключевой ставке, которая берётся из исходного файла ЦБ РФ).

Запуск из корня проекта:
    python scripts/fetch_external_data.py

Результаты попадают в data/raw/external/.
"""

import io
import re
import time
from pathlib import Path

import pandas as pd
import requests
from lxml import html as lh

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "external"
OUT.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0"})
SESSION.verify = False

DB_NOMICS = "https://api.db.nomics.world/v22/series/OECD/KEI/"
CPI_CODES = {
    "rus": "CPALTT01.RUS.GY.M",
    "usa": "CPALTT01.USA.GY.M",
    "ea20": "CPALTT01.EA20.GY.M",
    "chn": "CPALTT01.CHN.GY.M",
    "tur": "CPALTT01.TUR.GY.M",
    "oecd": "CPALTT01.OECD.GY.M",
    "g20": "CPALTT01.G-20.GY.M",
    "deu": "CPALTT01.DEU.GY.M",
    "ind": "CPALTT01.IND.GY.M",
    "bra": "CPALTT01.BRA.GY.M",
    "jpn": "CPALTT01.JPN.GY.M",
}
FX_CODE = "CCUSMA02.RUS.ST.M"
REFINANCING_URL = "https://www.cbr.ru/statistics/idkp_br/refinancing_rates1/"


def _get(url: str, timeout: int = 45):
    for attempt in range(1, 4):
        try:
            r = SESSION.get(url, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as e:
            print(f"  attempt {attempt} failed: {type(e).__name__} {str(e)[:80]}", flush=True)
            time.sleep(2)
    raise RuntimeError(f"не удалось загрузить {url}")


def fetch_cpi() -> None:
    print("CPI y/y (OECD KEI via DBnomics)...")
    series = {}
    for name, code in CPI_CODES.items():
        text = _get(f"{DB_NOMICS}{code}?observations=1&format=csv").text
        df = pd.read_csv(io.StringIO(text))
        s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values,
                      index=pd.PeriodIndex(df.iloc[:, 0].astype(str), freq="M"),
                      dtype="float64").sort_index()
        series[name] = s
        print(f"  {name:5s} n={len(s):4d} {s.first_valid_index()}..{s.last_valid_index()}")
    out = pd.DataFrame(series)
    out.index.name = "month"
    out.to_csv(OUT / "oecd_cpi_yoy.csv")
    print("  ->", OUT / "oecd_cpi_yoy.csv")


def fetch_fx() -> None:
    print("USD/RUB monthly (OECD KEI via DBnomics)...")
    text = _get(f"{DB_NOMICS}{FX_CODE}?observations=1&format=csv").text
    df = pd.read_csv(io.StringIO(text))
    out = pd.DataFrame({
        "month": df.iloc[:, 0].astype(str),
        "usd_rub_oecd": pd.to_numeric(df.iloc[:, 1], errors="coerce"),
    })
    out.to_csv(OUT / "oecd_usd_rub_monthly.csv", index=False)
    print(f"  n={len(out)} {out.month.iloc[0]}..{out.month.iloc[-1]}")
    print("  ->", OUT / "oecd_usd_rub_monthly.csv")


MONTHS = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6,
    "июля": 7, "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}
DATE_PAT = re.compile(r"(\d{1,2})\s+([а-яё]+)\s+(\d{4})", re.I)


def _parse_dates(text: str) -> list[pd.Timestamp]:
    out = []
    for day, month, year in DATE_PAT.findall(text):
        m = MONTHS.get(month.lower())
        if m:
            out.append(pd.Timestamp(year=int(year), month=m, day=int(day)))
    return out


def fetch_refinancing() -> None:
    print("CBR refinancing rate...")
    page = _get(REFINANCING_URL, timeout=30).text
    doc = lh.fromstring(page)
    rows = []
    for tr in doc.xpath("//table//tr"):
        cells = [re.sub(r"\s+", " ", td.text_content()).strip()
                 for td in tr.xpath("./td|./th")]
        if len(cells) < 2:
            continue
        dates = _parse_dates(cells[0])
        if not dates:
            continue
        rate_text = cells[1].replace("\xa0", "").replace(" ", "").replace(",", ".")
        try:
            rate = float(rate_text)
        except ValueError:
            rate = None
        rows.append({
            "start": dates[0],
            "end": dates[1] if len(dates) > 1 else None,
            "rate": rate,
            "period_text": cells[0],
        })
    out = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
    out.to_csv(OUT / "cbr_refinancing_rate.csv", index=False)
    print(f"  n={len(out)} {out.start.min().date()}..{out.start.max().date()}")
    print("  ->", OUT / "cbr_refinancing_rate.csv")


if __name__ == "__main__":
    fetch_cpi()
    fetch_fx()
    fetch_refinancing()
    print("Готово.")
