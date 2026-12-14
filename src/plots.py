"""Визуализация: динамика рядов и корреляционная структура."""

import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from . import config
from .dataset import load_dataset

warnings.filterwarnings("ignore")


def plot_timeseries(df: pd.DataFrame, save: bool = True):
    """4 панели: инфляция и ставка, Brent, USD/RUB, инфляция и цель ЦБ."""
    config.ensure_dirs()

    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)

    ax1 = axes[0]
    ax1.plot(df["date"], df["inflation"], color="crimson", label="Инфляция, % г/г")
    ax1.plot(df["date"], df["rate"], color="steelblue", label="Ключевая ставка, %")
    ax1.set_ylabel("%")
    ax1.legend(loc="upper left")
    ax1.set_title(f"Инфляция и ключевая ставка "
                  f"({df['date'].min():%m.%Y}–{df['date'].max():%m.%Y})")
    ax1.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.plot(df["date"], df["brent"], color="darkgreen", label="Brent, $/барр.")
    ax2.set_ylabel("$/барр.")
    ax2.legend(loc="upper left")
    ax2.set_title("Нефть Brent (среднемесячная)")
    ax2.grid(alpha=0.3)

    ax3 = axes[2]
    ax3.plot(df["date"], df["usd_rub"], color="darkorange", label="USD/RUB")
    ax3.set_ylabel("руб. за $")
    ax3.legend(loc="upper left")
    ax3.set_title("Курс доллара США к рублю (среднемесячный)")
    ax3.grid(alpha=0.3)

    ax4 = axes[3]
    ax4.plot(df["date"], df["inflation"], color="crimson", label="Инфляция")
    ax4.axhline(config.TARGET_INFLATION, color="black", linestyle="--", linewidth=1,
                label=f"Цель {config.TARGET_INFLATION:.0f}%")
    ax4.set_ylabel("%")
    ax4.legend(loc="upper left")
    ax4.set_title("Инфляция и цель Банка России")
    ax4.grid(alpha=0.3)

    # Вертикальные линии структурных сдвигов
    for ax in axes:
        for brk in config.STRUCTURAL_BREAKS:
            ax.axvline(pd.Timestamp(brk), color="gray", linestyle=":", alpha=0.7)

    axes[-1].xaxis.set_major_locator(mdates.YearLocator(1))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()
    if save:
        plt.savefig(config.TIMESERIES_FIG, dpi=150)
        print(f"Сохранено в {config.TIMESERIES_FIG.relative_to(config.ROOT)}")
    return fig


def plot_correlation(df: pd.DataFrame, save: bool = True):
    """Корреляционная матрица уровней + корреляции с инфляцией по лагам."""
    config.ensure_dirs()

    corr_cols = ["inflation", "rate", "brent", "usd_rub"]
    corr = df[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_cols)))
    ax.set_yticks(range(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=45)
    ax.set_yticklabels(corr_cols)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
    plt.colorbar(im, ax=ax, label="Корреляция Пирсона")
    ax.set_title("Корреляционная матрица (уровни)")
    plt.tight_layout()
    if save:
        plt.savefig(config.CORR_FIG, dpi=150)
        print(f"Сохранено в {config.CORR_FIG.relative_to(config.ROOT)}")

    # Эффект переноса курса и нефти в инфляцию может проявляться с лагом
    print("\nКорреляция с инфляцией по лагам (лаг 0 = текущий месяц):")
    for col in ["rate", "brent", "usd_rub"]:
        row = [f"lag{lag}={df['inflation'].corr(df[col].shift(lag)):+.2f}"
               for lag in range(0, 7)]
        print(f"  {col:8s}: " + "  ".join(row))
    return fig


def make_plots(save: bool = True):
    """Построить оба графика по собранному ряду."""
    df = load_dataset()
    figs = [plot_timeseries(df, save=save), plot_correlation(df, save=save)]
    plt.close("all")
    return figs
