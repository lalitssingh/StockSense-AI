"""
Shared visual style for every static chart in the project.

All charts use one dark "financial terminal" theme, one colour palette and the
same title / footer layout, so the figures look like they belong to one product.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import Formatter, FuncFormatter

# Matplotlib prints noisy warnings when a preferred font is missing; silence them.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# ------------------------------------------------------------------ palette
BG = "#0B0F17"        # page background
PANEL = "#0F1623"     # chart background
GRID = "#1E2A3B"      # grid lines and borders
TEXT = "#E6EDF3"      # main text
MUTED = "#8B98A9"     # secondary text
CYAN = "#22D3EE"
GREEN = "#22C55E"
RED = "#EF4444"
AMBER = "#F59E0B"
VIOLET = "#A78BFA"
BLUE = "#3B82F6"
PINK = "#F472B6"

TICKER_COLORS = [CYAN, AMBER, VIOLET, GREEN, PINK, BLUE]

MODEL_COLORS = {
    "Naive Baseline": "#94A3B8",
    "Linear Regression": BLUE,
    "Random Forest": GREEN,
    "Gradient Boosting": AMBER,
    "XGBoost": VIOLET,
}

SOURCE_NOTE = "Source: Yahoo Finance (yfinance)  ·  StockSense AI  ·  Educational use only"


def ticker_color(index: int) -> str:
    """Colour for the n-th ticker in a comparison chart."""
    return TICKER_COLORS[index % len(TICKER_COLORS)]


def model_color(name: str) -> str:
    return MODEL_COLORS.get(name, PINK)


def apply_theme() -> None:
    """Apply the StockSense dark theme to all Matplotlib figures."""
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "savefig.facecolor": BG,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": TEXT,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "legend.facecolor": PANEL,
        "legend.edgecolor": GRID,
        "legend.labelcolor": TEXT,
        "legend.fontsize": 9,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "lines.linewidth": 1.4,
        "figure.dpi": 110,
    })


def new_figure(nrows: int = 1, ncols: int = 1, figsize=(12, 6), **kwargs):
    """Create a themed figure and axes."""
    apply_theme()
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    return fig, axes


def add_header(fig: Figure, title: str, subtitle: str | None = None) -> None:
    """Large left-aligned title plus a muted subtitle, dashboard style."""
    fig.text(0.012, 0.975, title, fontsize=16, fontweight="bold", color=TEXT,
             ha="left", va="top")
    if subtitle:
        fig.text(0.012, 0.928, subtitle, fontsize=10, color=MUTED, ha="left", va="top")
    fig.text(0.012, 0.012, SOURCE_NOTE, fontsize=8, color=MUTED, ha="left", va="bottom")


def finish_layout(fig: Figure, has_subtitle: bool = True) -> None:
    """Leave room for the header and footer."""
    top = 0.88 if has_subtitle else 0.91
    fig.tight_layout(rect=(0, 0.035, 1, top))


def format_date_axis(ax) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=9)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


class AdaptiveFormatter(Formatter):
    """
    Tick labels that use just enough decimals to be exact and distinct
    (so a $0.25 step shows "$1.25", while a $50 step shows "$150").
    """

    def __init__(self, prefix: str = "", suffix: str = "", scale: float = 1.0,
                 min_decimals: int = 0, signed: bool = False):
        self.prefix, self.suffix, self.scale = prefix, suffix, scale
        self.min_decimals, self.signed = min_decimals, signed
        self.decimals = min_decimals

    def set_locs(self, locs):
        super().set_locs(locs)
        values = [v * self.scale for v in locs]
        for d in range(self.min_decimals, 5):
            if all(abs(round(v, d) - v) < 1e-9 * max(1, abs(v)) for v in values):
                self.decimals = d
                break
        else:
            self.decimals = 4

    def __call__(self, value, pos=None):
        v = value * self.scale
        if abs(v) < 0.5 * 10 ** -self.decimals:
            v = 0.0
        sign = "+" if self.signed and v > 0 else ("-" if v < 0 else "")
        return f"{sign}{self.prefix}{abs(v):,.{self.decimals}f}{self.suffix}"


def currency_axis(ax, axis: str = "y") -> None:
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(AdaptiveFormatter(prefix="$"))


def percent_axis(ax, axis: str = "y", decimals: int = 0, signed: bool = False) -> None:
    fmt = AdaptiveFormatter(suffix="%", scale=100, min_decimals=decimals, signed=signed)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def points_percent_axis(ax, axis: str = "y", signed: bool = True) -> None:
    """For values that are ALREADY in percent units (e.g. 1.5 means 1.5%)."""
    fmt = AdaptiveFormatter(suffix="%", signed=signed)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def money(value: float) -> str:
    """'$1,234.56' safe for Matplotlib text (a bare '$' pair would start maths mode)."""
    sign = "-" if value < 0 else ""
    return f"{sign}\\${abs(value):,.2f}"


def volume_axis(ax) -> None:
    def _fmt(v, _):
        if abs(v) >= 1e9:
            return f"{v / 1e9:.1f}B"
        if abs(v) >= 1e6:
            return f"{v / 1e6:.0f}M"
        return f"{v:,.0f}"
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt))


def save_figure(fig: Figure, path: Path, dpi: int = 150) -> Path:
    """Save a figure as PNG and close it to free memory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path
