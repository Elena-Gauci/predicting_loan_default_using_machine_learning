"""
Shared plotting helpers for the short-term analysis (Parts 4 and 5).

Style follows the dataviz skill's reference palette (references/palette.md):
categorical slots in fixed order, recessive grid/axes, thin marks, text in
ink tokens. Quarters with fewer than MIN_LOANS_PER_QUARTER loans are drawn as
hollow grey markers (same rule as eda/run_eda.py), never dropped.
Issue years 2015-2016 are shaded and labelled as censored vintages
(CONTEXT.md 14.4): by-quarter outcome results there are biased toward early events.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MIN_LOANS_PER_QUARTER = 100          # same value and rule as eda/run_eda.py
CENSORED_YEARS = (2015, 2016)         # vintages labelled as censored

# Palette (light mode), reference instance slots 1..8.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TERM_COLORS = {36: SERIES[0], 60: SERIES[1]}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
HOLLOW = "#898781"


def style_ax(ax):
    """Recessive grid and axes on the chart surface."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)


def quarter_x(quarters):
    """'2015Q1' strings -> quarter-start timestamps for the x axis."""
    return pd.PeriodIndex(quarters, freq="Q").to_timestamp()


def year_axis(ax):
    """Year ticks ('2015') on a time axis, so short (2015-16 only) panels do not crowd."""
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def plain_log_axis(ax):
    """Log y axis with plain comma-separated tick labels in muted ink (no 4x10^4 notation)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="both", colors=MUTED, labelsize=8)


def shade_censored(ax, label=True):
    """Grey band over the censored issue years, with a label. Also sets year ticks
    (every time axis in Parts 4/5 is shaded, so this is the one place to do it)."""
    year_axis(ax)
    lo = pd.Timestamp(f"{CENSORED_YEARS[0]}-01-01")
    hi = pd.Timestamp(f"{CENSORED_YEARS[1]}-12-31")
    ax.axvspan(lo, hi, color=GRID, alpha=0.45, linewidth=0, zorder=0)
    if label:
        ax.text(lo, 1.0, " 2015-16: censored vintages", transform=ax.get_xaxis_transform(),
                fontsize=7, color=INK2, va="top")


def quarter_line(ax, quarters, y, n, color, label, band=None):
    """Line over quarters; quarters with n < MIN_LOANS_PER_QUARTER as hollow grey markers.

    band: optional (low, high) Series drawn as a light band (e.g. IQR).
    """
    x = quarter_x(quarters)
    y = pd.Series(list(y), index=x)
    n = pd.Series(list(n), index=x)
    ok = n >= MIN_LOANS_PER_QUARTER
    if band is not None:
        ax.fill_between(x, list(band[0]), list(band[1]), color=color, alpha=0.15, linewidth=0)
    ax.plot(x, y.where(ok), color=color, linewidth=2, label=label)
    ax.scatter(x[ok], y[ok], color=color, s=10, zorder=3)
    if (~ok).any():
        ax.scatter(x[~ok], y[~ok], facecolors="none", edgecolors=HOLLOW, s=18, zorder=3)


def footnote(fig, text):
    """Small secondary-ink note under the figure."""
    fig.text(0.01, -0.01, text, fontsize=7, color=INK2, va="top", wrap=True)


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
