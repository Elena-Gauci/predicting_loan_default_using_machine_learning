"""
plot_state_mev_spread.py

Purpose
-------
Thesis-ready version of the Part 2f spread figure (run_eda.py writes a quick
diagnostic version, state_mev_spread.png). For each of the five state MEVs it
draws the median area and the 10th-90th percentile band across the 51 areas
(50 states + DC) per issue month, June 2007 - December 2016, with the period of
the dynamic windows (2015-2016) shaded.

Input (read only):
  dissertation/data/state_mev/derived/state_mev_by_issue_month.csv
  (loaded through experiments/common/state_mev.py, same as run_eda.py Part 2f)
Output:
  results/eda/02_mev_series/state/state_mev_spread_thesis.png

Usage (repo root):  python eda/plot_state_mev_spread.py
Then copy to the thesis with: python export_results_to_thesis.py --only eda
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # no display needed
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from experiments.common import state_mev as SM   # shared loader, publication-timed table

OUT = REPO_ROOT / "results" / "eda" / "02_mev_series" / "state" / "state_mev_spread_thesis.png"

# feature -> (panel title, y-axis unit, multiplier to display units)
# Fractions are shown as %; unemployment is already in percentage points;
# policy uncertainty is a log difference (no unit).
PANELS = {
    "ur_diff":        ("(a) Unemployment rate, monthly change", "pp", 1),
    "sthpi_yoy":      ("(b) House prices, year-on-year change", "%", 100),
    "phci_pct":       ("(c) Coincident activity index, monthly change", "%", 100),
    "epu_s_dlog":     ("(d) Policy uncertainty, change in log(1 + EPU)", "log points", 1),
    "cpi_region_yoy": ("(e) Regional CPI, year-on-year change", "%", 100),
}
DYNAMIC_PERIOD = (pd.Timestamp("2015-01-01"), pd.Timestamp("2016-12-31"))


def main():
    t = SM.load_state_mev_table().reset_index()
    t["issue_month"] = t["issue_month"].astype(str)
    # Same panel as run_eda.py Part 2f: the issue months the loans use
    panel = t[(t["issue_month"] >= "2007-06") & (t["issue_month"] <= "2016-12")]

    fig, axes = plt.subplots(len(PANELS), 1, figsize=(6.3, 8.8), sharex=True)
    for ax, (f, (title, unit, mult)) in zip(axes, PANELS.items()):
        # 10th, 50th and 90th percentile across the 51 areas, per issue month
        q = panel.groupby("issue_month")[f].quantile([0.1, 0.5, 0.9]).unstack() * mult
        x = pd.PeriodIndex(q.index, freq="M").to_timestamp()
        ax.axvspan(*DYNAMIC_PERIOD, color="0.88", zorder=0, lw=0)          # dynamic windows
        ax.fill_between(x, q[0.1], q[0.9], color="#4C72B0", alpha=0.30, lw=0, zorder=1)
        ax.plot(x, q[0.5], color="#1F3F73", lw=1.1, zorder=2)
        ax.axhline(0, color="0.4", lw=0.5, ls=":", zorder=1)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set_ylabel(unit, fontsize=8)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    # Legend once, from proxy artists
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="#1F3F73", lw=1.1, label="Median area"),
               Patch(color="#4C72B0", alpha=0.30, label="10th–90th percentile across the 51 areas"),
               Patch(color="0.88", label="Dynamic windows (2015–2016)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 1.0))

    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Issue month", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
