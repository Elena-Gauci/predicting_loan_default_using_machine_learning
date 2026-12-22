"""
Redraws the RQ4 figures used in the thesis from the saved tables of a finished run (no model, no predictions).

Why: evaluate.py draws one column per arm, which is unreadable at page width with five arms, and its footnote
still says "lag 1" for the national MEVs, although runs prepared since 2026-12-08 use publication timing.

Reads   <run>/rq4/per_month.csv and <run>/rq4/reliability_bins.csv
Writes  <run>/thesis_figures/ with the file names the chapters use (export_results_to_thesis.py copies this
        folder after <run>/rq4, so these versions are the ones in the thesis).

Run from the repo root:
    python experiments/resolved_holdout/replot_thesis_figures.py --run 20261209T094002Z_5b50f98
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "Short term analysis"))
import st_plot as sp  # noqa: E402  (project plot style)

ARMS = ["A", "B", "C", "D", "D_placebo"]
LABEL = {"A": "A: borrower features", "B": "B: A + issue-month counter", "C": "C: A + national MEVs",
         "D": "D: A + state MEVs", "D_placebo": "D placebo"}
COLOR = dict(zip(ARMS, sp.SERIES))                      # same colour per arm as evaluate.py
MODELS = ["LR", "RF", "XGBoost", "LightGBM", "MLP"]


def plot_per_month(d, path):
    """AUROC (top) and calibration-in-the-large (bottom) per test issue month, one line per arm."""
    fig, axes = plt.subplots(2, 1, figsize=(7, 6.2), sharex=True)
    for ax, col, lab in zip(axes, ("auroc", "citl"), ("AUROC", "CITL (mean PD - observed rate)")):
        sp.style_ax(ax)
        for a in ARMS:
            g = d[d["arm"] == a].sort_values("issue_month")
            ax.plot(pd.PeriodIndex(g["issue_month"], freq="M").to_timestamp(), g[col], color=COLOR[a],
                    linewidth=1.6, marker="o", markersize=3.5, label=LABEL[a])
        ax.set_ylabel(lab, fontsize=9)
        ax.tick_params(labelsize=8)
    axes[1].axhline(0, color=sp.AXIS, linewidth=1)
    axes[1].tick_params(axis="x", labelrotation=45)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
    sp.save(fig, path)


def plot_reliability(d, path):
    """Reliability diagram: one panel per arm and one with all arms, in two rows of three."""
    hi = max(d["mean_pred"].max(), d["obs_ci_high"].max()) * 1.05      # same axes in every panel
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.9), sharex=True, sharey=True)
    for k, ax in enumerate(axes.flat):
        sp.style_ax(ax)
        ax.plot([0, hi], [0, hi], ls="--", color=sp.AXIS, linewidth=1)  # perfect calibration
        for a in (ARMS if k == 5 else [ARMS[k]]):
            g = d[d["arm"] == a].sort_values("bin")
            if k < 5:
                ax.errorbar(g["mean_pred"], g["obs_rate"],
                            yerr=[g["obs_rate"] - g["obs_ci_low"], g["obs_ci_high"] - g["obs_rate"]],
                            fmt="none", ecolor=COLOR[a], elinewidth=0.9, alpha=0.6)
            ax.plot(g["mean_pred"], g["obs_rate"], color=COLOR[a], marker="o", markersize=3.2, linewidth=1.3)
        ax.set_title("All arms" if k == 5 else LABEL[ARMS[k]], fontsize=9, loc="left")
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.tick_params(labelsize=8)
        if k >= 3:
            ax.set_xlabel("Mean predicted PD (bin)", fontsize=8)
        if k % 3 == 0:
            ax.set_ylabel("Observed default rate (bin)", fontsize=8)
    fig.tight_layout()
    sp.save(fig, path)


def main():
    ap = argparse.ArgumentParser(description="Redraw the RQ4 thesis figures of a finished run.")
    ap.add_argument("--run", default="20261209T094002Z_5b50f98")
    run = REPO / "results" / "experiments" / "resolved_holdout" / ap.parse_args().run
    out = run / "thesis_figures"
    out.mkdir(exist_ok=True)
    pm, rel = pd.read_csv(run / "rq4" / "per_month.csv"), pd.read_csv(run / "rq4" / "reliability_bins.csv")
    for m in MODELS:
        a = pm[(pm["model"] == m) & (pm["sampler"] == "none")]
        b = rel[(rel["model"] == m) & (rel["sampler"] == "none")]
        plot_per_month(a, out / f"per_month_auroc_citl__{m}_none.png")
        plot_reliability(b, out / f"reliability_by_arm__{m}_none.png")
        if m == "LR":                                  # the chapters use the unsuffixed names for LR
            plot_per_month(a, out / "per_month_auroc_citl.png")
            plot_reliability(b, out / "reliability_by_arm.png")
    print(f"{len(list(out.glob('*.png')))} figures written to {out}")


if __name__ == "__main__":
    main()
