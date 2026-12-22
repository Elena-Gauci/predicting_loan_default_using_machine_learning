"""
plot_feature_drift.py

Purpose
-------
Draw, as one PNG for the thesis, the three per-window drift charts that
previously existed only as Excel charts in
results/eda/01_dataset/drift/feature_drift_plots.xlsx:

  (a) mean interest rate of each dynamic training window,
  (b) mean loan amount of each dynamic training window,
  (c) grade mix (share of grades A-G) of each dynamic training window.

Input (read only, written by eda/run_eda.py Part 1b):
  results/eda/01_dataset/drift/feature_drift.csv
  results/eda/01_dataset/drift/window_summary.csv   (test-window issue months, top axis)
Output:
  results/eda/01_dataset/drift/feature_drift_by_window.png

Usage (repo root):  python eda/plot_feature_drift.py
Then copy to the thesis with: python export_results_to_thesis.py --only eda
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DRIFT = REPO_ROOT / "results" / "eda" / "01_dataset" / "drift"
GRADES = list("ABCDEFG")


def add_issue_d_top_axis(ax, window_summary, fontsize=7):
    """Top axis labelled with each TEST window's issue-month range, only where the
    label changes (same rule as _add_issue_d_top_axis in eda/run_eda.py, copied here
    so this script does not import the full EDA module)."""
    def label(row):
        first = pd.Period(row["first_issue_d_test"], freq="M").strftime("%b-%y")
        last = pd.Period(row["last_issue_d_test"], freq="M").strftime("%b-%y")
        return first if first == last else f"{first}–{last}"
    full = window_summary.apply(label, axis=1).tolist()
    shown = [full[0]] + [lab if lab != full[i - 1] else "" for i, lab in enumerate(full[1:], start=1)]
    top = ax.secondary_xaxis("top")
    top.set_xticks(window_summary["window_id"])
    top.set_xticklabels(shown, rotation=45, ha="left", fontsize=fontsize)


def main():
    drift = pd.read_csv(DRIFT / "feature_drift.csv")
    ws = pd.read_csv(DRIFT / "window_summary.csv")
    x = drift["window_id"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1.4]})
    # (a) mean interest rate
    axes[0].plot(x, drift["mean_int_rate"], marker="o", ms=3)
    axes[0].set_ylabel("Mean interest rate (%)")
    axes[0].set_title("(a) Mean interest rate", loc="left", fontsize=10)
    add_issue_d_top_axis(axes[0], ws)
    # (b) mean loan amount
    axes[1].plot(x, drift["mean_loan_amnt"], marker="o", ms=3, color="tab:orange")
    axes[1].set_ylabel("Mean loan amount ($)")
    axes[1].set_title("(b) Mean loan amount", loc="left", fontsize=10)
    # (c) grade mix, stacked (A at the bottom)
    shares = [drift[f"grade_{g}_pct"].fillna(0) for g in GRADES]
    axes[2].stackplot(x, shares, labels=GRADES, alpha=0.9)
    axes[2].set_ylim(0, 100)
    axes[2].set_ylabel("Share of loans (%)")
    axes[2].set_title("(c) Grade mix", loc="left", fontsize=10)
    axes[2].legend(title="Grade", ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
    axes[2].set_xlabel("Window index")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.set_xlim(x.min() - 0.5, x.max() + 0.5)
    fig.tight_layout()
    out = DRIFT / "feature_drift_by_window.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
