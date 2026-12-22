"""
plot_window_construction.py

Purpose
-------
Schematic of how the dynamic windows are built, adapted from Mizzi (2022),
Figure 3.11: loans sorted by issue date; for test window k (5,000 loans), the
validation window is the 5,000 loans immediately before it (= test window k-1)
and the training window is the 20,240 loans immediately before the validation
window. LR and RF, which need no validation set, train on the 20,240 loans
immediately before the test window (Mizzi, Figure 3.12). The last test window
has 3,500 loans (173,500 = 34 x 5,000 + 3,500).

Drawn to scale on the loan index (thousands of loans from the start of the
sorted data); the 70:30 boundary is at loan 404,831.

Output: results/eda/01_dataset/drift/window_construction.png
Usage (repo root): python eda/plot_window_construction.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "results" / "eda" / "01_dataset" / "drift" / "window_construction.png"

N_TRAIN_PARTITION = 404_831   # loans before the 70:30 boundary
TEST, VAL, TRAIN = 5_000, 5_000, 20_240
LAST_TEST = 3_500
COLOURS = {"train": "#4C72B0", "val": "#DD8452", "test": "#55A868"}


def window(k):
    """(train_start, val_start, test_start, test_end) in loans, for test window k (0-based)."""
    test_start = N_TRAIN_PARTITION + k * TEST
    test_end = test_start + (LAST_TEST if k == 34 else TEST)
    val_start = test_start - VAL
    return val_start - TRAIN, val_start, test_start, test_end


def main():
    shown = [0, 1, 2, None, 34]                 # None = gap row ("...")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    y = len(shown)
    yticks, ylabels = [], []
    for k in shown:
        y -= 1
        if k is None:
            ax.text(0.5, y + 0.4, "⋮", transform=ax.get_yaxis_transform(), ha="center",
                    va="center", fontsize=16)
            continue
        tr, va, te, end = (v / 1000 for v in window(k))
        ax.barh(y, va - tr, left=tr, color=COLOURS["train"], edgecolor="white", height=0.6)
        ax.barh(y, te - va, left=va, color=COLOURS["val"], edgecolor="white", height=0.6)
        ax.barh(y, end - te, left=te, color=COLOURS["test"], edgecolor="white", height=0.6)
        yticks.append(y)
        ylabels.append(f"Window {k}")
    # x-range: first training window start to the end of the data
    x0 = window(0)[0] / 1000 - 5
    x1 = window(34)[3] / 1000 + 5
    ax.axvline(N_TRAIN_PARTITION / 1000, color="grey", ls="--", lw=1)
    ax.text(N_TRAIN_PARTITION / 1000, len(shown) - 0.35, "70:30 boundary", ha="center",
            va="bottom", fontsize=8, color="grey")
    ax.set_xlim(x0, x1)
    ax.set_ylim(-0.6, len(shown) - 0.1)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_xlabel("Loan position in the data sorted by issue date (thousands)")
    ax.legend(handles=[Patch(color=COLOURS["train"], label="Training (20,240)"),
                       Patch(color=COLOURS["val"], label="Validation (5,000, = test window k−1)"),
                       Patch(color=COLOURS["test"], label="Test (5,000; 3,500 in window 34)")],
              loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=8, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
