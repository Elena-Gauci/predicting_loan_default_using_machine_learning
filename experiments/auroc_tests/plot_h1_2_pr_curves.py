"""Precision-recall curves for H1.2 (H1.5 before 2026-12-18): MLP Step 1 with each class-imbalance method.

Pools the predictions of the 35 test windows of the run behind the H1.2 tests (mlp_experiments_gpu2026) and
writes, to results/experiments/auroc_tests/:
  pr_curves_h1_2.png       the figure (copy it to <thesis>/figures/mlp/)
  h1_2_equal_flags.csv     each method at the 0.5 threshold against the run without resampling when that run
                           flags the same NUMBER of loans (its threshold is lowered). Descriptive, not tested.

  python experiments/auroc_tests/plot_h1_2_pr_curves.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
STEP1 = ROOT / "dynamic_and_static/ANN_classification_scripts/mlp_extension/mlp_experiments_gpu2026/step1_sampling"
OUT = ROOT / "results/experiments/auroc_tests"
INK, GREY = "#191919", "#666666"
NAMES = {"baseline": "None", "RU": "RU", "RO": "RO", "class_weight": "Class weight",
         "SM": "SMOTE", "SM_BL_1": "BL-SMOTE 1", "SM_BL_2": "BL-SMOTE 2"}
COLOUR = {"baseline": INK, "RU": "#257de0", "RO": "#f47230", "class_weight": "#00b894",
          "SM": "#6a4ce2", "SM_BL_1": "#f2a600", "SM_BL_2": "#ee7fac"}
PANELS = [("(a) Random sampling and class weighting", ["RU", "RO", "class_weight"]),
          ("(b) SMOTE family", ["SM", "SM_BL_1", "SM_BL_2"])]

# ---- pooled predictions (all arms must hold the same loans in the same order)
y, prob = None, {}
for arm in NAMES:
    d = pd.concat([pd.read_csv(STEP1 / arm / f"window_{k}" / "final_test_predictions.csv") for k in range(35)])
    if y is None:
        y = d["y_Actual"].to_numpy()
    assert (d["y_Actual"].to_numpy() == y).all(), arm
    prob[arm] = d["y_Predicted_probability"].to_numpy()

# ---- same number of flagged loans
order = np.argsort(-prob["baseline"], kind="stable")
found = np.cumsum(y[order])                     # defaults found by None when it flags the n riskiest loans
rows = []
for arm in NAMES:
    flag = prob[arm] >= 0.5
    n, tp = int(flag.sum()), int(y[flag].sum())
    rows.append({"method": NAMES[arm], "auroc": roc_auc_score(y, prob[arm]),
                 "pr_auc": average_precision_score(y, prob[arm]), "flagged_at_0.5": n, "defaults_found": tp,
                 "recall": tp / y.sum(), "precision": tp / n, "none_defaults_found_same_n": int(found[n - 1]),
                 "none_recall_same_n": found[n - 1] / y.sum(), "none_precision_same_n": found[n - 1] / n,
                 "none_threshold_same_n": prob["baseline"][order][n - 1]})
tab = pd.DataFrame(rows)
tab.round(6).to_csv(OUT / "h1_2_equal_flags.csv", index=False)
print(tab.round(4).to_string(index=False))
tab = tab.set_index("method")

# ---- figure
plt.rcParams.update({"font.family": "Lato", "font.size": 8.5, "axes.edgecolor": GREY, "axes.linewidth": 0.6,
                     "xtick.color": GREY, "ytick.color": GREY, "text.color": INK, "axes.labelcolor": INK})
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.5), sharey=True)
for ax, (title, arms) in zip(axes, PANELS):
    ax.axhline(y.mean(), color=GREY, lw=0.7, ls=(0, (4, 3)))
    ax.text(0.01, y.mean() - 0.008, "Default rate (0.236)", color=GREY, fontsize=7, va="top")
    for arm in ["baseline"] + arms:
        p, r, _ = precision_recall_curve(y, prob[arm])
        keep = r >= 0.01                         # the first few loans give an unstable precision
        t = tab.loc[NAMES[arm]]
        top = arm == "baseline"
        ax.plot(r[keep][::20], p[keep][::20], color=COLOUR[arm], lw=1.8 if top else 1.3, zorder=3 if top else 2,
                label=f"{NAMES[arm]} ({t['pr_auc']:.3f})")
        ax.plot(t["recall"], t["precision"], "o", ms=7, mfc=COLOUR[arm], mec="white", mew=1.2, zorder=5)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel("Recall (share of defaults found)")
    ax.set_xlim(0, 1); ax.set_ylim(0.2, 0.7)
    ax.grid(color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Method (PR-AUC)", fontsize=7.5, title_fontsize=7.5, frameon=False, loc="upper right")
axes[0].set_ylabel("Precision (share of flagged loans that default)")
fig.tight_layout()
fig.savefig(OUT / "pr_curves_h1_2.png", dpi=300)
