"""
Extended evaluation metrics, computed ONCE per finished run on the test
predictions concatenated across all 35 windows (Bernard's standard -- not a
per-window average; see CONTEXT.md Section 3.1).

Two kinds of output, reported side by side (never one replacing the other):

  * "@0.5"   -- threshold 0.5, exactly as train_mlp.py and Table 4.12, so
               these numbers are directly comparable to Bernard.
  * "@tuned" -- per-window threshold that maximises F1 on that window's
               VALIDATION set (grid 0.01..0.99), then applied to that
               window's TEST set. Rationale: a fixed 0.5 cutoff is itself a
               likely cause of the low recall Bernard reports, separately
               from sampling. The threshold is chosen on validation only,
               so the test set never influences it.

Design choice to flag: the threshold is tuned PER WINDOW (each window has
its own model, so its own probability scale), not once on the pooled
validation predictions. The per-window thresholds are saved so this is
auditable.

Threshold-free metrics (AUROC, PR-AUC, Brier, calibration) do not depend
on either threshold.
"""

import json
import logging
import os

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

log = logging.getLogger(__name__)

THRESHOLD_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)   # 0.01 .. 0.99


def tune_threshold_on_validation(y_val, p_val, grid=THRESHOLD_GRID):
    """
    Return the threshold in `grid` that maximises F1 on the validation set.
    Ties -> the smallest such threshold (deterministic).
    """
    y_val = np.asarray(y_val).astype(int)
    p_val = np.asarray(p_val, dtype=float)
    f1s = [f1_score(y_val, (p_val >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def _label_metrics(y_true, y_pred, suffix):
    """Confusion-matrix metrics at one threshold, keys suffixed e.g. '_at_0.5'."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        f"accuracy{suffix}": accuracy_score(y_true, y_pred),
        f"precision{suffix}": precision_score(y_true, y_pred, zero_division=0),
        f"recall{suffix}": recall_score(y_true, y_pred, zero_division=0),
        f"f1{suffix}": f1_score(y_true, y_pred, zero_division=0),
        # MCC stays informative under heavy imbalance (uses all four cells).
        f"mcc{suffix}": matthews_corrcoef(y_true, y_pred),
        f"balanced_accuracy{suffix}": balanced_accuracy_score(y_true, y_pred),
        # G-mean = sqrt(sensitivity * specificity).
        f"g_mean{suffix}": float(np.sqrt(tpr * tnr)),
        f"tp{suffix}": int(tp), f"fp{suffix}": int(fp),
        f"tn{suffix}": int(tn), f"fn{suffix}": int(fn),
    }


def compute_extended_metrics(y_true, y_prob, output_dir, run_name,
                             tuned_threshold=None, extra=None):
    """
    Compute and save all metrics for one run (one step x arm).

    y_true, y_prob   -- concatenated test labels / predicted probabilities
    tuned_threshold  -- scalar, or an array aligned with y_true (one value
                        per test row = that row's window threshold). None
                        skips the tuned-threshold block.
    extra            -- optional dict of extra columns (e.g. n_windows).

    Writes <output_dir>/<run_name>_extended_metrics.csv,
           <run_name>_pr_curve.png, <run_name>_calibration.png
    and returns the metrics dict.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    assert len(y_true) == len(y_prob), "labels and probabilities differ in length"

    m = {"run": run_name, "n": int(len(y_true)), "n_positive": int(y_true.sum())}

    # --- threshold-free ----------------------------------------------------
    # "AUC prob": ROC AUC from probabilities -- Bernard's correct standard.
    m["auroc_prob"] = roc_auc_score(y_true, y_prob)
    # PR-AUC / average precision -- more informative than ROC under imbalance.
    m["pr_auc_average_precision"] = average_precision_score(y_true, y_prob)
    # Brier score -- mean squared error of the probabilities (calibration +
    # sharpness). Matters because this is a PD model and resampling is known
    # to distort predicted probabilities.
    m["brier_score"] = brier_score_loss(y_true, y_prob)

    # --- @0.5 (comparable to Table 4.12) ------------------------------------
    m.update(_label_metrics(y_true, (y_prob >= 0.5).astype(int), "_at_0.5"))

    # --- @tuned ------------------------------------------------------------
    if tuned_threshold is not None:
        thr = np.broadcast_to(np.asarray(tuned_threshold, dtype=float), y_prob.shape)
        m.update(_label_metrics(y_true, (y_prob >= thr).astype(int), "_at_tuned"))
        m["tuned_threshold_mean"] = float(np.mean(thr))
        m["tuned_threshold_min"] = float(np.min(thr))
        m["tuned_threshold_max"] = float(np.max(thr))

    if extra:
        m.update(extra)

    # --- PR curve ------------------------------------------------------------
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    plt.figure(figsize=(7, 6))
    plt.plot(rec, prec, lw=1.5, label=f"AP = {m['pr_auc_average_precision']:.3f}")
    plt.axhline(y_true.mean(), color="grey", ls="--", lw=1,
                label=f"no-skill (base rate {y_true.mean():.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"Precision-Recall curve -- {run_name}")
    plt.xlim(0, 1); plt.ylim(0, 1); plt.legend(loc="upper right")
    plt.savefig(os.path.join(output_dir, f"{run_name}_pr_curve.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # --- Reliability diagram (10 equal-width bins) ----------------------------
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="perfectly calibrated")
    plt.plot(mean_pred, frac_pos, "o-", lw=1.5, label=f"model (Brier {m['brier_score']:.4f})")
    plt.xlabel("Mean predicted probability"); plt.ylabel("Observed default rate")
    plt.title(f"Reliability diagram -- {run_name}")
    plt.xlim(0, 1); plt.ylim(0, 1); plt.legend(loc="upper left")
    plt.savefig(os.path.join(output_dir, f"{run_name}_calibration.png"), dpi=120, bbox_inches="tight")
    plt.close()
    # Save the calibration points too, so the plot can be redrawn exactly.
    pd.DataFrame({"mean_predicted": mean_pred, "fraction_positive": frac_pos}).to_csv(
        os.path.join(output_dir, f"{run_name}_calibration_points.csv"), index=False)

    out = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in m.items()}
    pd.DataFrame([out]).to_csv(os.path.join(output_dir, f"{run_name}_extended_metrics.csv"), index=False)
    log.info("Extended metrics for %s: AUROC %.4f, PR-AUC %.4f, recall@0.5 %.4f%s",
             run_name, m["auroc_prob"], m["pr_auc_average_precision"], m["recall_at_0.5"],
             f", recall@tuned {m['recall_at_tuned']:.4f}" if "recall_at_tuned" in m else "")
    return m
