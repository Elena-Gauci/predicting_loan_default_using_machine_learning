"""
Shared metrics for the experiments/ tree. Pooled AUROC follows CONTEXT.md
Section 3.1: always computed on concatenated predicted PROBABILITIES, never
on thresholded predicted labels.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss,
)

LOW_DEFAULT_QUARTER_THRESHOLD = 100


def pooled_auroc(y_true, y_proba):
    """
    y_true: 1D array-like of {0,1}.
    y_proba: either a 1D array of P(y=1), or a 2D array/DataFrame with the
    positive-class column at index 1 (sklearn predict_proba output) -- in
    which case column 1 is used, matching CONTEXT.md's "AUC prob" standard.
    """
    y_proba = np.asarray(y_proba)
    if y_proba.ndim == 2:
        y_proba = y_proba[:, 1]
    return roc_auc_score(np.asarray(y_true), y_proba)


def label_based_auroc(y_true, y_proba, threshold=0.5):
    """Ferreira's original (incorrect) 3-point ROC method, thresholded labels. Kept only for tests demonstrating divergence from pooled_auroc."""
    y_proba = np.asarray(y_proba)
    if y_proba.ndim == 2:
        y_proba = y_proba[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    return roc_auc_score(np.asarray(y_true), y_pred)


def secondary_metrics(y_true, y_proba, threshold=0.5):
    """Accuracy, precision, recall, F1, confusion matrix, Brier score at a fixed threshold."""
    y_proba = np.asarray(y_proba)
    if y_proba.ndim == 2:
        y_proba_pos = y_proba[:, 1]
    else:
        y_proba_pos = y_proba
    y_true = np.asarray(y_true)
    y_pred = (y_proba_pos >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "brier": brier_score_loss(y_true, y_proba_pos),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def per_quarter_auroc(y_true, y_proba, issue_d, low_default_threshold=LOW_DEFAULT_QUARTER_THRESHOLD):
    """
    y_true, y_proba: arrays aligned with issue_d (same row order).
    issue_d: array-like of '%b-%Y' strings (or already-parsed dates), same
    length, used to bucket rows into calendar quarters.

    Returns a DataFrame: one row per quarter present, with n, n_defaults,
    auroc (NaN if quarter has <2 classes present), and a low_default flag
    (n_defaults < low_default_threshold). Also returns a dict with mean,
    median, and IQR of the per-quarter AUROC values (quarters with a
    defined AUROC only).
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if y_proba.ndim == 2:
        y_proba = y_proba[:, 1]

    period = pd.PeriodIndex(pd.to_datetime(pd.Series(issue_d), format="%b-%Y"), freq="Q")

    df = pd.DataFrame({"quarter": period.astype(str), "y_true": y_true, "y_proba": y_proba})

    rows = []
    for q, sub in df.groupby("quarter"):
        n = len(sub)
        n_defaults = int(sub["y_true"].sum())
        if sub["y_true"].nunique() < 2:
            auroc = np.nan
        else:
            auroc = roc_auc_score(sub["y_true"], sub["y_proba"])
        rows.append(
            {
                "quarter": q,
                "n": n,
                "n_defaults": n_defaults,
                "auroc": auroc,
                "low_default_flag": n_defaults < low_default_threshold,
            }
        )

    per_quarter = pd.DataFrame(rows).sort_values("quarter").reset_index(drop=True)

    valid = per_quarter["auroc"].dropna()
    summary = {
        "mean": float(valid.mean()) if len(valid) else float("nan"),
        "median": float(valid.median()) if len(valid) else float("nan"),
        "iqr": float(valid.quantile(0.75) - valid.quantile(0.25)) if len(valid) else float("nan"),
        "n_quarters": int(len(per_quarter)),
        "n_quarters_low_default": int(per_quarter["low_default_flag"].sum()),
    }

    return per_quarter, summary
