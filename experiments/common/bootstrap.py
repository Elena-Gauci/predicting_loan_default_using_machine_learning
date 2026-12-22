"""
Paired cluster bootstrap for AUROC confidence intervals, clustered by
issue-month (Exp01's cluster unit). Whole clusters are resampled with
replacement; the same resample (same drawn cluster sequence) is used to
recompute pooled AUROC for both arms being compared, so the delta's CI
accounts for the paired/correlated nature of the two arms' predictions on
the same test rows.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _pooled_auroc(y_true, y_proba):
    y_proba = np.asarray(y_proba)
    if y_proba.ndim == 2:
        y_proba = y_proba[:, 1]
    return roc_auc_score(np.asarray(y_true), y_proba)


def cluster_bootstrap_ci(
    y_true,
    proba_a,
    proba_b,
    cluster_ids,
    n_resamples=1000,
    seed=0,
    ci=0.95,
):
    """
    y_true: array-like (0/1), length n.
    proba_a, proba_b: array-like of P(y=1) for arm A and arm B, length n
        (same row order/alignment as y_true). Pass proba_b == proba_a for a
        single-arm CI (delta will be all zeros).
    cluster_ids: array-like, length n, cluster label per row (e.g. issue
        month string) used as the resampling unit.

    Returns a dict:
      {
        "auroc_a": {"point": ..., "ci_low": ..., "ci_high": ...},
        "auroc_b": {"point": ..., "ci_low": ..., "ci_high": ...},
        "delta_b_minus_a": {"point": ..., "ci_low": ..., "ci_high": ...},
        "n_resamples": n_resamples, "seed": seed, "ci": ci,
      }
    Percentile CIs (2.5th/97.5th for ci=0.95) over `n_resamples` cluster
    resamples with replacement, same resample used for both arms each time.
    Deterministic under a fixed seed.
    """
    y_true = np.asarray(y_true)
    proba_a = np.asarray(proba_a)
    proba_b = np.asarray(proba_b)
    cluster_ids = np.asarray(cluster_ids)

    if proba_a.ndim == 2:
        proba_a = proba_a[:, 1]
    if proba_b.ndim == 2:
        proba_b = proba_b[:, 1]

    unique_clusters = np.unique(cluster_ids)
    n_clusters = len(unique_clusters)

    # Pre-index rows per cluster for fast resampling.
    cluster_row_idx = {c: np.where(cluster_ids == c)[0] for c in unique_clusters}

    point_a = _pooled_auroc(y_true, proba_a)
    point_b = _pooled_auroc(y_true, proba_b)
    point_delta = point_b - point_a

    rng = np.random.default_rng(seed)

    boot_a = np.empty(n_resamples)
    boot_b = np.empty(n_resamples)
    boot_delta = np.empty(n_resamples)

    for i in range(n_resamples):
        drawn_clusters = rng.choice(unique_clusters, size=n_clusters, replace=True)
        idx = np.concatenate([cluster_row_idx[c] for c in drawn_clusters])

        yt = y_true[idx]
        # Degenerate resample (all one class) -> AUROC undefined; skip by
        # recording NaN, excluded from the percentile calc below.
        if len(np.unique(yt)) < 2:
            boot_a[i] = np.nan
            boot_b[i] = np.nan
            boot_delta[i] = np.nan
            continue

        pa = proba_a[idx]
        pb = proba_b[idx]
        a_auc = roc_auc_score(yt, pa)
        b_auc = roc_auc_score(yt, pb)
        boot_a[i] = a_auc
        boot_b[i] = b_auc
        boot_delta[i] = b_auc - a_auc

    alpha = (1 - ci) / 2
    lo_q, hi_q = alpha, 1 - alpha

    def _ci(arr):
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            return float("nan"), float("nan")
        return float(np.quantile(valid, lo_q)), float(np.quantile(valid, hi_q))

    a_lo, a_hi = _ci(boot_a)
    b_lo, b_hi = _ci(boot_b)
    d_lo, d_hi = _ci(boot_delta)

    return {
        "auroc_a": {"point": float(point_a), "ci_low": a_lo, "ci_high": a_hi},
        "auroc_b": {"point": float(point_b), "ci_low": b_lo, "ci_high": b_hi},
        "delta_b_minus_a": {"point": float(point_delta), "ci_low": d_lo, "ci_high": d_hi},
        "n_resamples": n_resamples,
        "n_valid_resamples": int(np.sum(~np.isnan(boot_delta))),
        "seed": seed,
        "ci": ci,
    }


def single_arm_ci(y_true, proba, cluster_ids, n_resamples=1000, seed=0, ci=0.95):
    """Convenience wrapper: CI for a single arm's pooled AUROC (no delta)."""
    result = cluster_bootstrap_ci(y_true, proba, proba, cluster_ids, n_resamples=n_resamples, seed=seed, ci=ci)
    return result["auroc_a"]
