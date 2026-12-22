"""
Class-imbalance handling for the MLP -- the core of Step 1.

Bernard's thesis (Ch. 4.3 / 5.2) notes that his dynamic ANN was never
combined with any imbalance technique, and links that to its low TP / high
FN. This module adds the same five resamplers he used for LR/RF, plus a
sixth option (class weighting) that needs no resampling at all.

API fixes for current imbalanced-learn (same as CONTEXT.md Section 7):
  * `sampling_strategy`, not the removed `ratio` argument;
  * BorderlineSMOTE is its own class (kind="borderline-1"/"borderline-2"),
    not SMOTE(kind=...).

Known limitation (decision E, kept deliberately): plain SMOTE / BorderlineSMOTE
interpolate between neighbours in feature space, so the 110 one-hot dummy
columns of synthetic rows can take fractional values (e.g. addr_state_CA =
0.37). SMOTENC would avoid that but is a different technique from Bernard's.
Bernard's LR/RF SMOTE runs have the same property. Note it in the
methodology chapter.

Another difference from Bernard's LR/RF pipeline worth stating: there the
sampler ran on UNSCALED features inside a GridSearchCV pipeline; here it runs
on the SCALED training data (as the Step 1 spec requires), so SMOTE's
nearest-neighbour distances are computed on standardised numeric columns.
"""

import logging

import numpy as np
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.utils.class_weight import compute_class_weight

from .config import SAMPLER_RANDOM_STATE

log = logging.getLogger(__name__)

VALID_METHODS = ("none", "RU", "RO", "SM", "SM_BL_1", "SM_BL_2", "class_weight")


def _make_sampler(method, params):
    """Instantiate the imbalanced-learn sampler for one arm."""
    ss = params.get("sampling_strategy")
    if ss is None:
        raise ValueError(f"{method}: sampling_params must include 'sampling_strategy'")
    rs = params.get("random_state", SAMPLER_RANDOM_STATE)

    if method == "RU":
        return RandomUnderSampler(sampling_strategy=ss, random_state=rs)
    if method == "RO":
        return RandomOverSampler(sampling_strategy=ss, random_state=rs)

    k = params.get("k_neighbors")
    if k is None:
        raise ValueError(f"{method}: sampling_params must include 'k_neighbors'")
    if method == "SM":
        return SMOTE(sampling_strategy=ss, k_neighbors=int(k), random_state=rs)
    if method == "SM_BL_1":
        return BorderlineSMOTE(sampling_strategy=ss, k_neighbors=int(k),
                               kind="borderline-1", random_state=rs)
    if method == "SM_BL_2":
        return BorderlineSMOTE(sampling_strategy=ss, k_neighbors=int(k),
                               kind="borderline-2", random_state=rs)
    raise ValueError(f"No sampler for method {method!r}")


def _assert_scaler_fit_on(X, scaler):
    """
    Invariant (a): the scaler was fit on exactly this training matrix,
    before resampling. Two checks that together make this near-certain:
      * the scaler saw exactly len(X) rows;
      * the scaled columns of X have mean ~0 and std ~1. That is only
        true for the data the scaler was fit on, not for val/test.
    """
    if scaler is None:
        return  # scaled=False runs: nothing to check
    assert int(scaler.n_samples_seen_) == len(X), (
        f"scaler saw {scaler.n_samples_seen_} rows but X_train has {len(X)}: "
        "the scaler was not fit on this training fold")
    cols = scaler.columns_scaled_
    means = X[cols].to_numpy(float).mean(axis=0)
    stds = X[cols].to_numpy(float).std(axis=0)
    # Constant columns have std 0 before and after scaling -> skip them.
    nonconst = scaler.scale_ != 1.0
    assert np.allclose(means, 0.0, atol=1e-6), \
        "scaled train columns are not mean-0: scaler not fit on this data"
    assert np.allclose(stds[nonconst], 1.0, atol=1e-4), \
        "scaled train columns are not unit-variance: scaler not fit on this data"


def apply_imbalance_handling(X_train_scaled, y_train, run_config, scaler=None, fold="train"):
    """
    Apply the arm's imbalance technique to the TRAINING fold only.

    Parameters
    ----------
    X_train_scaled : DataFrame, already standardised by `scaler`
    y_train        : Series of 0/1 labels
    run_config     : RunConfig -- uses .sampling_method and .sampling_params
    scaler         : the fitted StandardScaler (used for invariant (a))
    fold           : must be "train"; the explicit argument exists so a
                     mistaken call on validation/test data fails loudly

    Returns
    -------
    X_out, y_out, class_weight, info
      class_weight is None for every method except 'class_weight', where it
      is a Keras-style {0: w0, 1: w1} dict for model.fit(class_weight=...).
      info is a small dict of before/after counts for the log.
    """
    method = run_config.sampling_method
    params = dict(run_config.sampling_params)
    if method not in VALID_METHODS:
        raise ValueError(f"Unknown sampling_method {method!r}; expected {VALID_METHODS}")

    # Invariant (b): only ever the training fold. Validation and test must
    # keep their true class distribution (they are what we evaluate on, and
    # EarlyStopping monitors val_loss).
    assert fold == "train", "imbalance handling must only be applied to the training fold"
    _assert_scaler_fit_on(X_train_scaled, scaler)

    n0, n1 = int((y_train == 0).sum()), int((y_train == 1).sum())
    info = {"method": method, "params": params, "before_n0": n0, "before_n1": n1}

    if method == "none":
        info.update(after_n0=n0, after_n1=n1)
        return X_train_scaled, y_train, None, info

    if method == "class_weight":
        # No resampling at all -- just per-class loss weights. Recomputed
        # from THIS window's training labels every time (never a global
        # weight), because the default rate drifts across windows (e.g.
        # ~26.8% at window 15 vs ~16% at window 34).
        classes = np.unique(y_train)
        weights = compute_class_weight("balanced", classes=classes, y=y_train)
        cw = {int(c): float(w) for c, w in zip(classes, weights)}
        # Optional extra scaling of the positive (default) class weight --
        # 1.0 in Step 1, tuned by Optuna in Steps 2, 3, 4a, 4b.
        mult = float(params.get("positive_class_multiplier", 1.0))
        cw[1] = cw[1] * mult
        # Invariant (c): class_weight performs no resampling. We return the
        # SAME objects we were given, and assert it.
        X_out, y_out = X_train_scaled, y_train
        assert X_out is X_train_scaled and y_out is y_train
        info.update(after_n0=n0, after_n1=n1, class_weight=cw)
        log.info("class_weight: %s (multiplier %.3f)", cw, mult)
        return X_out, y_out, cw, info

    sampler = _make_sampler(method, params)
    X_res, y_res = sampler.fit_resample(X_train_scaled, y_train)
    info.update(after_n0=int((y_res == 0).sum()), after_n1=int((y_res == 1).sum()))
    log.info("%s %s: n0 %d->%d, n1 %d->%d", method, params,
             n0, info["after_n0"], n1, info["after_n1"])
    # Resampling must not change the feature columns.
    assert list(X_res.columns) == list(X_train_scaled.columns)
    return X_res, y_res, None, info
