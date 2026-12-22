"""
calibration_metrics.py
======================

Common calibration analysis for every model run in this dissertation,
including the replication runs. It reads the prediction files that the runs
already wrote (no model is refitted) and computes, for each run:

    * AUROC (only as a sanity check against the existing AUROC summaries)
    * Brier score and Brier skill score
    * log loss
    * calibration-in-the-large (mean predicted PD minus observed default rate)
      and the observed/expected (O/E) ratio
    * calibration intercept and calibration slope (logistic recalibration,
      Cox [1]; see also Van Calster et al. [2])
    * expected calibration error (ECE) with 10 equal-frequency bins [3]

Each metric is computed (a) on the concatenated predictions of all test
windows, which matches the AUROC standard of the project (CONTEXT.md 3.1), and
(b) per test window, so that the mean and IQR over windows can be reported as
well (CONTEXT.md section 13 rules).

It then compares runs WITH macroeconomic variables (MEVs) against the matching
run WITHOUT MEVs (same model, same design, same sampler), with a paired
cluster bootstrap over test windows (or issue months for Exp01) for the
differences in Brier score and log loss.

Runs covered (the prediction folders that feed the thesis tables):
    1. Static LR/RF replication        static/predictions_refactar/
    2. Dynamic LR/RF (+ national MEVs) dynamic/_archive/predictions_refactar/
    3. XGBoost / LightGBM replication  XGBoost_LGBM_classification_scripts/results/{xgb,lgbm_dynamic,lgbm_static}/
    4. MLP replication (8 architectures) ANN_classification_scripts/p2p-mlp-handoff/p2p-mlp-handoff/mlp/
    5. MLP extension (steps 1, 2, RQ3)  ANN_classification_scripts/mlp_extension/mlp_experiments/
    6. Exp01 temporal holdout          results/experiments/exp01_temporal_holdout/<run_id>/predictions/

Older or superseded prediction folders (archive/, static/predictions/,
dynamic/predictions/, dynamic/data_mev_per_loan/predictions_refactar/) are
NOT read, so that no run is counted twice. See README.md.

IMPORTANT interpretation notes (also in README.md):
    * Resampling (RU, RO, SMOTE family) and class weighting deliberately shift
      predicted probabilities towards the minority class, so these runs are
      badly calibrated by construction [4]. Compare MEV vs no-MEV only WITHIN
      the same sampler; do not rank samplers by calibration.
    * Labels in the late test windows are right-censored (default rate falls
      from about 27% to about 0.5%). Calibration is therefore measured against
      the observed, censored label. A variable that only tracks issue date can
      improve calibration-in-the-large without carrying any risk information,
      so an MEV improvement in calibration has the same vintage confound as an
      AUROC improvement. Only Exp01 has an issue-month control arm (B).

Run (PowerShell, from the repository root, conda env active, OneDrive stopped):
    python experiments/Calibration/calibration_metrics.py
    python experiments/Calibration/calibration_metrics.py --sources dynamic_lrrf exp01
    python experiments/Calibration/calibration_metrics.py --n-boot 0      # skip the bootstrap

Outputs (default results/experiments/calibration/):
    calibration_summary.csv       one row per run, metrics on concatenated predictions + per-window mean/IQR
    calibration_per_window.csv    one row per run and test window
    reliability_points.csv        10-bin reliability curve per run (concatenated predictions)
    mev_comparisons.csv           MEV minus no-MEV differences with bootstrap 95% CIs
    label_check.csv               check that every 35-window run used the same test labels
    figures/reliability_*.png     reliability diagrams, MEV vs no-MEV
    MANIFEST.json                 settings, inputs and run time

Dependencies: numpy, pandas, matplotlib only (no scikit-learn), so the script
also runs outside the p2p-dissertation environment.

References
[1] D. R. Cox, "Two further applications of a model for binary regression,"
    Biometrika, vol. 45, no. 3/4, pp. 562-565, 1958.
[2] B. Van Calster, D. J. McLernon, M. van Smeden, L. Wynants, and
    E. W. Steyerberg, "Calibration: the Achilles heel of predictive analytics,"
    BMC Medicine, vol. 17, Art. no. 230, 2019.
[3] M. P. Naeini, G. F. Cooper, and M. Hauskrecht, "Obtaining well calibrated
    probabilities using Bayesian binning," in Proc. 29th AAAI Conf. Artificial
    Intelligence, 2015, pp. 2901-2907.
[4] A. Dal Pozzolo, O. Caelen, R. A. Johnson, and G. Bontempi, "Calibrating
    probability with undersampling for unbalanced classification," in Proc.
    IEEE Symp. Series on Computational Intelligence (SSCI), 2015, pp. 159-166.
[5] G. W. Brier, "Verification of forecasts expressed in terms of
    probability," Monthly Weather Review, vol. 78, no. 1, pp. 1-3, 1950.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # no screen needed; figures are only saved to file
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. PATHS AND SETTINGS
# ---------------------------------------------------------------------------

# This file lives in <repo>/experiments/Calibration/, so the repo root is two levels up.
REPO_ROOT = Path(__file__).resolve().parents[2]

LRRF = REPO_ROOT / "dynamic_and_static" / "LR_RF_classification_scripts" / "classification_scripts"
BOOST = REPO_ROOT / "dynamic_and_static" / "XGBoost_LGBM_classification_scripts" / "results"
MLP_REPL = REPO_ROOT / "dynamic_and_static" / "ANN_classification_scripts" / "p2p-mlp-handoff" / "p2p-mlp-handoff" / "mlp"
MLP_EXT = REPO_ROOT / "dynamic_and_static" / "ANN_classification_scripts" / "mlp_extension" / "mlp_experiments"
# gpu2026 reruns of Step 2 and the RQ3 steps (VM_RUN_MLP.md; CPU VM despite the tag name); used for those steps when
# present, so the reference and the MEV steps come from the same machine. Step 1 always from MLP_EXT.
# Renamed 2026-12-09 from mlp_experiments_gpu to the tagged out-root (CONTEXT.md Section 21).
MLP_EXT_GPU = MLP_EXT.parent / "mlp_experiments_gpu2026"
EXP01 = REPO_ROOT / "results" / "experiments" / "exp01_temporal_holdout"

DEFAULT_OUT = REPO_ROOT / "results" / "experiments" / "calibration"

N_WINDOWS = 35          # Mizzi's 35 test windows (34 x 5,000 + 1 x 3,500)
N_TEST_LOANS = 173_500  # total test loans over the 35 windows
N_BINS = 10             # bins for ECE and the reliability curve
EPS_LOGLOSS = 1e-15     # clipping for log loss (probabilities of exactly 0 or 1)
EPS_LOGIT = 1e-6        # clipping before taking the logit for slope/intercept
SEED = 935              # same global seed as Exp01 and config.py
MIN_DEFAULTS = 100      # windows with fewer defaults are flagged (CONTEXT.md 13)

# One common name for each class-imbalance configuration across all sources.
SAMPLER_ALIASES = {"baseline": "none", "NA": "none", "": "none", "RU": "RU", "RO": "RO",
                   "SM": "SM", "SM_BL_1": "SM_BL_1", "SM_BL_2": "SM_BL_2",
                   "class_weight": "class_weight"}
MODEL_ALIASES = {"Logistic Regression": "LR", "Random Forest": "RF", "LR": "LR", "RF": "RF"}

ALL_SOURCES = ["static_lrrf", "dynamic_lrrf", "boosting", "mlp_replication", "mlp_extension", "exp01"]


def log(msg):
    """Print a time-stamped progress line (flushed, so it shows up in redirected logs)."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 2. LOADERS
# Every loader yields one dict per run:
#   meta : dict with source, model, design, sampler, mev, step, run_label
#   y    : 1-D int array of observed labels (1 = Charged Off)
#   p    : 1-D float array of predicted PD
#   win  : 1-D int array, the test-window (or cluster) index of every row
# ---------------------------------------------------------------------------

def _read_window_files(files_by_window, y_col, p_col):
    """Read one prediction file per window and stack them in window order.

    files_by_window: dict {window_index: Path}. Must contain 0..34 exactly,
    otherwise the run is incomplete and is skipped by the caller.
    """
    ys, ps, ws = [], [], []
    for k in sorted(files_by_window):
        df = pd.read_csv(files_by_window[k], usecols=[y_col, p_col])
        ys.append(df[y_col].to_numpy(dtype=np.int8))
        ps.append(df[p_col].to_numpy(dtype=np.float64))
        ws.append(np.full(len(df), k, dtype=np.int16))
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ws)


def _complete(files_by_window, label):
    """True if all 35 windows are present; otherwise warn and return False."""
    missing = sorted(set(range(N_WINDOWS)) - set(files_by_window))
    if missing:
        log(f"  SKIP {label}: missing windows {missing[:5]}{'...' if len(missing) > 5 else ''}")
        return False
    return True


def _split_mev(technique):
    """Split a run_experiment.py technique tag such as 'SM_BL_1_mev_per_loan_pub'
    into (sampler, mev variant). No suffix means no MEVs.

    Since 2026-12-08 the national MEV variants are the publication-timed reruns
    ('_mev_pub', '_mev_per_loan_pub'). The October runs with the plain 1-month lag
    ('_mev', '_mev_per_loan') let GDPC1 and CSUSHPISA be seen before publication and are
    superseded: they return mev=None and are skipped by load_lrrf. The window-blended merge
    ('_mev_pub') is superseded as well (2026-12-08) and is skipped the same way.
    State MEVs (H3.2/H3.3): '_state_mev_pub' and its placebo '_state_mev_placebo_pub'."""
    if technique.endswith("_state_mev_placebo_pub"):
        return technique[: -len("_state_mev_placebo_pub")], "state_placebo"
    if technique.endswith("_state_mev_pub"):
        return technique[: -len("_state_mev_pub")], "state"
    if technique.endswith("_mev_per_loan_pub"):
        return technique[: -len("_mev_per_loan_pub")], "national_per_loan"
    if technique.endswith("_mev_pub"):
        return technique[: -len("_mev_pub")], None
    if technique.endswith("_mev_per_loan"):
        return technique[: -len("_mev_per_loan")], None
    if technique.endswith("_mev"):
        return technique[: -len("_mev")], None
    return technique, "none"


def load_lrrf(folder, design, pattern, keep=lambda tech: True):
    """Static or dynamic LR/RF output of run_experiment.py (columns test, pred_prob).
    `folder` may be one folder or a list of (folder, keep) pairs; keep(tech) selects techniques."""
    sources = folder if isinstance(folder, list) else [(folder, keep)]
    groups = {}  # (classifier, technique) -> {window: path}
    for fold, keep_tech in sources:
        if not fold.exists():
            continue
        for f in fold.glob("*_predictions.csv"):
            m = pattern.match(f.stem)
            if not m:
                continue
            window, clf, tech = int(m.group("w")), m.group("clf"), m.group("tech")
            if keep_tech(tech):
                groups.setdefault((clf, tech), {})[window] = f
    for (clf, tech), files in sorted(groups.items()):
        sampler, mev = _split_mev(tech)
        if mev is None:      # superseded run: 1-month lag or window blend (see _split_mev)
            continue
        label = f"{design} {MODEL_ALIASES[clf]} {sampler} mev={mev}"
        if not _complete(files, label):
            continue
        y, p, w = _read_window_files(files, "test", "pred_prob")
        yield dict(meta=dict(source=f"{design}_lrrf", model=MODEL_ALIASES[clf], design=design,
                             sampler=SAMPLER_ALIASES.get(sampler, sampler), mev=mev, step="",
                             cluster="test_window"),
                   y=y, p=p, win=w)


def load_static_lrrf():
    # File name: ohe_sorted_..._20240_test_<k>_<classifier>_<technique>_predictions
    pat = re.compile(r"^.*_test_(?P<w>\d+)_(?P<clf>Logistic Regression|Random Forest)_(?P<tech>.+)_predictions$")
    yield from load_lrrf(LRRF / "static" / "predictions_refactar", "static", pat)


def load_dynamic_lrrf():
    # File name: train_<k>_test_<k>_<classifier>_<technique>_predictions
    # These are the October VM runs behind dynamic/results/auroc_summary.csv
    # (see per_window_auroc.py); their MEV variants are superseded and skipped (see _split_mev).
    pat = re.compile(r"^train_\d+_test_(?P<w>\d+)_(?P<clf>Logistic Regression|Random Forest)_(?P<tech>.+)_predictions$")
    # The publication-timed MEV reruns (2026-12-08) are in dynamic/predictions_refactar/; only
    # their "_pub" techniques are read from there, so no configuration is counted twice.
    yield from load_lrrf([(LRRF / "dynamic" / "_archive" / "predictions_refactar", lambda t: True),
                          (LRRF / "dynamic" / "predictions_refactar", lambda t: t.endswith("_pub"))],
                         "dynamic", pat)


def load_boosting():
    """XGBoost / LightGBM: map each hyperparameter-file row to (design, sampler, window),
    exactly as aggregate_boosting_results.py does."""
    runs = {"xgb": "XGBoost", "lgbm_dynamic": "LightGBM", "lgbm_static": "LightGBM"}
    for run, model in runs.items():
        hp_file = BOOST / run / "hyperparameters" / "hyperparameters.csv"
        if not hp_file.is_file():
            log(f"  SKIP boosting run {run}: no {hp_file}")
            continue
        hp = pd.read_csv(hp_file, keep_default_na=False)
        groups = {}  # (design, sampler) -> {window: path}
        for row in range(len(hp)):
            f = BOOST / run / "predictions" / f"{row}_test_predictions.csv"
            if not f.is_file():
                continue
            r = hp.loc[row]
            design = "dynamic" if str(r["train_set_name"]).startswith("train_") else "static"
            sampler = str(r["sampling_technique"]).strip() or "NA"   # NA is stored as an empty cell
            window = int(str(r["test_set_name"]).split("_")[-1])
            groups.setdefault((design, sampler), {})[window] = f
        for (design, sampler), files in sorted(groups.items()):
            label = f"{design} {model} {sampler}"
            if not _complete(files, label):
                continue
            y, p, w = _read_window_files(files, "loan_status_test", "pred_prob_test")
            yield dict(meta=dict(source="boosting", model=model, design=design,
                                 sampler=SAMPLER_ALIASES.get(sampler, sampler), mev="none", step="",
                                 cluster="test_window"),
                       y=y, p=p, win=w)


def load_mlp_replication():
    """Mizzi's 8 dynamic MLP architectures (Table 4.12), 35 windows each.
    The hyperparameter file lists one row per (architecture, window); rows are
    grouped by their architecture settings so that the label is explicit."""
    hp_file = MLP_REPL / "hyperparameters_and_final_results" / "hyperparameters.csv"
    if not hp_file.is_file():
        log(f"  SKIP MLP replication: no {hp_file}")
        return
    hp = pd.read_csv(hp_file)
    arch_cols = ["layer_1", "layer_2", "learning_rate", "batch_size", "dropout_1", "dropout_2", "epochs"]
    groups = {}       # architecture tuple -> {window: path}
    first_model = {}  # architecture tuple -> lowest model_no, so arch1..arch8 follow the file order
    for _, r in hp.iterrows():
        f = MLP_REPL / "final_test_predictions" / f"model_{int(r['model_no'])}_final_predictions.csv"
        if not f.is_file():
            continue
        key = tuple(r[c] for c in arch_cols)
        window = int(str(r["test_data"]).split("_")[-1])
        groups.setdefault(key, {})[window] = f
        first_model[key] = min(first_model.get(key, 10**9), int(r["model_no"]))
    for i, (key, files) in enumerate(sorted(groups.items(), key=lambda kv: first_model[kv[0]])):
        arch = "arch{}: {}-{} lr={} bs={} do={}/{}".format(i + 1, *key[:6])
        if not _complete(files, arch):
            continue
        y, p, w = _read_window_files(files, "y_Actual", "y_Predicted_probability")
        yield dict(meta=dict(source="mlp_replication", model="MLP", design="dynamic", sampler="none",
                             mev="none", step=arch, cluster="test_window"),
                   y=y, p=p, win=w)


def load_mlp_extension():
    """MLP extension: step folder / arm folder / window_k / final_test_predictions.csv."""
    # Thesis steps (2026-12-08): 1, 2 and the RQ3 steps, which use the same inputs as the
    # dynamic LR/RF runs (mev labels match theirs). The older steps 3, 4a (two variables,
    # older timing) and 4b (dropped) are not read.
    step_mev = {"step1_sampling": ("1", "none"), "step2_optuna": ("2", "none"),
                "step3_national_mev_pub": ("3pub", "national_per_loan"),
                "step4a_state_mev_pub": ("4apub", "state"),
                "step4a_state_mev_placebo_pub": ("4aplacebo", "state_placebo")}
    for step_dir, (step, mev) in step_mev.items():
        root = MLP_EXT_GPU if (step != "1" and MLP_EXT_GPU.is_dir()) else MLP_EXT
        for arm_dir in sorted((root / step_dir).glob("*")):
            if not arm_dir.is_dir():
                continue
            files = {}
            for wdir in arm_dir.glob("window_*"):
                f = wdir / "final_test_predictions.csv"
                if f.is_file():
                    files[int(wdir.name.split("_")[-1])] = f
            label = f"MLP step {step} {arm_dir.name}"
            if not _complete(files, label):
                continue
            y, p, w = _read_window_files(files, "y_Actual", "y_Predicted_probability")
            yield dict(meta=dict(source="mlp_extension", model="MLP", design="dynamic",
                                 sampler=SAMPLER_ALIASES.get(arm_dir.name, arm_dir.name), mev=mev,
                                 step=step, cluster="test_window"),
                       y=y, p=p, win=w)


def load_exp01():
    """Exp01 temporal holdout. One file per model x arm; there are no test windows,
    so issue QUARTERS (9) are used as 'windows' for the per-window table, and issue
    MONTHS are used as bootstrap clusters (as in Exp01's own bootstrap)."""
    run_dirs = sorted(d for d in EXP01.glob("*") if (d / "predictions").is_dir())
    if not run_dirs:
        log("  SKIP Exp01: no run folder with predictions/")
        return
    run_dir = run_dirs[-1]  # the latest run (currently 20260919T112841Z_9f5a6c4)
    arm_mev = {"A": "none", "B": "issue_month_ordinal", "C": "national_13"}
    for f in sorted((run_dir / "predictions").glob("*_test_predictions.csv")):
        model, arm = f.stem.split("_")[:2]
        df = pd.read_csv(f, usecols=["issue_d", "y_true", "y_proba"])
        month = pd.PeriodIndex(pd.to_datetime(df["issue_d"], format="%b-%Y"), freq="M")
        quarter = month.asfreq("Q")
        q_codes = pd.factorize(quarter, sort=True)[0]
        m_codes = pd.factorize(month, sort=True)[0]
        yield dict(meta=dict(source="exp01", model=model, design="temporal_holdout", sampler="none",
                             mev=arm_mev[arm], step=f"arm {arm}", cluster="issue_month",
                             exp01_run=run_dir.name),
                   y=df["y_true"].to_numpy(dtype=np.int8), p=df["y_proba"].to_numpy(dtype=np.float64),
                   win=q_codes.astype(np.int16), clusters=m_codes.astype(np.int16),
                   win_labels=[str(q) for q in sorted(quarter.unique())])


LOADERS = {"static_lrrf": load_static_lrrf, "dynamic_lrrf": load_dynamic_lrrf, "boosting": load_boosting,
           "mlp_replication": load_mlp_replication, "mlp_extension": load_mlp_extension, "exp01": load_exp01}


# ---------------------------------------------------------------------------
# 3. METRICS
# ---------------------------------------------------------------------------

def auroc(y, p):
    """AUROC via the Mann-Whitney rank statistic (ties get average ranks).
    Same value as sklearn.metrics.roc_auc_score; used only as a sanity check."""
    ranks = pd.Series(p).rank(method="average").to_numpy()
    # FIXED 2026-12-16: float, not the int sum of the int8 labels. On Windows with numpy 1.x that sum is
    # int32, so n1 * n0 (~5e9 for 173,500 loans) overflowed and the pooled AUROC came out as ~3.3.
    n1 = float(y.sum())
    n0 = float(len(y)) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def logistic_recalibration(y, p):
    """Calibration intercept and slope [1], [2].

    slope     : b in  logit P(y=1) = a + b * logit(p)      (ideal 1; < 1 means
                predictions are too extreme, > 1 too moderate)
    intercept : a in  logit P(y=1) = a + 1 * logit(p)      (slope fixed at 1 via
                an offset; ideal 0; > 0 means PDs are too low on average)
    Both are fitted by Newton-Raphson on the binomial log-likelihood, so no
    extra package is needed.
    """
    lp = np.log(np.clip(p, EPS_LOGIT, 1 - EPS_LOGIT) / (1 - np.clip(p, EPS_LOGIT, 1 - EPS_LOGIT)))
    if y.sum() in (0, len(y)):
        return np.nan, np.nan

    def sigmoid(z):
        # Clip the linear predictor so exp() cannot overflow.
        return 1 / (1 + np.exp(-np.clip(z, -35, 35)))

    # Intercept with offset (slope fixed at 1): one-parameter Newton-Raphson.
    a = 0.0
    for _ in range(50):
        mu = sigmoid(a + lp)
        hess = np.sum(mu * (1 - mu))
        if hess <= 0:
            a = np.nan
            break
        step = np.sum(y - mu) / hess
        a += step
        if abs(step) < 1e-10:
            break

    # Intercept and slope together: two-parameter Newton-Raphson.
    # If the predictions hardly vary (e.g. a degenerate window where a model gives
    # almost the same PD to every loan), the slope is not identifiable and NaN is
    # returned instead of stopping the whole run.
    if np.std(lp) < 1e-8:
        return a, np.nan
    X = np.column_stack([np.ones_like(lp), lp])
    beta = np.array([0.0, 1.0])
    for _ in range(100):
        mu = sigmoid(X @ beta)
        grad = X.T @ (y - mu)
        hess = (X * (mu * (1 - mu))[:, None]).T @ X
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return a, np.nan
        beta += step
        if not np.all(np.isfinite(beta)):
            return a, np.nan
        if np.max(np.abs(step)) < 1e-10:
            break
    return a, beta[1]


def reliability_bins(y, p, n_bins=N_BINS):
    """Equal-frequency bins of predicted PD: mean predicted vs observed rate per bin.
    Equal-frequency bins avoid empty bins when PDs are concentrated in a narrow range."""
    order = np.argsort(p, kind="mergesort")
    bins = np.array_split(order, n_bins)
    rows = []
    for b, idx in enumerate(bins):
        rows.append(dict(bin=b + 1, n=len(idx), mean_pred=p[idx].mean(), obs_rate=y[idx].mean()))
    return pd.DataFrame(rows)


def calibration_metrics(y, p):
    """All metrics for one set of predictions (pooled run or one window)."""
    y = y.astype(np.float64)
    n = len(y)
    base = y.mean()
    mean_pred = p.mean()
    brier = np.mean((p - y) ** 2)
    brier_ref = base * (1 - base)  # Brier of always predicting the observed default rate
    pc = np.clip(p, EPS_LOGLOSS, 1 - EPS_LOGLOSS)
    logloss = -np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))
    rel = reliability_bins(y, p)
    ece = np.sum(rel["n"] / n * np.abs(rel["mean_pred"] - rel["obs_rate"]))
    mce = np.max(np.abs(rel["mean_pred"] - rel["obs_rate"]))
    intercept, slope = logistic_recalibration(y, p)
    return dict(n=n, n_default=int(y.sum()), default_rate=base, mean_pred=mean_pred,
                citl=mean_pred - base,                               # calibration-in-the-large
                oe_ratio=base / mean_pred if mean_pred > 0 else np.nan,  # observed / expected
                brier=brier,
                brier_skill=1 - brier / brier_ref if brier_ref > 0 else np.nan,
                logloss=logloss, ece=ece, mce=mce,
                cal_intercept=intercept, cal_slope=slope,
                auroc=auroc(y.astype(np.int8), p))


# ---------------------------------------------------------------------------
# 4. PAIRED CLUSTER BOOTSTRAP FOR MEV vs NO-MEV DIFFERENCES
# ---------------------------------------------------------------------------

def _cluster_sums(y, p, clusters):
    """Per-cluster sums needed for the pooled Brier score and log loss, so that
    each bootstrap replicate only needs to add up cluster totals (fast)."""
    pc = np.clip(p, EPS_LOGLOSS, 1 - EPS_LOGLOSS)
    df = pd.DataFrame({"c": clusters, "sq": (p - y) ** 2,
                       "ll": -(y * np.log(pc) + (1 - y) * np.log(1 - pc)),
                       "p": p, "y": y.astype(np.float64)})
    g = df.groupby("c").agg(n=("y", "size"), sq=("sq", "sum"), ll=("ll", "sum"), p=("p", "sum"), y=("y", "sum"))
    return g.sort_index()


def paired_bootstrap(run_a, run_b, n_boot, rng):
    """Difference (B minus A) in pooled Brier, log loss and |CITL|, with a 95%
    percentile CI from resampling clusters (test windows, or issue months for
    Exp01) with replacement. Both runs are resampled with the SAME clusters,
    which keeps the pairing. Requires identical labels in both runs."""
    ga = _cluster_sums(run_a["y"], run_a["p"], run_a["clusters"])
    gb = _cluster_sums(run_b["y"], run_b["p"], run_b["clusters"])

    def stats(g, w):
        n = (g["n"].to_numpy() * w).sum()
        return np.array([(g["sq"].to_numpy() * w).sum() / n,
                         (g["ll"].to_numpy() * w).sum() / n,
                         abs((g["p"].to_numpy() * w).sum() / n - (g["y"].to_numpy() * w).sum() / n)])

    point = stats(gb, 1) - stats(ga, 1)
    out = dict(d_brier=point[0], d_logloss=point[1], d_abs_citl=point[2])
    if n_boot > 0:
        k = len(ga)
        reps = np.empty((n_boot, 3))
        for i in range(n_boot):
            # w[c] = how many times cluster c is drawn in this replicate
            w = np.bincount(rng.integers(0, k, k), minlength=k)
            reps[i] = stats(gb, w) - stats(ga, w)
        lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
        for j, name in enumerate(["d_brier", "d_logloss", "d_abs_citl"]):
            out[f"{name}_ci_low"], out[f"{name}_ci_high"] = lo[j], hi[j]
    return out


# Which runs are compared: (filter for the MEV run, function that gives the
# matching reference run's key). A run's key is (source, model, design, sampler, mev, step).
def comparison_pairs(keys):
    """Build the list of (reference key, MEV key, comparison name)."""
    keyset = set(keys)
    pairs = []
    for k in keys:
        source, model, design, sampler, mev, step = k
        if mev == "none" or mev == "issue_month_ordinal":
            continue
        if source in ("dynamic_lrrf",):
            ref = (source, model, design, sampler, "none", step)
            pairs.append((ref, k, f"{mev} vs none"))
        elif source == "mlp_extension":
            # Steps 3pub, 4apub and 4aplacebo all build on step 2 (mlp_extension README); the
            # label matches the LR/RF one ("<mev> vs none") so the tables line up.
            ref = (source, model, design, sampler, "none", "2")
            pairs.append((ref, k, f"{mev} vs none"))
        elif source == "exp01":
            pairs.append(((source, model, design, sampler, "none", "arm A"), k, "arm C vs arm A"))
            pairs.append(((source, model, design, sampler, "issue_month_ordinal", "arm B"), k,
                          "arm C vs arm B (vintage control)"))
    # Exp01: also the vintage control on its own (B vs A), to show how much a date proxy alone does.
    for k in keys:
        if k[0] == "exp01" and k[4] == "issue_month_ordinal":
            pairs.append(((k[0], k[1], k[2], k[3], "none", "arm A"), k, "arm B vs arm A (date proxy only)"))
    return [(a, b, name) for a, b, name in pairs if a in keyset and b in keyset]


# ---------------------------------------------------------------------------
# 5. FIGURES
# ---------------------------------------------------------------------------

def plot_reliability(rel_df, ref_label, mev_labels, title, out_path):
    """Reliability diagram: reference run and its MEV variants on one plot."""
    fig, ax = plt.subplots(figsize=(5.2, 5))
    shown = rel_df[rel_df["run_label"].isin([ref_label] + list(mev_labels))]
    hi = max(shown["mean_pred"].max(), shown["obs_rate"].max()) * 1.05  # axes fit the runs on this plot
    ax.plot([0, hi], [0, hi], ls="--", color="grey", lw=1, label="perfect calibration")
    for lab, style in [(ref_label, dict(color="black", marker="o"))] + \
                      [(m, dict(marker="s")) for m in mev_labels]:
        d = rel_df[rel_df["run_label"] == lab]
        if len(d):
            ax.plot(d["mean_pred"], d["obs_rate"], lw=1.2, ms=4, label=lab, **style)
    ax.set_xlabel("Mean predicted PD (bin)")
    ax.set_ylabel("Observed default rate (bin)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=6.5, loc="upper left")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. MAIN
# ---------------------------------------------------------------------------

def run_label(meta):
    """Short human-readable label of a run, used in all output tables."""
    parts = [meta["model"], meta["design"], meta["sampler"]]
    if meta["step"]:
        parts.append(meta["step"])
    parts.append(f"mev={meta['mev']}")
    return " | ".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--sources", nargs="+", choices=ALL_SOURCES, default=ALL_SOURCES,
                    help="which groups of runs to include (default: all)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap replicates (0 = no CIs)")
    args = ap.parse_args()

    t0 = time.time()
    out = args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    summary_rows, window_rows, rel_rows = [], [], []
    runs = {}          # key -> dict(y, p, clusters) kept for the bootstrap
    ref_labels = None  # test labels of the first 35-window run, for the label check
    label_check = []

    for src in args.sources:
        log(f"Loading {src} ...")
        for run in LOADERS[src]():
            meta = run["meta"]
            y, p, win = run["y"], run["p"], run["win"]
            label = run_label(meta)

            # --- basic integrity checks -------------------------------------
            if np.isnan(p).any():
                log(f"  SKIP {label}: {int(np.isnan(p).sum())} missing probabilities")
                continue
            if (p < 0).any() or (p > 1).any():
                log(f"  SKIP {label}: probabilities outside [0, 1]")
                continue
            if meta["design"] in ("static", "dynamic"):
                # All 35-window runs use the same 173,500 test loans in the same order,
                # so their labels must be identical. Anything else means a file mix-up.
                same = None
                if len(y) == N_TEST_LOANS:
                    if ref_labels is None:
                        ref_labels = (label, y.copy())
                    same = bool(np.array_equal(y, ref_labels[1]))
                label_check.append(dict(run_label=label, n=len(y), n_default=int(y.sum()),
                                        labels_identical_to_reference=same,
                                        reference_run=ref_labels[0] if ref_labels else ""))
                if same is False:
                    log(f"  WARNING {label}: test labels differ from {ref_labels[0]}")

            # --- metrics on concatenated predictions ------------------------
            pooled = calibration_metrics(y, p)

            # --- per-window metrics -----------------------------------------
            per_win = []
            for k in np.unique(win):
                m = win == k
                wm = calibration_metrics(y[m], p[m])
                wm.update(window=int(k), flag_lt_min_defaults=wm["n_default"] < MIN_DEFAULTS)
                if "win_labels" in run:
                    wm["window_label"] = run["win_labels"][int(k)]
                per_win.append(wm)
            pw = pd.DataFrame(per_win)
            for r in per_win:
                window_rows.append({**meta, "run_label": label, **r})

            # Per-window mean, median and IQR of the main metrics (CONTEXT.md 13 rule).
            agg = {}
            for col in ["brier", "logloss", "ece", "citl", "cal_slope", "auroc"]:
                q1, q3 = pw[col].quantile([0.25, 0.75])
                agg[f"{col}_win_mean"] = pw[col].mean()
                agg[f"{col}_win_median"] = pw[col].median()
                agg[f"{col}_win_iqr"] = q3 - q1
            summary_rows.append({**meta, "run_label": label, "n_windows": len(pw), **pooled, **agg})

            rel = reliability_bins(y, p)
            rel_rows.append(rel.assign(run_label=label, **meta))

            key = (meta["source"], meta["model"], meta["design"], meta["sampler"], meta["mev"], meta["step"])
            runs[key] = dict(y=y, p=p, clusters=run.get("clusters", win), label=label)
            log(f"  {label}: n={len(y):,}  Brier={pooled['brier']:.4f}  "
                f"CITL={pooled['citl']:+.4f}  slope={pooled['cal_slope']:.3f}  AUROC={pooled['auroc']:.4f}")

    if not summary_rows:
        sys.exit("No runs were loaded. Check the paths in section 1 of this script.")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "calibration_summary.csv", index=False)
    pd.DataFrame(window_rows).to_csv(out / "calibration_per_window.csv", index=False)
    rel_all = pd.concat(rel_rows, ignore_index=True)
    rel_all.to_csv(out / "reliability_points.csv", index=False)
    pd.DataFrame(label_check).to_csv(out / "label_check.csv", index=False)

    # --- MEV vs no-MEV comparisons ------------------------------------------
    log("Comparing MEV runs with their no-MEV reference ...")
    comp_rows = []
    pairs = comparison_pairs(list(runs))
    for ref_key, mev_key, name in pairs:
        a, b = runs[ref_key], runs[mev_key]
        if not np.array_equal(a["y"], b["y"]):
            log(f"  SKIP {name} for {b['label']}: labels differ from the reference run")
            continue
        res = paired_bootstrap(a, b, args.n_boot, rng)
        sa = summary.loc[summary["run_label"] == a["label"]].iloc[0]
        sb = summary.loc[summary["run_label"] == b["label"]].iloc[0]
        comp_rows.append(dict(comparison=name, source=mev_key[0], model=mev_key[1], design=mev_key[2],
                              sampler=mev_key[3], reference_run=a["label"], mev_run=b["label"],
                              brier_ref=sa["brier"], brier_mev=sb["brier"],
                              logloss_ref=sa["logloss"], logloss_mev=sb["logloss"],
                              ece_ref=sa["ece"], ece_mev=sb["ece"], d_ece=sb["ece"] - sa["ece"],
                              citl_ref=sa["citl"], citl_mev=sb["citl"],
                              slope_ref=sa["cal_slope"], slope_mev=sb["cal_slope"],
                              d_brier_win_mean=sb["brier_win_mean"] - sa["brier_win_mean"],
                              d_ece_win_mean=sb["ece_win_mean"] - sa["ece_win_mean"],
                              d_auroc=sb["auroc"] - sa["auroc"],
                              n_clusters=len(np.unique(a["clusters"])), **res))
    comp = pd.DataFrame(comp_rows)
    if len(comp):
        # Negative d_brier / d_logloss = the MEV run is better calibrated (lower is better).
        if "d_brier_ci_high" in comp:
            comp["brier_better_ci_excludes_0"] = comp["d_brier_ci_high"] < 0
            comp["brier_worse_ci_excludes_0"] = comp["d_brier_ci_low"] > 0
    comp.to_csv(out / "mev_comparisons.csv", index=False)

    # --- reliability diagrams: one per reference run that has MEV variants ---
    for ref_key in sorted({a for a, _, _ in pairs}):
        ref_label = runs[ref_key]["label"]
        mev_labels = sorted({runs[b]["label"] for a, b, _ in pairs if a == ref_key})
        fname = re.sub(r"[^A-Za-z0-9]+", "_", ref_label).strip("_")
        plot_reliability(rel_all, ref_label, mev_labels, ref_label, out / "figures" / f"reliability_{fname}.png")

    # --- manifest -------------------------------------------------------------
    manifest = dict(script=str(Path(__file__).relative_to(REPO_ROOT)),
                    created=time.strftime("%Y-%m-%d %H:%M:%S"), runtime_s=round(time.time() - t0, 1),
                    sources=args.sources, n_runs=len(summary), n_comparisons=len(comp),
                    n_boot=args.n_boot, seed=SEED, n_bins=N_BINS, binning="equal-frequency",
                    input_folders={k: str(v.relative_to(REPO_ROOT)) for k, v in
                                   dict(lrrf=LRRF, boosting=BOOST, mlp_replication=MLP_REPL,
                                        mlp_extension=MLP_EXT, exp01=EXP01).items()},
                    label_mismatches=int(sum(1 for r in label_check if r["labels_identical_to_reference"] is False)))
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    log(f"Done: {len(summary)} runs, {len(comp)} comparisons, outputs in {out} "
        f"({manifest['runtime_s']} s)")


if __name__ == "__main__":
    main()
