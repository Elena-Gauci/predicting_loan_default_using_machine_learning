"""
diagnose_lr_smote_drift.py

PURPOSE
-------
Bernard's Table 4.11 (dynamic LR/RF) reports AUROC ~0.72 for LR combined with
SMOTE, SMOTE BL 1, and SMOTE BL 2 [1]. Our recomputed concatenated AUROC for
these three configurations is off by 0.009-0.014, well outside the +/-0.005
tolerance that held for every other configuration (baseline, RU, RO, and all
RF variants).

The one code change that touches exactly this area is Fix 2 in CONTEXT.md:
    SMOTE(kind="borderline1"/"borderline2") -> BorderlineSMOTE(kind=...)
This was a CLASS swap (imbalanced-learn >=0.4 removed the `kind` parameter
from SMOTE entirely), not just a renamed argument, so it's the most likely
suspect. But LR's grid search (Table 4.9: C in [0.001..1000], solver in
[newton-cg, lbfgs, liblinear, sag]) is also a plausible independent cause,
especially if a solver fails to converge on the resampled data.

This script isolates the two candidate causes on a SINGLE window (window 0)
so it runs in seconds, not hours:

  PART A - Sampler isolation
      Fit each sampler variant on window 0's training data with a FIXED,
      arbitrary LR (no grid search). If AUROC differs a lot across sampler
      variants even with everything else held constant, the sampler is
      contributing to the drift.

  PART B - Grid search isolation
      Run the full Table 4.9/4.10 grid search per sampler variant and
      record (a) which hyperparameters get selected and (b) whether any
      solver throws a ConvergenceWarning. Convergence failures are a classic
      source of "small code change, disproportionate downstream effect"
      because LogisticRegression's default max_iter=100 can silently return
      an under-optimized model without raising an error type you'd notice.

  PART C - Synthetic sample sanity check
      Compare how many synthetic samples each sampler variant actually
      generates for the same sampling_strategy value, and whether that
      count is stable across random_state re-runs. If BorderlineSMOTE's
      current implementation behaves differently near the decision
      boundary than the old `kind=` parameter did, this is where it would
      show up first.

USAGE
-----
Edit DATA_DIR below to point at your window 0 train/test files, then run:
    conda activate p2p-dissertation
    python diagnose_lr_smote_drift.py

References
----------
[1] B. Mizzi, "P2P Loan Repayment Prediction with Imbalanced Training Sets,"
    M.S. thesis, Dept. Artificial Intelligence, Univ. of Malta, 2022, Table 4.11.
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ---------------------------------------------------------------------------
# CONFIG - point these at your actual window 0 files. Adjust column names
# to match your data (target column name, feature columns).
# ---------------------------------------------------------------------------
DATA_DIR = "dynamic_and_static/data"          # <-- edit to your path
TRAIN_FILE = f"{DATA_DIR}/train_0.csv"         # <-- edit filename pattern
TEST_FILE = f"{DATA_DIR}/test_0.csv"           # <-- edit filename pattern
TARGET_COL = "target"                          # <-- edit if different
RANDOM_STATE = 1                                # Bernard's scripts use random_state=1

# Table 4.9 / 4.10 hyperparameter grids (unchanged from Bernard)
LR_PARAM_GRID = {
    "clf__C": [0.001, 0.01, 0.1, 1, 10, 100, 1000],
    "clf__solver": ["newton-cg", "lbfgs", "liblinear", "sag"],
}
SAMPLER_RATIO_GRID = [0.8, 0.9, 1.0]
SAMPLER_K_NEIGHBORS_GRID = [1, 3, 5, 7]


def load_window(train_path, test_path, target_col):
    """Load one window's train/test CSVs. Assumes data is already sorted
    per Bernard's issue_d-then-id convention (i.e. these files are the
    pre-split, pre-sorted windowed CSVs already in your repo)."""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].values
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].values
    return X_train, y_train, X_test, y_test


def part_a_sampler_isolation(X_train, y_train, X_test, y_test):
    """Fix the classifier, vary only the sampler. If AUROC swings a lot
    here, the sampler class swap is a real contributor to the drift."""
    print("\n" + "=" * 70)
    print("PART A: Sampler isolation (LR hyperparameters held fixed)")
    print("=" * 70)

    # Arbitrary but fixed LR config, deliberately NOT grid-searched here,
    # so any AUROC difference below is attributable only to the sampler.
    fixed_lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000,
                                   random_state=RANDOM_STATE)

    samplers = {
        "SMOTE (regular)": SMOTE(sampling_strategy=1.0, k_neighbors=5,
                                  random_state=RANDOM_STATE),
        "BorderlineSMOTE (BL1)": BorderlineSMOTE(sampling_strategy=1.0, k_neighbors=5,
                                                  kind="borderline-1",
                                                  random_state=RANDOM_STATE),
        "BorderlineSMOTE (BL2)": BorderlineSMOTE(sampling_strategy=1.0, k_neighbors=5,
                                                  kind="borderline-2",
                                                  random_state=RANDOM_STATE),
    }

    results = {}
    for name, sampler in samplers.items():
        pipe = ImbPipeline([("smt", sampler), ("clf", fixed_lr)])
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        auroc = roc_auc_score(y_test, probs)
        results[name] = auroc
        print(f"  {name:28s} -> AUROC (window 0 only) = {auroc:.4f}")

    spread = max(results.values()) - min(results.values())
    print(f"\n  Spread across sampler variants (fixed LR): {spread:.4f}")
    if spread > 0.01:
        print("  -> Sampler choice alone produces a meaningful AUROC swing.")
        print("     The BorderlineSMOTE class swap is a plausible primary cause.")
    else:
        print("  -> Sampler choice alone does NOT explain a 0.01+ swing.")
        print("     Look at Part B (grid search / solver convergence) instead.")
    return results


def part_b_grid_search_isolation(X_train, y_train, X_test, y_test):
    """Run the actual Table 4.9/4.10 grid search per sampler and watch
    for convergence warnings, which silently degrade LR fits."""
    print("\n" + "=" * 70)
    print("PART B: Grid search isolation (full Table 4.9/4.10 grids)")
    print("=" * 70)

    sampler_builders = {
        "SM": lambda: SMOTE(random_state=RANDOM_STATE),
        "SM_BL_1": lambda: BorderlineSMOTE(kind="borderline-1", random_state=RANDOM_STATE),
        "SM_BL_2": lambda: BorderlineSMOTE(kind="borderline-2", random_state=RANDOM_STATE),
    }

    for name, build_sampler in sampler_builders.items():
        print(f"\n  --- {name} ---")
        pipe = ImbPipeline([("smt", build_sampler()), ("clf", LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE))])

        param_grid = dict(LR_PARAM_GRID)
        param_grid["smt__sampling_strategy"] = SAMPLER_RATIO_GRID
        param_grid["smt__k_neighbors"] = SAMPLER_K_NEIGHBORS_GRID

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            gs = GridSearchCV(pipe, param_grid, cv=5, scoring="roc_auc", n_jobs=4)
            gs.fit(X_train, y_train)
            n_convergence_warnings = sum(
                1 for w in caught if issubclass(w.category, ConvergenceWarning)
            )

        probs = gs.predict_proba(X_test)[:, 1]
        auroc = roc_auc_score(y_test, probs)

        print(f"  Selected params: {gs.best_params_}")
        print(f"  Window 0 AUROC: {auroc:.4f}")
        print(f"  ConvergenceWarning count during grid search: {n_convergence_warnings}")
        if n_convergence_warnings > 0:
            print("  -> LR is failing to converge for some hyperparameter "
                  "combinations. This alone can shift which combo the grid "
                  "search picks as 'best', independent of the sampler.")


def part_c_synthetic_sample_sanity_check(X_train, y_train):
    """Compare how many synthetic samples each sampler actually creates,
    and whether repeated fits with the same random_state are stable."""
    print("\n" + "=" * 70)
    print("PART C: Synthetic sample count sanity check")
    print("=" * 70)

    n_minority_before = int((y_train == 1).sum())
    n_majority_before = int((y_train == 0).sum())
    print(f"  Before resampling: minority={n_minority_before}, majority={n_majority_before}")

    samplers = {
        "SMOTE (regular)": SMOTE(sampling_strategy=1.0, random_state=RANDOM_STATE),
        "BorderlineSMOTE (BL1)": BorderlineSMOTE(sampling_strategy=1.0, kind="borderline-1",
                                                  random_state=RANDOM_STATE),
        "BorderlineSMOTE (BL2)": BorderlineSMOTE(sampling_strategy=1.0, kind="borderline-2",
                                                  random_state=RANDOM_STATE),
    }

    for name, sampler in samplers.items():
        # Run twice with the same random_state to confirm determinism.
        X_res_1, y_res_1 = sampler.fit_resample(X_train, y_train)
        X_res_2, y_res_2 = sampler.fit_resample(X_train, y_train)
        n_after_1 = int((y_res_1 == 1).sum())
        stable = np.array_equal(np.sort(y_res_1), np.sort(y_res_2)) and \
            X_res_1.shape == X_res_2.shape
        print(f"  {name:28s} -> minority after = {n_after_1:6d} "
              f"(stable across re-fit: {stable})")

        # BorderlineSMOTE, unlike plain SMOTE, only oversamples "danger"
        # points near the class boundary. If very few danger points exist
        # in this window, it can generate FEWER synthetic samples than
        # sampling_strategy=1.0 nominally asks for -- a real and expected
        # behavioral difference from plain SMOTE, not a bug, but exactly
        # the kind of thing that shifts AUROC vs. the old `kind=` API.
        if n_after_1 < n_majority_before:
            print("     NOTE: minority count after resampling is still below "
                   "the majority count -- BorderlineSMOTE found fewer "
                   "borderline points than sampling_strategy=1.0 requested. "
                   "This is expected BorderlineSMOTE behavior, but it means "
                   "the achieved class balance differs from plain SMOTE's.")


if __name__ == "__main__":
    print("Loading window 0 train/test data...")
    X_train, y_train, X_test, y_test = load_window(TRAIN_FILE, TEST_FILE, TARGET_COL)
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    part_a_sampler_isolation(X_train, y_train, X_test, y_test)
    part_b_grid_search_isolation(X_train, y_train, X_test, y_test)
    part_c_synthetic_sample_sanity_check(X_train, y_train)

    print("\n" + "=" * 70)
    print("HOW TO READ THE RESULTS")
    print("=" * 70)
    print("""
  - If Part A shows a large spread across samplers with LR held fixed,
    the BorderlineSMOTE class swap (Fix 2 in CONTEXT.md) is contributing
    to the drift. Next step: compare against imbalanced-learn's own
    changelog/docs for the exact `kind=` -> class-based behavioral diff,
    and consider whether m_neighbors (BorderlineSMOTE's extra parameter,
    which didn't exist under the old `kind=` API) needs to be set
    explicitly to match Bernard's original behavior as closely as
    possible.

  - If Part B shows ConvergenceWarnings, especially concentrated on one
    solver (commonly 'liblinear' or 'sag' on imbalanced data), the grid
    search may be silently selecting an under-converged model for some
    windows. Fix: raise max_iter (Bernard's original scripts may not have
    set this explicitly, since older sklearn versions had different
    convergence defaults/behavior).

  - If Part C shows BorderlineSMOTE generating notably fewer synthetic
    minority samples than plain SMOTE (or than the nominal
    sampling_strategy target), that's a real behavioral difference
    between the old and new APIs, not a coding bug -- but it means the
    two are not directly equivalent, and the resulting AUROC gap may be
    a genuine, reportable methodological note for your dissertation
    rather than something to "fix" away.

  Whichever pattern you see, re-run this same script on window 34 (the
  short window) and one middle window (e.g. window 17) to confirm the
  cause is consistent across windows before changing anything in the
  full 35-window pipeline.
""")