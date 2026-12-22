"""
diagnose_lr_convergence_fix_FAST.py

Faster version of diagnose_lr_convergence_fix.py, for diagnostic purposes
ONLY -- not a replacement for your actual replication pipeline.

Why this is slow in the full version:
  336 hyperparameter combos x 5 folds x 3 max_iter values x 3 samplers
  = 15,120 individual LR fits. At max_iter=5000, every combo that fails
  to converge burns through all 5000 iterations before giving up, which
  is expensive, especially for C=100/1000 with newton-cg (Hessian-based,
  the most expensive solver here).

This version cuts three things to get you an answer in minutes, not
tens of minutes:
  1. cv=3 instead of 5 (fine for a diagnostic; not for final results)
  2. max_iter in [100, 5000] only -- skip 1000, since we mainly want the
     before/after comparison, not the full curve
  3. Only the "SM" sampler for now. If this confirms the hypothesis, the
     same fix almost certainly applies to SM_BL_1 / SM_BL_2 too (they
     showed the same drift pattern in your earlier run), so you don't
     need to run all three to make the decision.

IMPORTANT: this reduced grid/cv is NOT what should go into your actual
dynamic pipeline scripts. Once you confirm max_iter is the fix, the
change to make in lr_sm.py / lr_sm_bl_1.py / lr_sm_bl_2.py is ONLY
raising max_iter -- keep cv=5 and the full Table 4.9/4.10 grid as-is.
"""

import time
import warnings
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ---------------------------------------------------------------------------
DATA_DIR = "dynamic_and_static/data"       # <-- edit to your path
TRAIN_FILE = f"{DATA_DIR}/train_0.csv"
TEST_FILE = f"{DATA_DIR}/test_0.csv"
TARGET_COL = "target"
RANDOM_STATE = 1

LR_PARAM_GRID_BASE = {
    "clf__C": [0.001, 0.01, 0.1, 1, 10, 100, 1000],   # kept full - this is what matters
    "clf__solver": ["newton-cg", "lbfgs", "liblinear", "sag"],  # kept full
}
SAMPLER_RATIO_GRID = [0.8, 0.9, 1.0]
SAMPLER_K_NEIGHBORS_GRID = [1, 3, 5, 7]

MAX_ITER_CANDIDATES = [100, 5000]  # before / after only
CV_FOLDS = 3                        # reduced from 5, diagnostic only
BERNARD_TARGET_AUROC = 0.72


def load_window(train_path, test_path, target_col):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].values
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].values
    return X_train, y_train, X_test, y_test


def run_grid_search(X_train, y_train, X_test, y_test, max_iter):
    pipe = ImbPipeline([
        ("smt", SMOTE(random_state=RANDOM_STATE)),
        ("clf", LogisticRegression(max_iter=max_iter, random_state=RANDOM_STATE)),
    ])
    param_grid = dict(LR_PARAM_GRID_BASE)
    param_grid["smt__sampling_strategy"] = SAMPLER_RATIO_GRID
    param_grid["smt__k_neighbors"] = SAMPLER_K_NEIGHBORS_GRID

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        gs = GridSearchCV(pipe, param_grid, cv=CV_FOLDS, scoring="roc_auc", n_jobs=4)
        t0 = time.time()
        gs.fit(X_train, y_train)
        elapsed = time.time() - t0
        n_warn = sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))

    probs = gs.predict_proba(X_test)[:, 1]
    auroc = roc_auc_score(y_test, probs)
    return auroc, gs.best_params_, n_warn, elapsed


if __name__ == "__main__":
    print("Loading window 0 train/test data...")
    X_train, y_train, X_test, y_test = load_window(TRAIN_FILE, TEST_FILE, TARGET_COL)
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"  cv={CV_FOLDS} folds, sampler=SMOTE only, "
          f"testing max_iter in {MAX_ITER_CANDIDATES}\n")
    print(f"Bernard's Table 4.11 target: {BERNARD_TARGET_AUROC}\n")

    for max_iter in MAX_ITER_CANDIDATES:
        print(f"--- max_iter={max_iter} ---")
        auroc, best_params, n_warn, elapsed = run_grid_search(
            X_train, y_train, X_test, y_test, max_iter
        )
        delta = auroc - BERNARD_TARGET_AUROC
        print(f"  Time: {elapsed:.1f}s | AUROC={auroc:.4f} | delta={delta:+.4f} | "
              f"ConvergenceWarnings={n_warn} | best_params={best_params}\n")

    print("""
READ THIS
---------
Compare the two blocks above:
  - ConvergenceWarnings should drop sharply (ideally to ~0) at max_iter=5000
  - AUROC should move measurably closer to 0.72

If both happen: max_iter is the fix. Apply it to lr_sm.py, lr_sm_bl_1.py,
lr_sm_bl_2.py (and their static/ counterparts, since they share the same
grid) using max_iter=5000 -- but restore cv=5 and the FULL sampler grids
in those actual pipeline scripts; this fast script's cv=3 was only to
get you an answer quickly.

If ConvergenceWarnings vanish but AUROC barely moves: the earlier
under-converged fits weren't actually driving the CV selection much,
and we should look elsewhere (e.g. specific unscaled features with
extreme ranges).
""")