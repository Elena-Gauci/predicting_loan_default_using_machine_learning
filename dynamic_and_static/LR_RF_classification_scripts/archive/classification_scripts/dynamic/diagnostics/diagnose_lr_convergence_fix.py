"""
diagnose_lr_convergence_fix.py

FOLLOW-UP to diagnose_lr_smote_drift.py.

Part A (sampler isolation) showed the BorderlineSMOTE class swap only
accounts for ~0.003 AUROC difference -- not the cause of the 0.009-0.014
drift on LR + SM / SM_BL_1 / SM_BL_2.

Part B (grid search isolation) surfaced a flood of ConvergenceWarning /
LineSearchWarning during the LR grid search itself. That's the more
likely cause: if lbfgs/newton-cg fail to converge for many of the 336
hyperparameter combinations, GridSearchCV's "best" pick is chosen from
CV scores computed on under-optimized models, which is not what
Bernard's original grid search was selecting from.

This script re-runs ONLY the grid search step (window 0, same three
sampler configs) with max_iter raised well above sklearn's default of
100, and reports:
  1. Whether ConvergenceWarning count drops to (near) zero
  2. Whether the selected best_params_ changes
  3. Whether AUROC moves closer to Bernard's Table 4.11 target (0.72)

IMPORTANT: this does NOT change Bernard's searched hyperparameter grid
(C values, solvers, sampler ratios/k_neighbors all stay identical to
Table 4.9/4.10). It only gives the SAME solvers more iterations to
actually finish converging. If this closes the gap, it's a legitimate,
easily-documented library-version deviation, not a methodology change.

References
----------
[1] B. Mizzi, "P2P Loan Repayment Prediction with Imbalanced Training Sets,"
    M.S. thesis, Dept. Artificial Intelligence, Univ. of Malta, 2022, Table 4.9, 4.11.
"""

import warnings
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ---------------------------------------------------------------------------
# CONFIG - same as diagnose_lr_smote_drift.py, edit to match your paths
# ---------------------------------------------------------------------------
DATA_DIR = "dynamic_and_static/data"
TRAIN_FILE = f"{DATA_DIR}/train_0.csv"
TEST_FILE = f"{DATA_DIR}/test_0.csv"
TARGET_COL = "target"
RANDOM_STATE = 1

# Bernard's original grid (Table 4.9/4.10) - UNCHANGED
LR_PARAM_GRID_BASE = {
    "clf__C": [0.001, 0.01, 0.1, 1, 10, 100, 1000],
    "clf__solver": ["newton-cg", "lbfgs", "liblinear", "sag"],
}
SAMPLER_RATIO_GRID = [0.8, 0.9, 1.0]
SAMPLER_K_NEIGHBORS_GRID = [1, 3, 5, 7]

# The ONLY thing we're testing here: does more room to converge change
# the outcome? liblinear doesn't use max_iter the same way as the
# others but accepts it too, so this applies uniformly across the grid.
MAX_ITER_CANDIDATES = [100, 1000, 5000]  # 100 = sklearn default, for comparison

BERNARD_TARGET_AUROC = 0.72  # Table 4.11, all LR sampling variants


def load_window(train_path, test_path, target_col):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].values
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].values
    return X_train, y_train, X_test, y_test


def run_grid_search(X_train, y_train, X_test, y_test, sampler_name, build_sampler, max_iter):
    pipe = ImbPipeline([
        ("smt", build_sampler()),
        ("clf", LogisticRegression(max_iter=max_iter, random_state=RANDOM_STATE)),
    ])
    param_grid = dict(LR_PARAM_GRID_BASE)
    param_grid["smt__sampling_strategy"] = SAMPLER_RATIO_GRID
    param_grid["smt__k_neighbors"] = SAMPLER_K_NEIGHBORS_GRID

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        gs = GridSearchCV(pipe, param_grid, cv=5, scoring="roc_auc", n_jobs=4)
        gs.fit(X_train, y_train)
        n_warnings = sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))

    probs = gs.predict_proba(X_test)[:, 1]
    auroc = roc_auc_score(y_test, probs)
    return auroc, gs.best_params_, n_warnings


if __name__ == "__main__":
    print("Loading window 0 train/test data...")
    X_train, y_train, X_test, y_test = load_window(TRAIN_FILE, TEST_FILE, TARGET_COL)
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}\n")

    sampler_builders = {
        "SM": lambda: SMOTE(random_state=RANDOM_STATE),
        "SM_BL_1": lambda: BorderlineSMOTE(kind="borderline-1", random_state=RANDOM_STATE),
        "SM_BL_2": lambda: BorderlineSMOTE(kind="borderline-2", random_state=RANDOM_STATE),
    }

    print(f"Bernard's Table 4.11 target for all three: {BERNARD_TARGET_AUROC}\n")

    for sampler_name, build_sampler in sampler_builders.items():
        print("=" * 70)
        print(f"{sampler_name}")
        print("=" * 70)
        for max_iter in MAX_ITER_CANDIDATES:
            auroc, best_params, n_warn = run_grid_search(
                X_train, y_train, X_test, y_test, sampler_name, build_sampler, max_iter
            )
            delta = auroc - BERNARD_TARGET_AUROC
            flag = "OK" if abs(delta) <= 0.01 else "still off"  # window-0-only, so looser
            print(f"  max_iter={max_iter:5d} | AUROC={auroc:.4f} | "
                  f"delta={delta:+.4f} ({flag}) | "
                  f"ConvergenceWarnings={n_warn:4d} | best_params={best_params}")
        print()

    print("""
HOW TO READ THIS
-----------------
Watch two things as max_iter increases from 100 -> 1000 -> 5000:

  1. Does ConvergenceWarnings drop toward 0? If yes, the solvers just
     needed more room -- confirms the convergence-failure hypothesis.

  2. Does AUROC move measurably closer to 0.72 and STABILIZE (i.e. the
     1000 -> 5000 step barely changes anything further)? If yes, you've
     found the fix: raise max_iter uniformly across all LR scripts,
     re-run the full 35-window dynamic pipeline, and document this as
     a library-version deviation in your methodology chapter -- e.g.
     "LogisticRegression's max_iter was increased from the sklearn
     default to ensure convergence under scikit-learn 1.3.0, which
     uses a different line-search implementation than the library
     version used in Mizzi (2022); the searched hyperparameter grid
     itself (Table 4.9/4.10) was not altered."

If AUROC does NOT stabilize even at max_iter=5000, or warnings persist,
that points toward a different cause (e.g. genuine feature scale issues
independent of iteration budget) and we should look at whether specific
features have extreme ranges that are destabilizing the line search
regardless of iteration count.
""")