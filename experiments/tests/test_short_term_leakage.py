"""
Leakage tests for the short-term analysis data copies (CONTEXT.md Section 17).

The copies in `experiments/Short term analysis/data/` carry post-origination
columns (`post_*`) plus id/issue_d. This test asserts that NONE of them
survives into the feature matrix X built by:
  * the training-side loader -- CsvUtils.LoadData(...).splitDataFromClass()
    followed by non_feature_cols.drop_non_feature_cols(), exactly as
    run_experiment.py builds X_train (static and dynamic modes);
  * the test-side loader -- ClassifyCV.classify() in BOTH the static and the
    dynamic copy of classifyCrossValidation.py. A stub classifier captures the
    X passed to predict() and then aborts, so classify() writes no output.

Plus a synthetic check that any future `post_*` column is dropped by prefix.
Read-only on the data; classifyCrossValidation.py's import-time log file is
redirected into a temporary folder (never into static/ or dynamic/results/).

Run:  python experiments/tests/test_short_term_leakage.py
Needs Part 1 to have been run (the copies must exist).
"""

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CS_DIR = REPO_ROOT / "dynamic_and_static" / "LR_RF_classification_scripts" / "classification_scripts"
DATA_DIR = REPO_ROOT / "experiments" / "Short term analysis" / "data"
sys.path.insert(0, str(CS_DIR))

from non_feature_cols import drop_non_feature_cols, is_non_feature_col  # noqa: E402

CLASSE = "loan_status"
# One file of each kind: training-side and test-side, static, dynamic, validation.
TRAIN_SIDE_FILES = [
    ("static", DATA_DIR / "static" / "ohe_sorted_by_issue_d_and_then_id_train_data_20461_20240.csv"),
    ("dynamic", DATA_DIR / "dynamic" / "train_0.csv"),
    ("dynamic", DATA_DIR / "validation" / "validation_0.csv"),
]
TEST_SIDE_FILES = [
    ("static", DATA_DIR / "static" / "test_0.csv"),
    ("dynamic", DATA_DIR / "dynamic" / "test_34.csv"),
]


def _forbidden(cols):
    """Columns that must never be features: id, issue_d and anything post_*."""
    return [c for c in cols if c in ("id", "issue_d") or str(c).startswith("post_")]


def _load_module(name, path):
    """Imports a module from a file path under a unique name."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Captured(Exception):
    """Raised by the stub classifier once it has captured X."""


class _StubClf:
    """Records the X handed to predict(); aborts in predict_proba() before any output is written."""
    def __init__(self):
        self.X = None

    def predict(self, X):
        self.X = X
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        raise _Captured()


def test_copies_actually_carry_post_columns():
    # Guard against a vacuous pass: the copies must contain the columns we test for.
    for _, path in TRAIN_SIDE_FILES + TEST_SIDE_FILES:
        cols = pd.read_csv(path, nrows=0).columns
        assert _forbidden(cols), f"{path.name}: no post_*/id/issue_d columns -- was Part 1 run?"
        assert {"id", "issue_d", "post_last_pymnt_d"} <= set(cols)


def test_training_side_X_has_no_post_columns():
    for mode, path in TRAIN_SIDE_FILES:
        csvutils = _load_module(f"_st_{mode}_CsvUtils", CS_DIR / mode / "imbalance" / "CsvUtils.py")
        X, y = csvutils.LoadData(str(path), CLASSE).splitDataFromClass()
        X = drop_non_feature_cols(X)  # same call as run_experiment.py
        bad = _forbidden(X.columns)
        assert not bad, f"training-side X for {path.name} still has {bad}"
        assert CLASSE not in X.columns and len(y) == len(X)


def test_test_side_X_has_no_post_columns():
    import logging
    captured = {}
    prev = os.getcwd()
    # One temp folder for both modes: classifyCrossValidation.py calls
    # logging.basicConfig (results/classification_results_*.log) at import time,
    # and basicConfig only attaches a root handler once per process.
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "results").mkdir()
        os.chdir(tmp)
        try:
            for mode, path in TEST_SIDE_FILES:
                ccv = _load_module(f"_st_{mode}_ccv", CS_DIR / mode / "imbalance" / "classifyCrossValidation.py")
                clf = _StubClf()
                m = ccv.ClassifyCV(foldslist=None, dataset=str(path), clf=clf, clf_label="stub",
                                   trainingSet="train " + str(path), classe=CLASSE, verbose=False)
                try:
                    m.classify()
                except _Captured:
                    pass
                captured[(mode, path.name)] = clf.X
        finally:
            # Close and detach the import-time log handler so the temp folder can be removed.
            root = logging.getLogger()
            for h in list(root.handlers):
                h.close()
                root.removeHandler(h)
            os.chdir(prev)
    for (mode, name), X in captured.items():
        assert X is not None, f"{mode} classify() never reached predict()"
        bad = _forbidden(X.columns)
        assert not bad, f"test-side X ({mode} classifyCrossValidation.py) for {name} still has {bad}"


def test_prefix_rule_catches_future_post_columns():
    df = pd.DataFrame({"loan_amnt": [1.0], "post_something_new": [2.0], "id": [3], "term_months": [36]})
    out = drop_non_feature_cols(df)
    assert list(out.columns) == ["loan_amnt", "term_months"]
    assert is_non_feature_col("post_anything") and not is_non_feature_col("purpose")


if __name__ == "__main__":
    tests = [test_copies_actually_carry_post_columns, test_training_side_X_has_no_post_columns,
             test_test_side_X_has_no_post_columns, test_prefix_rule_catches_future_post_columns]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print("ALL PASSED")
