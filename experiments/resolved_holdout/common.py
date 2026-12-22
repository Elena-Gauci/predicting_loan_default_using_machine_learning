"""
Shared paths, config loading and helpers for the resolved temporal holdout
(RQ2 H2.3, RQ4, RQ5). Every script in experiments/resolved_holdout/ imports
this module, so file locations, month parsing, the cutoff rule, the split and
the non-feature rule live in exactly one place.

Rules enforced here (CONTEXT.md Sections 11, 17, 18):
  * Read-only on every source folder. Outputs go to
    results/experiments/resolved_holdout/ (tracked csv/md/png/json) or to
    experiments/resolved_holdout/data/ (untracked derived data).
  * id, issue_d, every y_*, mob_*, flag_* and post_* column is a NON-feature
    column and can never enter X (see `feature_columns`).
  * Nothing that changes a result is hard-coded: values come from config.yaml.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# --------------------------------------------------------------------------
# Paths. Anchored on this file so the scripts work from any working folder.
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent                 # experiments/resolved_holdout/
REPO_ROOT = HERE.parents[1]                             # repo root
CONFIG_PATH = HERE / "config.yaml"

SHORT_TERM_DIR = REPO_ROOT / "experiments" / "Short term analysis"
CLASSIFICATION_SCRIPTS_DIR = (
    REPO_ROOT / "dynamic_and_static" / "LR_RF_classification_scripts" / "classification_scripts"
)

# The repo root (for `experiments.common...`), the short-term analysis folder
# (its name has spaces, so it is imported as a plain folder on sys.path) and
# classification_scripts/ (non_feature_cols.py) are put on sys.path once here.
for _p in (REPO_ROOT, SHORT_TERM_DIR, CLASSIFICATION_SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import short_term_common as stc            # noqa: E402  (loaders for the clean and raw files)
from non_feature_cols import is_non_feature_col  # noqa: E402

TARGET_COL = "loan_status"
ID_COL = "id"
ISSUE_D_COL = "issue_d"

# Prefixes of columns that are never features in this experiment, on top of
# non_feature_cols.py (which already covers id, issue_d and post_*).
RESOLVED_NON_FEATURE_PREFIXES = ("y_", "mob_", "flag_", "post_")
RESOLVED_NON_FEATURE_EXACT = {ID_COL, ISSUE_D_COL, TARGET_COL, "addr_state", "term", "term_months",
                              "issue_month", "issue_year", "partition", "split", "split_sensitivity"}

# Target name -> label column in the population table.
TARGETS = {"default": "y_default", "early12": "y_early12"}


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
def load_config(path=CONFIG_PATH):
    """Reads config.yaml into a dict."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def repo_path(rel):
    """Repo-relative path from config -> absolute Path."""
    return REPO_ROOT / rel


def output_root(cfg):
    """results/experiments/resolved_holdout/ (created if missing)."""
    p = repo_path(cfg["output_root"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_dir(cfg):
    """Untracked derived-data folder (created if missing)."""
    p = repo_path(cfg["data_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def population_table_path(cfg):
    """Part 0's population table: id, issue_d, term, all y_* / mob_* / flag_* columns."""
    return data_dir(cfg) / "population_targets.csv"


# --------------------------------------------------------------------------
# Months and the cutoff rule
# --------------------------------------------------------------------------
def to_month(s):
    """'Dec-2016' strings -> monthly Periods (raises on unparseable non-blank values)."""
    return stc.to_month(s)


def period(s):
    """'2013-11' -> Period('2013-11', 'M')."""
    return pd.Period(s, "M")


def derive_cutoff(snapshot, cfg):
    """CUTOFF_MONTH = SNAPSHOT_MONTH - term (36) - charge-off lag (5 months, 150-day rule).

    A loan issued in month m reaches maturity at m + 36; if it is in arrears at
    maturity, LendingClub charges it off no later than 150 days (5 months) later.
    So by the snapshot every loan issued up to the cutoff has had time to reach
    a final status (Fully Paid or Charged Off).
    """
    pop = cfg["population"]
    return snapshot - int(pop["term_months"]) - int(pop["chargeoff_lag_months"])


def resolve_split(cfg, cutoff, first_month, which=None):
    """Split bounds as Periods for the active (or named) split. 'cutoff' and null are resolved."""
    name = which or cfg["split"]["active"]
    s = cfg["split"][name]

    def _p(v, default):
        if v is None:
            return default
        if v == "cutoff":
            return cutoff
        return period(v)

    return {
        "name": name,
        "train_start": _p(s["train_start"], first_month),
        "train_end": _p(s["train_end"], None),
        "test_start": _p(s["test_start"], None),
        "test_end": _p(s["test_end"], cutoff),
    }


def assign_split(issue_month, bounds):
    """Series of 'train' / 'test' / None for each loan, from its issue month (Period)."""
    out = pd.Series(np.full(len(issue_month), None, dtype=object), index=issue_month.index)
    tr = (issue_month >= bounds["train_start"]) & (issue_month <= bounds["train_end"])
    te = (issue_month >= bounds["test_start"]) & (issue_month <= bounds["test_end"])
    out[tr] = "train"
    out[te] = "test"
    return out


def check_split(df, split_col="split"):
    """Hard checks: strictly ordered in time, no id overlap. Raises on failure."""
    tr = df[df[split_col] == "train"]
    te = df[df[split_col] == "test"]
    tr_m = to_month(tr[ISSUE_D_COL])
    te_m = to_month(te[ISSUE_D_COL])
    if not tr_m.max() < te_m.min():
        raise AssertionError(f"Split not ordered: max(train)={tr_m.max()} >= min(test)={te_m.min()}")
    overlap = set(tr[ID_COL]) & set(te[ID_COL])
    if overlap:
        raise AssertionError(f"{len(overlap)} ids in both train and test")
    return {"train_max": str(tr_m.max()), "test_min": str(te_m.min()), "id_overlap": 0}


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def is_resolved_non_feature(col):
    """True if `col` must never be used as a feature in this experiment."""
    c = str(col)
    return (is_non_feature_col(c) or c in RESOLVED_NON_FEATURE_EXACT
            or c.startswith(RESOLVED_NON_FEATURE_PREFIXES))


def feature_columns(columns):
    """Borrower feature columns (arm A): every column that is not a non-feature column."""
    return [c for c in columns if not is_resolved_non_feature(c)]


def assert_no_leak(columns):
    """Raises if any non-feature column is in a feature list (used before every fit)."""
    bad = [c for c in columns if is_resolved_non_feature(c)]
    if bad:
        raise AssertionError(f"Non-feature columns in X: {bad}")
