"""
Shared paths, constants and loaders for the short-term (time-to-charge-off)
analysis in `experiments/Short term analysis/`.

Every part script (part0_verify.py, part1_copy_merge.py, ...) imports this
module so that file locations, the id-recovery logic and the date parsing
live in exactly one place.

Rules enforced here (see CONTEXT.md Sections 5, 11, 14 and Section 17 once
written):
  * Nothing in this module writes to any source folder. All loaders are
    read-only; outputs go to results/experiments/short_term_analysis/ or to
    experiments/Short term analysis/data/.
  * `last_pymnt_d` and every other repayment field is POST-origination
    information. It is loaded only for EDA and must never enter a feature
    matrix (the copies carry it with a `post_` prefix, see Part 1).
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paths -- anchored on this file so scripts work from any cwd.
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent                     # experiments/Short term analysis/
REPO_ROOT = HERE.parent.parent                              # repo root

CLASSIFICATION_SCRIPTS_DIR = (
    REPO_ROOT / "dynamic_and_static" / "LR_RF_classification_scripts" / "classification_scripts"
)
STATIC_DATA_DIR = CLASSIFICATION_SCRIPTS_DIR / "static" / "data"
DYNAMIC_DATA_DIR = CLASSIFICATION_SCRIPTS_DIR / "dynamic" / "data"
STATIC_TRAIN_FILENAME = "ohe_sorted_by_issue_d_and_then_id_train_data_20461_20240.csv"

RECOVERY_DIR = REPO_ROOT / "dissertation" / "data" / "mev_issue_d_recovery"
WINDOWS_WITH_ISSUE_D_DIR = RECOVERY_DIR / "windows_with_issue_d"
INTERMEDIATE_DIR = RECOVERY_DIR / "intermediate"
INTERMEDIATE_70 = INTERMEDIATE_DIR / "p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_70_percent_with_ids.csv"
INTERMEDIATE_30 = INTERMEDIATE_DIR / "p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_30_percent_with_ids.csv"
RAW_EXTRACTED_DIR = RECOVERY_DIR / "raw" / "extracted"
CLEAN_FILE = RAW_EXTRACTED_DIR / "p2p_lendingclub_clean.csv"

# Validation windows used by the XGBoost/LightGBM scripts (CONTEXT.md 16.1:
# `--data` defaults to `../data` relative to XGBoost_LGBM_classification_scripts).
XGB_DATA_DIR = REPO_ROOT / "dynamic_and_static" / "data"
# MLP handoff copy of the window files (CONTEXT.md Section 5).
MLP_HANDOFF_DATA_DIR = (
    REPO_ROOT / "dynamic_and_static" / "ANN_classification_scripts" / "p2p-mlp-handoff" / "p2p-mlp-handoff" / "data"
)

# This analysis' own (untracked) data tree. `raw/` holds LoanStats3d_securev1.csv
# (2015 issues), extracted from the spanned archive
# raw/dataset_subparts.zip(+.z01..z08) because it was never extracted into
# raw/extracted/ (the original extraction folder is left untouched).
ST_DATA_DIR = HERE / "data"
ST_RAW_DIR = ST_DATA_DIR / "raw"

RESULTS_DIR = REPO_ROOT / "results" / "experiments" / "short_term_analysis"

N_WINDOWS = 35
N_FULL = 578_331  # loans in the full (70% + 30%) dataset, CONTEXT.md 3.3

# Raw LoanStats files Ferreira concatenated in dataset_aggregator.ipynb cell 4,
# restricted to 2007-2016 issues (the 2017Q1/Q2 files are a later, Jul-2017
# snapshot and contain only 2017 issues, which are outside this dataset).
RAW_LOANSTATS_FILES = [
    RAW_EXTRACTED_DIR / "LoanStats3a_securev1.csv",
    RAW_EXTRACTED_DIR / "LoanStats3b_securev1.csv",
    RAW_EXTRACTED_DIR / "LoanStats3c_securev1.csv",
    ST_RAW_DIR / "LoanStats3d_securev1.csv",
    RAW_EXTRACTED_DIR / "LoanStats_securev1_2016Q1.csv",
    RAW_EXTRACTED_DIR / "LoanStats_securev1_2016Q2.csv",
    RAW_EXTRACTED_DIR / "LoanStats_securev1_2016Q3.csv",
    RAW_EXTRACTED_DIR / "LoanStats_securev1_2016Q4.csv",
]

# Columns wanted from the clean snapshot / raw files (Part 0 item 2).
EXTRA_COLS = [
    "term", "last_pymnt_d", "purpose", "funded_amnt", "total_pymnt", "total_rec_prncp",
    "out_prncp", "recoveries", "last_pymnt_amnt", "installment", "loan_status",
]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def sha256(path, chunk=1 << 20):
    """SHA-256 of a file, read in 1 MB chunks (files are up to ~500 MB)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def to_month(s):
    """Parses LendingClub 'Mon-YYYY' strings (e.g. 'Dec-2016') to monthly Periods.

    Missing / blank values become NaT. Any non-blank value that fails to parse
    raises, so a format surprise can never silently become NaT.
    """
    s = pd.Series(s)
    blank = s.isna() | (s.astype(str).str.strip() == "")
    parsed = pd.to_datetime(s.where(~blank), format="%b-%Y", errors="coerce")
    bad = parsed.isna() & ~blank
    if bad.any():
        raise ValueError(f"Unparseable month strings: {s[bad].unique()[:10]}")
    return parsed.dt.to_period("M")


def term_to_months(s):
    """' 36 months' -> 36 (int). Raises on anything that is not 36 or 60."""
    out = pd.Series(s).astype(str).str.extract(r"(\d+)")[0].astype(int)
    assert out.isin([36, 60]).all(), f"Unexpected term values: {sorted(out.unique())}"
    return out


def snapshot_month(last_pymnt_d):
    """SNAPSHOT_MONTH: the latest month in which a payment is observed in the data
    (max last_pymnt_d). Derived from the data, never hard-coded; Part 0 found
    2017-04 (raw files dated 2017-05-01)."""
    return to_month(last_pymnt_d).max()


POPULATIONS = ("full", "static_train", "static_test", "dynamic")


def population_ids():
    """Loan ids of each population, read from the Part 1 data copies (their `id` column).

    full: all 578,331; static_train: the 20,240 static training loans;
    static_test: the 173,500 test loans (test_0..34); dynamic: every loan in
    any of the 70 dynamic window files, deduplicated (198,740). Never pooled.
    """
    def ids_of(paths):
        return pd.concat([pd.read_csv(p, usecols=["id"])["id"] for p in paths]).drop_duplicates()
    st = ST_DATA_DIR / "static"
    dy = ST_DATA_DIR / "dynamic"
    pops = {
        "full": load_full_ids()["id"],
        "static_train": ids_of([st / STATIC_TRAIN_FILENAME]),
        "static_test": ids_of([st / f"test_{k}.csv" for k in range(N_WINDOWS)]),
        "dynamic": ids_of([dy / f"{n}.csv" for n in window_file_names()]),
    }
    expected = {"full": N_FULL, "static_train": 20_240, "static_test": 173_500, "dynamic": 198_740}
    for k, v in pops.items():
        assert len(v) == expected[k], f"{k}: {len(v)} ids, expected {expected[k]}"
    return {k: set(v.astype(np.int64)) for k, v in pops.items()}


def window_file_names():
    """Names of the 70 dynamic window files, in (window, kind) order."""
    return [f"{kind}_{k}" for k in range(N_WINDOWS) for kind in ("train", "test")]


# --------------------------------------------------------------------------
# Loaders (read-only)
# --------------------------------------------------------------------------
def load_clean_extra(extra_cols=None):
    """id + issue_d + the post-origination / extra columns from p2p_lendingclub_clean.csv.

    The clean file is the same LendingClub snapshot as the modelling pipeline
    (CONTEXT.md 13.2b). Its `loan_status` is still the string label after
    Ferreira's cell-8 relabel and filter ("Fully Paid"/"Charged Off").
    """
    cols = ["id", "issue_d"] + list(extra_cols or EXTRA_COLS) + ["last_credit_pull_d", "grade", "loan_amnt"]
    cols = list(dict.fromkeys(cols))  # de-duplicate, keep order
    df = pd.read_csv(CLEAN_FILE, usecols=cols, low_memory=False)
    df["id"] = df["id"].astype(np.int64)
    return df


def load_raw_loanstats(usecols=None):
    """Concatenates the 2007-2016 raw LoanStats files exactly as Ferreira's cell 4 reads them.

    Header is on line 2 (`skiprows=[0]`). Rows whose `id` is not an integer are
    dropped: these are the trailing "Total amount funded in policy code ..."
    footer lines and, in LoanStats3a, the separator line "Loans that do not
    meet the credit policy". The number dropped per file is returned for the log.
    """
    frames, dropped = [], {}
    for f in RAW_LOANSTATS_FILES:
        df = pd.read_csv(f, skiprows=[0], usecols=usecols, low_memory=False, dtype={"id": str})
        is_loan = df["id"].astype(str).str.strip().str.fullmatch(r"\d+")
        dropped[f.name] = df.loc[~is_loan.fillna(False), "id"].astype(str).str[:60].tolist()
        df = df[is_loan.fillna(False)].copy()
        df["id"] = df["id"].astype(np.int64)
        df["source_file"] = f.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True), dropped


def load_full_ids():
    """id, issue_d, loan_status (0/1) of the full 578,331-loan dataset, in sorted order.

    Union of the 70% and 30% intermediate partitions (the same definition of
    the `full` population as eda/run_eda.py's _load_full_dataset()).
    """
    parts = []
    for path, part in ((INTERMEDIATE_70, "train70"), (INTERMEDIATE_30, "test30")):
        p = pd.read_csv(path, usecols=["id", "issue_d", "loan_status"], low_memory=False)
        p["partition"] = part
        parts.append(p)
    full = pd.concat(parts, ignore_index=True)
    full["id"] = full["id"].astype(np.int64)
    assert len(full) == N_FULL, f"Expected {N_FULL} loans, got {len(full)}"
    return full


def recover_dynamic_ids(name):
    """Recovers id/issue_d for dynamic/data/{name}.csv by a POSITIONAL join with
    windows_with_issue_d/{name}.csv (same rows, same order, plus id/issue_d).

    Stronger than eda/run_eda.py's row-count check: every shared feature
    column is compared cell by cell, so a row-order mismatch cannot pass.
    Returns (ids_df[id, issue_d], diagnostics dict).
    """
    model = pd.read_csv(DYNAMIC_DATA_DIR / f"{name}.csv", low_memory=False)
    with_ids = pd.read_csv(WINDOWS_WITH_ISSUE_D_DIR / f"{name}.csv", low_memory=False)
    shared = [c for c in model.columns if c in with_ids.columns]
    same_rows = len(model) == len(with_ids)
    # Cell-by-cell equality of every shared column (NaN == NaN counts as equal).
    if same_rows:
        a = model[shared].reset_index(drop=True)
        b = with_ids[shared].reset_index(drop=True)
        n_diff_cells = int((~((a == b) | (a.isna() & b.isna()))).to_numpy().sum())
    else:
        n_diff_cells = -1
    diag = {
        "file": name, "rows_model_file": len(model), "rows_windows_with_issue_d": len(with_ids),
        "n_shared_cols": len(shared), "n_model_cols": model.shape[1],
        "row_count_match": same_rows, "n_differing_cells": n_diff_cells,
        "positional_match": same_rows and n_diff_cells == 0,
    }
    ids = with_ids[["id", "issue_d"]].copy()
    ids["id"] = ids["id"].astype(np.int64)
    return ids.reset_index(drop=True), diag


def recover_static_train_ids():
    """Recovers id/issue_d for the 20,240-loan static training file by an EXACT
    fingerprint match on all shared feature columns against the 70% intermediate
    file -- identical logic to eda/run_eda.py's _build_static_population().

    Row order of the static file is preserved (left merge). Raises unless
    20,240/20,240 rows match with 0 ambiguous matches.
    Returns (ids_df[id, issue_d], diagnostics dict).
    """
    static_train = pd.read_csv(STATIC_DATA_DIR / STATIC_TRAIN_FILENAME, low_memory=False)
    full_train = pd.read_csv(INTERMEDIATE_70, low_memory=False)
    shared = [c for c in static_train.columns if c in full_train.columns]
    merged = static_train.merge(full_train[shared + ["id", "issue_d"]], on=shared, how="left")
    n_matched = int(merged["id"].notna().sum())
    n_ambiguous = len(merged) - len(static_train)  # >0 means a fingerprint matched >1 loan
    diag = {
        "file": STATIC_TRAIN_FILENAME, "n_rows": len(static_train), "n_shared_cols": len(shared),
        "n_total_cols": static_train.shape[1], "n_matched": n_matched,
        "n_ambiguous_extra_rows": n_ambiguous,
        "n_unique_ids": int(merged["id"].nunique()),
    }
    if n_matched != len(static_train) or n_ambiguous != 0:
        raise RuntimeError(f"Static training fingerprint match failed: {diag}")
    ids = merged[["id", "issue_d"]].copy()
    ids["id"] = ids["id"].astype(np.int64)
    return ids.reset_index(drop=True), diag
