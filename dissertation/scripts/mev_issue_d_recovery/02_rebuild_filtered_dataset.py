"""
Rebuilds Ferreira et al.'s p2p_lendingclub_filtered.csv from
p2p_lendingclub_clean.csv (extracted from Ferreira's repo archive,
resampling-p2p-lending/data_preparation/dataset_subparts.*), reproducing
dataset_aggregator.ipynb's cells 8, 10, 12, 16, 18, 20, 22 verbatim --
EXCEPT 'id' and 'issue_d' are kept all the way through instead of being
dropped at the featuresToKeep step (cell 10). This is the one deliberate
change; everything else matches the notebook.

WHY p2p_lendingclub_clean.csv, NOT p2p_lendingclub.csv/p2p_lendingclub_filtered.csv
---------------------------------------------------------------------------
The archive also ships p2p_lendingclub.csv and p2p_lendingclub_filtered.csv
(587,134 rows each) -- these do NOT match. p2p_lendingclub_clean.csv has
578,331 rows, split into 461,007 Fully Paid / 117,324 Charged Off, which
sums to exactly 578,331 -- matching CONTEXT.md's stated Bernard total
(404,831 train + 173,500 test = 578,331) exactly. The 587,134-row files are
from a different/later run of the notebook (confirmed: they lack the 17
joint-application / sec_app_* columns entirely, meaning an older LendingClub
raw-file schema was used for clean.csv's run -- consistent with Bernard's
paper predating the newer joint-application fields). clean.csv corresponds
to notebook state right after cell 8 (concatenation + Fully Paid/Charged
Off filter), BEFORE cell 10's featuresToKeep column selection -- still has
'id', 'issue_d', and all raw LendingClub columns, loan_status still as the
string "Fully Paid"/"Charged Off" (not yet the 0/1 cell-8 mapping, so that
mapping is reapplied here).

MISSING COLUMNS
---------------------------------------------------------------------------
17 of the notebook's featuresToKeep columns (all *_joint and sec_app_*
fields) do not exist in clean.csv's schema at all -- these fields were
added to LendingClub's data dictionary after Bernard's data vintage. Feature
selection below silently drops only the featuresToKeep entries not present,
which matches what train_0.csv already has (no sec_app_*/*_joint columns).
"""

from pathlib import Path

import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
_RAW_DIR = _SCRIPT_DIR.parents[1] / "data" / "mev_issue_d_recovery" / "raw" / "extracted"
_OUT_DIR = _SCRIPT_DIR.parents[1] / "data" / "mev_issue_d_recovery" / "intermediate"

# Verbatim from dataset_aggregator.ipynb cell 10.
FEATURES_TO_KEEP = [
    "acc_open_past_24mths", "addr_state", "annual_inc",
    "annual_inc_joint", "application_type", "avg_cur_bal",
    "bc_open_to_buy", "bc_util", "chargeoff_within_12_mths",
    "collections_12_mths_ex_med", "delinq_2yrs", "delinq_amnt",
    "dti", "dti_joint", "earliest_cr_line", "emp_length",
    "fico_range_high", "fico_range_low", "grade", "home_ownership",
    "initial_list_status", "inq_last_6mths", "installment",
    "int_rate", "loan_amnt", "mths_since_last_delinq",
    "mths_since_last_major_derog", "mths_since_last_record",
    "num_accts_ever_120_pd", "open_acc", "pub_rec",
    "pub_rec_bankruptcies", "revol_bal", "revol_bal_joint",
    "revol_util", "sec_app_chargeoff_within_12_mths",
    "sec_app_collections_12_mths_ex_med", "sec_app_earliest_cr_line",
    "sec_app_fico_range_high", "sec_app_fico_range_low",
    "sec_app_inq_last_6mths", "sec_app_mort_acc",
    "sec_app_mths_since_last_major_derog",
    "sec_app_num_rev_accts", "sec_app_open_acc",
    "sec_app_open_il_6m", "sec_app_revol_util",
    "sub_grade", "tax_liens", "term", "tot_hi_cred_lim",
    "total_acc", "total_bal_ex_mort", "total_bc_limit",
    "total_il_high_credit_limit", "total_rev_hi_lim",
    "verification_status", "loan_status",
]

# Verbatim from cell 12.
CATEGORICAL_FEATURES = [
    "grade", "sub_grade", "emp_length", "home_ownership",
    "verification_status", "addr_state", "initial_list_status",
    "application_type",
]
NUMERIC_TO_CLEAN = ["term", "revol_util", "int_rate"]
DATE_COLUMNS = ["earliest_cr_line"]  # issue_d deliberately excluded -- kept raw, see module docstring

TRACKING_COLS = ["id", "issue_d"]


def convert_to_numeric(df, columns):
    """Verbatim from cell 12's convertToNumeric."""
    for f in columns:
        df[f] = df[f].replace(regex=True, to_replace=r"[^\d.]+", value=r"")
        df[f] = pd.to_numeric(df[f], errors="coerce")


def one_hot_encode(df, columns):
    """Verbatim from cell 12's oneHotEncoding (drops the last dummy category)."""
    new_dummies = []
    for feature in columns:
        dummies = pd.get_dummies(df[feature], prefix=feature, prefix_sep="_")
        new_dummies.extend(dummies.columns.values)
        df = df.drop(feature, axis=1)
        dummies = dummies.drop(dummies.columns[len(dummies.columns) - 1], axis=1)
        df = df.join(dummies)
    return df, new_dummies


def separate_dates(df, columns):
    """Verbatim from cell 12's separateDates -- drops the original column."""
    for f in columns:
        parsed = pd.to_datetime(df[f], format="%b-%Y")
        year = parsed.apply(lambda x: x.strftime("%Y") if not pd.isnull(x) else "")
        month = parsed.apply(lambda x: x.strftime("%m") if not pd.isnull(x) else "")
        df = df.drop(f, axis=1)
        df[f + "_month"] = pd.to_numeric(month)
        df[f + "_year"] = pd.to_numeric(year)
    return df


def main():
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading p2p_lendingclub_clean.csv...")
    df = pd.read_csv(_RAW_DIR / "p2p_lendingclub_clean.csv", low_memory=False)
    if df.columns[0] == "" or df.columns[0].startswith("Unnamed"):
        df = df.drop(columns=[df.columns[0]])
    print(f"Loaded: {df.shape}")

    # Cell 8's loan_status binarization -- clean.csv is pre-binarization (still string).
    assert set(df["loan_status"].unique()) == {"Fully Paid", "Charged Off"}, (
        "Expected clean.csv to be pre-filtered to Fully Paid/Charged Off only"
    )
    df["loan_status"] = df["loan_status"].replace("Charged Off", 1)
    df["loan_status"] = df["loan_status"].replace("Fully Paid", 0)
    df["loan_status"] = pd.to_numeric(df["loan_status"], errors="coerce")

    # Cell 10: featuresToKeep, extended with id/issue_d (see module docstring
    # for why some featuresToKeep entries are silently skipped).
    available_features = [f for f in FEATURES_TO_KEEP if f in df.columns]
    missing_features = [f for f in FEATURES_TO_KEEP if f not in df.columns]
    print(f"featuresToKeep available: {len(available_features)}/{len(FEATURES_TO_KEEP)}")
    print(f"Missing (schema doesn't have them, skipped): {missing_features}")

    keep_cols = available_features + TRACKING_COLS
    df = df[keep_cols]

    # Cell 12.
    print("Cleaning up numeric data...")
    convert_to_numeric(df, [c for c in NUMERIC_TO_CLEAN if c in df.columns])

    print("Applying one-hot encoding...")
    df, new_dummies = one_hot_encode(df, [c for c in CATEGORICAL_FEATURES if c in df.columns])

    print("Cleaning up date data (earliest_cr_line only -- issue_d kept raw)...")
    df = separate_dates(df, [c for c in DATE_COLUMNS if c in df.columns])

    print(f"Shape after cell 12: {df.shape}")

    # Save intermediate mirror of cell 14's p2p_lendingclub.csv, with ids kept.
    df.to_csv(_OUT_DIR / "p2p_lendingclub_with_ids.csv", index=False)

    # Cell 16: drop rows with too many missing values -- protect TRACKING_COLS
    # from counting toward a row's missingness the same way the notebook
    # would have (they weren't present in the notebook's df at this step).
    check_cols = [c for c in df.columns if c not in TRACKING_COLS]
    before = df.shape[0]
    df = df.dropna(thresh=0.5 * len(check_cols), subset=check_cols, axis=0)
    print(f"Cell 16 (row missingness): {before} -> {df.shape[0]} rows")

    # Cell 18: drop columns with too many missing values -- never drop TRACKING_COLS.
    before_cols = set(df.columns)
    droppable = df.drop(columns=TRACKING_COLS)
    droppable = droppable.dropna(thresh=0.5 * df.shape[0], axis=1)
    df = droppable.join(df[TRACKING_COLS])
    print(f"Cell 18 (col missingness): {len(before_cols)} -> {df.shape[1]} cols; "
          f"dropped {sorted(before_cols - set(df.columns))}")

    # Cell 20: low-variability removal -- never drop TRACKING_COLS, loan_status, or dummies.
    protected = set(TRACKING_COLS) | {"loan_status"} | set(new_dummies)
    to_remove = []
    for attribute in df.columns:
        if attribute in protected:
            continue
        counts = df[attribute].value_counts()
        variability = 1.0 - (float(counts.max()) / counts.sum())
        if variability < 0.25:
            to_remove.append(attribute)
    print(f"Cell 20 (low variability, dropped): {to_remove}")
    df = df.drop(columns=to_remove)

    # Cell 22: median/mode imputation -- never touches TRACKING_COLS (they have no NaNs).
    print("Imputing missing values...")
    for f in df.columns:
        if f in TRACKING_COLS:
            continue
        if df[f].dtype == np.float64 or df[f].dtype == np.int64:
            df[f] = df[f].fillna(df[f].median())
        else:
            df[f] = df[f].fillna(df[f].value_counts().index[0])

    print(f"Final shape: {df.shape}")
    assert df[TRACKING_COLS].isna().sum().sum() == 0, "id/issue_d should never have NaNs"

    out_path = _OUT_DIR / "p2p_lendingclub_filtered_with_ids.csv"
    df.to_csv(out_path, index=False)
    print(f"\nDone. Wrote {out_path} ({df.shape[0]} rows x {df.shape[1]} cols)")


if __name__ == "__main__":
    main()
