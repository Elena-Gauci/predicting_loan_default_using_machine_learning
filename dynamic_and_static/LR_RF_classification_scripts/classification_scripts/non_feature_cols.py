"""
Shared definition of non-feature columns that some data variants carry as
metadata alongside the modeling features -- currently issue_d/id, kept on
the per-loan MEV data (see
dissertation/scripts/mev_issue_d_recovery/06_merge_mevs_per_loan.py) so
eda/run_eda.py has a genuine issue_d column to read instead of
reconstructing it via a positional join every run.

Imported by both run_experiment.py (training-side X, built directly via
LoadData.splitDataFromClass()) and classifyCrossValidation.py (test-side
X, built directly from the test CSV in ClassifyCV.classify(); both the
static and the dynamic copy) so the exclusion list and drop logic live in
exactly one place, not duplicated across the files that each build a
feature matrix from a CSV that may carry these columns.

2026-11-07 (short-term analysis, CONTEXT.md Section 17): the data copies in
`experiments/Short term analysis/data/` also carry post-origination
repayment information (last payment date, amounts repaid, recoveries, raw
loan status). These are named with the `post_` prefix and are dropped by
prefix, so any future `post_*` column is excluded automatically. They are
outcome information and must NEVER enter a feature matrix.
"""

# Exact non-feature column names.
NON_FEATURE_COLS = [
    "issue_d", "id",
    # Post-origination columns added by experiments/Short term analysis/part1_copy_merge.py
    # (listed explicitly for documentation; the prefix rule below already covers them).
    "post_last_pymnt_d", "post_last_pymnt_amnt", "post_funded_amnt", "post_total_rec_prncp",
    "post_recoveries", "post_out_prncp", "post_total_pymnt", "post_raw_loan_status",
]

# Any column starting with one of these prefixes is a non-feature column.
NON_FEATURE_PREFIXES = ("post_",)


def is_non_feature_col(col):
    """True if `col` must never be used as a model feature."""
    return col in NON_FEATURE_COLS or str(col).startswith(NON_FEATURE_PREFIXES)


def drop_non_feature_cols(df):
    """No-op (backward compatible) on any file that doesn't have these columns."""
    return df.drop(columns=[c for c in df.columns if is_non_feature_col(c)])
