"""
Shared definition of non-feature columns that some data variants carry as
metadata alongside the modeling features -- currently issue_d/id, kept on
the per-loan MEV data (see
dissertation/scripts/mev_issue_d_recovery/06_merge_mevs_per_loan.py) so
eda/run_eda.py has a genuine issue_d column to read instead of
reconstructing it via a positional join every run.

Imported by both run_experiment.py (training-side X, built directly via
LoadData.splitDataFromClass()) and classifyCrossValidation.py (test-side
X, built directly from the test CSV in ClassifyCV.classify()) so the
exclusion list and drop logic live in exactly one place, not duplicated
across the two files that each build a feature matrix from a CSV that may
carry these columns.
"""

NON_FEATURE_COLS = ["issue_d", "id"]


def drop_non_feature_cols(df):
    """No-op (backward compatible) on any file that doesn't have these columns."""
    return df.drop(columns=[c for c in NON_FEATURE_COLS if c in df.columns])
