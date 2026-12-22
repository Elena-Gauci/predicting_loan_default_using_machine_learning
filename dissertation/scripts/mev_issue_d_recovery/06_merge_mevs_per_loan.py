"""
TIMING UPDATE (2026-12-08): default is publication timing. Each loan takes the
national MEV row of its own issue month from the publication-timed table
(merge_mevs.load_mev_by_issue_month: CSUSHPISA M-2, GDPC1 latest published quarter,
the other eleven M-1). Output: data_mev_per_loan_pub/ (the October 2026 inputs in
data_mev_per_loan/ are not touched). --timing lag reproduces the old 1-month rule.
After running, copy the output folder to
dynamic_and_static/LR_RF_classification_scripts/classification_scripts/dynamic/
(the same step as for data_mev_per_loan/).

True per-loan MEV merge, using the recovered issue_d from
windows_with_issue_d/train_N.csv|test_N.csv (validated 70/70 exact match
against the existing dynamic/data/ files -- see 05_validate_against_existing.py).

Unlike merge_mevs.py's window-level blend (loan-count-weighted average
across whichever calendar months a window happens to contain), every loan
here gets its OWN lagged MEV value based on its OWN issue_d -- no blending,
no window-level approximation. Same 1-month lag policy, same leakage guard,
same MEV series and TRANSFORMATIONS as merge_mevs.py (imported from it
directly, not duplicated), so results are comparable apples-to-apples
against the window-blended run already in dynamic/data_mev/.

Output goes to dissertation/data/mev_issue_d_recovery/data_mev_per_loan/,
NOT dynamic/data_mev/ -- the window-blending approach's output stays
untouched, as instructed.

CHANGE (2026-09-06): issue_d and id are now RETAINED in the output CSVs as
non-feature columns (previously dropped) -- eda/run_eda.py needs a genuine
issue_d column on this data instead of reconstructing it via a positional
join against windows_with_issue_d/ every run. run_experiment.py's dynamic
path now drops both columns from X right after loading, so training is
unaffected. NOT YET HANDLED: classifyCrossValidation.py's ClassifyCV.classify()
(Bernard-original, shared code) reads the test CSV directly and only drops
the class column -- if this script's OUTPUT is regenerated and then used by
run_experiment.py, issue_d/id would leak into the test-side feature matrix
unless that file is also patched. Flagged, not fixed, pending approval.
"""

import sys
from pathlib import Path

import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
_WINDOWS_DIR = _SCRIPT_DIR.parents[1] / "data" / "mev_issue_d_recovery" / "windows_with_issue_d"
_OUT_ROOT = _SCRIPT_DIR.parents[1] / "data" / "mev_issue_d_recovery"
OUT_DIR_BY_TIMING = {"publication": "data_mev_per_loan_pub", "lag": "data_mev_per_loan"}

_CLASSIFICATION_SCRIPTS_DIR = (
    _SCRIPT_DIR.parents[2]
    / "dynamic_and_static" / "LR_RF_classification_scripts" / "classification_scripts"
)
sys.path.insert(0, str(_CLASSIFICATION_SCRIPTS_DIR))
from merge_mevs import (build_monthly_mev_table, load_mev_by_issue_month,  # noqa: E402
                        mev_values_for_issue_months)


def _add_per_loan_mevs_publication(df, mev_by_issue_month):
    """Each loan gets the publication-timed row of its own issue month (no blending).
    The leakage guard is checked inside load_mev_by_issue_month from the stored source periods."""
    issue_month = pd.PeriodIndex(pd.to_datetime(df["issue_d"], format="%b-%Y"), freq="M")
    mev_values = mev_values_for_issue_months(issue_month, mev_by_issue_month)
    mev_values.index = df.index
    return pd.concat([df, mev_values], axis=1)


def _add_per_loan_mevs(df, mev_monthly):
    """Pre-2026-12-08 rule: every series at issue month - 1 (kept for --timing lag)."""
    issue_month = pd.PeriodIndex(pd.to_datetime(df["issue_d"], format="%b-%Y"), freq="M")
    lag_month = issue_month - 1

    # Leakage guard: every loan's MEV source month must be strictly before its issue month.
    assert (lag_month < issue_month).all(), "Leakage guard failed: lag_month not before issue_month"

    missing = ~lag_month.isin(mev_monthly.index)
    if missing.any():
        bad_months = sorted(set(lag_month[missing].astype(str)))
        raise KeyError(f"No MEV data for lag months {bad_months} -- widen FETCH_START/FETCH_END in merge_mevs.py")

    if mev_monthly.loc[lag_month].isna().any(axis=None):
        raise ValueError("MEV data for some required lag month is NaN (first fetched month under diff/pct_change)")

    mev_values = mev_monthly.loc[lag_month].reset_index(drop=True)
    mev_values.index = df.index
    return pd.concat([df, mev_values], axis=1)


def main(timing="publication"):
    out_dir = _OUT_ROOT / OUT_DIR_BY_TIMING[timing]
    out_dir.mkdir(parents=True, exist_ok=True)

    if timing == "publication":
        print("Reading the publication-timed national MEV table (cached, no network)...")
        table = load_mev_by_issue_month("transformed")
        add = lambda df: _add_per_loan_mevs_publication(df, table)  # noqa: E731
        mev_cols = list(table.columns)
    else:
        print("Building transformed monthly MEV table (FRED + Yahoo fetch)...")
        mev_monthly = build_monthly_mev_table()
        add = lambda df: _add_per_loan_mevs(df, mev_monthly)  # noqa: E731
        mev_cols = list(mev_monthly.columns)
    print(f"{len(mev_cols)} MEV series, output -> {out_dir}")

    for window_idx in range(35):
        for kind in ("train", "test"):
            name = f"{kind}_{window_idx}"
            df = pd.read_csv(_WINDOWS_DIR / f"{name}.csv", low_memory=False)
            df = add(df)
            # issue_d/id are KEPT (non-feature columns) -- see module docstring.
            df.to_csv(out_dir / f"{name}.csv", index=False)

        print(f"[window {window_idx}] wrote train_{window_idx}.csv, test_{window_idx}.csv "
              f"with {len(mev_cols)} per-loan MEV columns")

    info = pd.read_csv(_WINDOWS_DIR / "info.csv")[["train_names", "test_names"]]
    info.to_csv(out_dir / "info.csv", index=False)
    info.to_csv(out_dir / "sampling_info.csv", index=False)

    print(f"\nDone. Per-loan MEV-augmented data written to {out_dir}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Per-loan national MEV merge for the 35 dynamic windows.")
    ap.add_argument("--timing", choices=list(OUT_DIR_BY_TIMING), default="publication")
    main(ap.parse_args().timing)
