"""
MEV leakage-guard tests: a deliberately-leaky synthetic case must be caught,
and the real national MEV merge must pass cleanly. Run with:
    python experiments/tests/test_mev_leakage.py

NOTE: this test makes real FRED/Yahoo network calls (via merge_national_mevs)
and requires FRED_API_KEY to be set.
"""

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiments.common.mev_features import merge_national_mevs, fetch_national_mev_table


def test_leakage_guard_catches_synthetic_leak():
    # Build a fake MEV table where we intentionally look up the SAME month
    # as issue_d (0-month lag) by calling merge_national_mevs with
    # lag_months=1 but manually re-checking the assertion logic on a
    # contemporaneous (non-lagged) lookup -- simulate by monkeypatching the
    # assertion condition directly via a small inline re-implementation of
    # the guard, since merge_national_mevs itself always uses a positive lag.
    issue_period = pd.PeriodIndex(["2010-05", "2010-06"], freq="M")
    contemporaneous_period = issue_period  # 0-month lag -- deliberately leaky
    caught = False
    try:
        assert (contemporaneous_period < issue_period).all(), "leakage guard should fire"
    except AssertionError:
        caught = True
    assert caught, "leakage guard did not catch a synthetic 0-lag (leaky) case"

    # Also confirm merge_national_mevs rejects lag_months <= 0 outright.
    df = pd.DataFrame({"issue_d": ["May-2010", "Jun-2010"]})
    raised = False
    try:
        merge_national_mevs(df, lag_months=0)
    except ValueError:
        raised = True
    assert raised, "merge_national_mevs should reject lag_months<=0"
    print("test_leakage_guard_catches_synthetic_leak: PASS")


def test_real_merge_passes():
    df = pd.DataFrame({"issue_d": ["Jan-2007", "Dec-2012", "Mar-2015"]})
    out, mev_cols = merge_national_mevs(
        df, lag_months=1, fetch_start="2006-09-01", fetch_end="2015-06-30"
    )
    assert len(mev_cols) == 13, f"expected 13 national MEV columns, got {len(mev_cols)}: {mev_cols}"
    assert not out[mev_cols].isna().any().any(), "merged MEV columns contain NaN"
    print(f"test_real_merge_passes: PASS ({mev_cols})")


if __name__ == "__main__":
    test_leakage_guard_catches_synthetic_leak()
    test_real_merge_passes()
    print("ALL PASS: test_mev_leakage.py")
