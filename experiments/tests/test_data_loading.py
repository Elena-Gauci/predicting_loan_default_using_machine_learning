"""
Plain assert-based tests (pytest is not installed in the p2p-dissertation
conda env -- checked directly, ModuleNotFoundError). Run with:
    python experiments/tests/test_data_loading.py
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiments.common.data_loading import (
    load_source,
    decode_addr_state,
    split_by_issue_d,
    issue_month_ordinal,
    SOURCE_CSV,
    TARGET_COL,
    ID_COL,
)


def test_split_counts_and_ordering():
    df = load_source(SOURCE_CSV)
    assert len(df) == 404_831, f"expected 404,831 total rows, got {len(df)}"

    train_df, test_df = split_by_issue_d(df)
    assert len(train_df) == 91_581
    assert len(test_df) == 313_250
    assert len(train_df) + len(test_df) == 404_831

    train_ids = set(train_df[ID_COL])
    test_ids = set(test_df[ID_COL])
    assert train_ids.isdisjoint(test_ids), "train/test id overlap detected"

    import pandas as pd

    train_period = pd.to_datetime(train_df["issue_d"], format="%b-%Y").dt.to_period("M")
    test_period = pd.to_datetime(test_df["issue_d"], format="%b-%Y").dt.to_period("M")
    assert train_period.max() < test_period.min()

    print("test_split_counts_and_ordering: PASS")


def test_addr_state_decode_sane():
    df = load_source(SOURCE_CSV)
    decoded = decode_addr_state(df)
    assert "addr_state" in decoded.columns
    counts = decoded["addr_state"].value_counts()
    # ND is a verified real zero (LendingClub issued 0 loans there in this
    # population, confirmed directly against addr_state_ND's raw column
    # sum) -- every OTHER state must have >0 loans.
    non_nd = counts.drop(index="ND", errors="ignore")
    assert (non_nd > 0).all(), f"unexpected 0-loan state(s) after decode: {non_nd[non_nd == 0].index.tolist()}"
    assert "WY" in counts.index and counts["WY"] > 0, "WY (reference category) not reconstructed"
    # ND never appears as a decoded value (0 loans -> no row selects it), so
    # value_counts() naturally omits it: 50 distinct decoded values, not 51.
    assert len(counts) == 50, f"expected 50 distinct decoded states (51 categories minus ND, which has 0 loans), got {len(counts)}"
    print("test_addr_state_decode_sane: PASS")


def test_issue_month_ordinal():
    df = load_source(SOURCE_CSV)
    ordinal = issue_month_ordinal(df, origin="2007-01")
    # Origin is the fixed calendar month Jan-2007 (not necessarily present
    # in the data) -- the actual earliest issue_d in this source file is
    # Jun-2007 (verified separately), which is 5 months after the origin.
    assert ordinal.min() == 5, f"expected min ordinal 5 (Jun-2007 vs Jan-2007 origin), got {ordinal.min()}"
    assert (ordinal >= 0).all()
    print("test_issue_month_ordinal: PASS")


if __name__ == "__main__":
    test_split_counts_and_ordering()
    test_addr_state_decode_sane()
    test_issue_month_ordinal()
    print("ALL PASS: test_data_loading.py")
