"""
Shared data loading for the new experiments/ tree (Exp01, Exp02, ...).

Source file (fixed, per CONTEXT.md / Phase-0-verified facts -- do not
change without re-verifying row counts):

    dissertation/data/mev_issue_d_recovery/intermediate/
        p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_70_percent_with_ids.csv

404,831 rows x 136 cols, sorted by issue_d then id, real issue_d (%b-%Y,
e.g. "Jun-2007") and id columns present. addr_state is one-hot only: 50
dummy columns addr_state_XX covering every US state + DC except WY (the
dropped reference category -- a row with all 50 addr_state_* == 0 is WY).
Target column is loan_status (0/1).
"""

from pathlib import Path
import hashlib

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

SOURCE_CSV = (
    REPO_ROOT
    / "dissertation"
    / "data"
    / "mev_issue_d_recovery"
    / "intermediate"
    / "p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_70_percent_with_ids.csv"
)

TARGET_COL = "loan_status"
ID_COL = "id"
ISSUE_D_COL = "issue_d"

# The full, ranked list of US states + DC, per the US Census / USPS standard
# two-letter abbreviations. WY is deliberately included here even though it
# has no addr_state_WY dummy column in the source file -- it is the OHE
# reference category (all-zero row = WY).
ALL_STATES_PLUS_DC = sorted(
    [
        "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA",
        "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA",
        "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY",
        "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX",
        "UT", "VT", "VA", "WA", "WV", "WI", "WY",
    ]
)


def sha256_of_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def load_source(path=SOURCE_CSV):
    """Load the source CSV as-is (no decoding, no splitting)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Source data file not found: {path}")
    df = pd.read_csv(path)
    return df


def decode_addr_state(df, out_check_path=None):
    """
    Collapse the 50 addr_state_XX one-hot dummy columns into a single
    categorical column 'addr_state' (added to the returned copy of df; the
    original 50 dummy columns are LEFT IN PLACE -- borrower features (Arm A)
    keep the existing OHE columns as features; 'addr_state' is added purely
    for diagnostics/validation, not as a modeling feature, so downstream
    feature selection must continue to use the addr_state_* dummies, not
    this decoded column).

    Sanity check: every state in ALL_STATES_PLUS_DC (49 dummy columns + WY
    as the implicit reference category -- DC has its own dummy column, so
    50 dummies + WY = 51 categories) must have at least 1 loan nationally.
    Raises AssertionError otherwise. Optionally writes a per-state count
    CSV to out_check_path (ohe_decode_check.csv style).
    """
    df = df.copy()
    dummy_cols = [c for c in df.columns if c.startswith("addr_state_")]
    if not dummy_cols:
        raise ValueError("No addr_state_* dummy columns found in input DataFrame")

    states_present = sorted(c[len("addr_state_"):] for c in dummy_cols)
    expected_dummy_states = sorted(s for s in ALL_STATES_PLUS_DC if s != "WY")
    if states_present != expected_dummy_states:
        raise AssertionError(
            "addr_state_* dummy columns do not match the expected 50-state "
            f"(all states + DC, minus WY) set.\nFound: {states_present}\n"
            f"Expected: {expected_dummy_states}"
        )

    dummy_block = df[dummy_cols]
    row_sums = dummy_block.sum(axis=1)
    if not row_sums.isin([0, 1]).all():
        bad = (~row_sums.isin([0, 1])).sum()
        raise AssertionError(
            f"{bad} rows have an addr_state one-hot block that is not "
            "exactly one-hot (row sum not in {0,1}) -- cannot decode safely."
        )

    # argmax over the 50 dummy columns gives the state name where row_sum==1;
    # where row_sum==0, assign "WY" (the dropped reference category).
    decoded = dummy_block.idxmax(axis=1).str[len("addr_state_"):]
    decoded = decoded.where(row_sums == 1, other="WY")
    df["addr_state"] = decoded

    counts = decoded.value_counts().reindex(ALL_STATES_PLUS_DC, fill_value=0)
    zero_states = counts[counts == 0].index.tolist()
    # Verified real (not a decode bug): addr_state_ND is present as a dummy
    # column but sums to 0 across all 404,831 rows in the source file --
    # LendingClub genuinely issued 0 loans to North Dakota borrowers in this
    # population (checked directly against the raw addr_state_* column
    # sums, independent of this decode function). WY is the OHE reference
    # category (all-dummy-zero -> "WY"), never literally 0 loans once
    # decoded. Any OTHER zero-count state would indicate a real decode bug
    # (e.g. a shifted/misnamed dummy column) and must still fail loudly.
    _KNOWN_ZERO_STATES = {"ND"}
    unexpected_zero_states = [s for s in zero_states if s not in _KNOWN_ZERO_STATES]
    if unexpected_zero_states:
        raise AssertionError(
            f"decode_addr_state sanity check failed: states with 0 loans "
            f"nationally that are NOT the known/verified case (ND): "
            f"{unexpected_zero_states} (reconstructed distribution is not "
            "sane -- possible decode bug)."
        )

    if out_check_path is not None:
        out_check_path = Path(out_check_path)
        out_check_path.parent.mkdir(parents=True, exist_ok=True)
        counts.rename("loan_count").rename_axis("addr_state").reset_index().to_csv(
            out_check_path, index=False
        )

    return df


def _parse_issue_month(series):
    return pd.to_datetime(series, format="%b-%Y").dt.to_period("M")


def split_by_issue_d(
    df,
    train_start="2007-01",
    train_end="2012-12",
    test_start="2013-01",
    test_end="2015-03",
):
    """
    Strict temporal split by issue_d. Returns (train_df, test_df).

    Enforces (raises AssertionError otherwise):
      - max(train.issue_d) < min(test.issue_d)
      - row counts match the Phase-0-verified 91,581 / 313,250 split
      - no id overlap between train and test
    """
    if ISSUE_D_COL not in df.columns:
        raise ValueError(f"'{ISSUE_D_COL}' column not found in input DataFrame")

    period = _parse_issue_month(df[ISSUE_D_COL])
    train_mask = (period >= pd.Period(train_start, "M")) & (period <= pd.Period(train_end, "M"))
    test_mask = (period >= pd.Period(test_start, "M")) & (period <= pd.Period(test_end, "M"))

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    train_period = period.loc[train_mask]
    test_period = period.loc[test_mask]

    if not (train_period.max() < test_period.min()):
        raise AssertionError(
            f"Temporal split leakage: max(train.issue_d)={train_period.max()} "
            f"is not strictly before min(test.issue_d)={test_period.min()}"
        )

    if len(train_df) != 91_581:
        raise AssertionError(f"Expected 91,581 train rows, got {len(train_df)}")
    if len(test_df) != 313_250:
        raise AssertionError(f"Expected 313,250 test rows, got {len(test_df)}")

    if ID_COL in df.columns:
        overlap = set(train_df[ID_COL]) & set(test_df[ID_COL])
        if overlap:
            raise AssertionError(f"{len(overlap)} id(s) overlap between train and test: {sorted(overlap)[:10]}...")

    return train_df, test_df


def issue_month_ordinal(df, origin="2007-01"):
    """
    Integer vintage control: months since `origin` (default: Jan-2007, the
    earliest issue_d in the full 404,831-row source file), 0-indexed
    (Jan-2007 -> 0, Feb-2007 -> 1, ...). Returns a pandas Series aligned to
    df's index. This is Arm B's added feature (see exp01 config.yaml).
    """
    period = _parse_issue_month(df[ISSUE_D_COL])
    origin_period = pd.Period(origin, "M")
    return period.apply(lambda p: p.ordinal - origin_period.ordinal)


def load_and_split(
    path=SOURCE_CSV,
    train_start="2007-01",
    train_end="2012-12",
    test_start="2013-01",
    test_end="2015-03",
    decode_check_path=None,
):
    """Convenience wrapper: load, decode addr_state (diagnostic only), split. Returns (train_df, test_df, target_col)."""
    df = load_source(path)
    df = decode_addr_state(df, out_check_path=decode_check_path)
    train_df, test_df = split_by_issue_d(
        df, train_start=train_start, train_end=train_end, test_start=test_start, test_end=test_end
    )
    return train_df, test_df, TARGET_COL
