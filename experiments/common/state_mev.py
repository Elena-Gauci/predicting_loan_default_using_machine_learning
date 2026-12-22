"""
Shared state-level MEV lookup and placebo (RQ3 H3.2/H3.3, RQ4 H4.3, MLP step 4a).

One source for every design: the table written by
dissertation/scripts/state_mev/build_state_mev.py
(dissertation/data/state_mev/derived/state_mev_by_issue_month.csv, one row per
state x issue month, already publication-timed; see CONTEXT.md Section 19).

The five features (session summary 2026-12-08, Table "Final state MEV set"):
  ur_diff         {ST}UR first difference                M-1
  sthpi_yoy       {ST}STHPI year-on-year %               latest quarter with quarter end + 2 <= M
  phci_pct        {ST}PHCI % change (DC: USPHCI)          M-1
  epu_s_dlog      EPU_State{ST}, diff of log(1 + x)       M-1
  cpi_region_yoy  Census-region CPI-U year-on-year %      M-1

Placebo (decided 2026-12-08): within each issue month, ONE permutation of the 51
areas is applied to all five series together, so a loan receives all five values
of the same other state. The permutation of a month depends only on (seed, month),
not on which months a data set contains, so the resolved holdout, the dynamic
windows and the MLP get the same placebo value for the same state and month.

Every function raises on a missing state/month or a NaN value (never imputes),
and re-checks the publication timing from the source-period columns of the table.
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_MEV_CSV = REPO_ROOT / "dissertation" / "data" / "state_mev" / "derived" / "state_mev_by_issue_month.csv"

STATE_MEV_FEATURES = ["ur_diff", "sthpi_yoy", "phci_pct", "epu_s_dlog", "cpi_region_yoy"]
STATE_DUMMY_PREFIX = "addr_state_"
REFERENCE_STATE = "WY"          # the dropped addr_state level in Mizzi's one-hot encoding
PLACEBO_SEED = 935


# --------------------------------------------------------------------------
# Table
# --------------------------------------------------------------------------
def load_state_mev_table(path=None):
    """State x issue-month table, indexed by (state, issue_month Period[M]).

    Checks publication timing from the table's own source columns: the monthly
    source month and the end month of the STHPI source quarter must both be
    strictly before the issue month.
    """
    path = Path(path) if path is not None else STATE_MEV_CSV
    if not path.exists():
        raise FileNotFoundError(f"State MEV table not found: {path}. Run build_state_mev.py first.")
    t = pd.read_csv(path)
    missing = [c for c in ["state", "issue_month", "monthly_source_month", "sthpi_source_quarter"]
               + STATE_MEV_FEATURES if c not in t.columns]
    if missing:
        raise KeyError(f"State MEV table lacks columns {missing}")
    t["issue_month"] = pd.PeriodIndex(t["issue_month"], freq="M")
    check_publication_timing(t)
    if t[STATE_MEV_FEATURES].isna().any().any():
        raise ValueError("NaN in the state MEV table; refusing to impute")
    t = t.set_index(["state", "issue_month"]).sort_index()
    if not t.index.is_unique:
        raise ValueError("State MEV table has duplicate (state, issue_month) rows")
    return t


def check_publication_timing(t):
    """Raises unless every source period ends strictly before the issue month."""
    issue = pd.PeriodIndex(t["issue_month"], freq="M")
    src_m = pd.PeriodIndex(t["monthly_source_month"].astype(str), freq="M")
    src_q_end = pd.PeriodIndex(t["sthpi_source_quarter"].astype(str), freq="Q").asfreq("M", how="end")
    bad = ~(src_m < issue) | ~(src_q_end < issue)
    if bad.any():
        raise AssertionError(f"State MEV leakage guard failed: {int(bad.sum())} row(s) use a source "
                             "period that does not end strictly before the issue month.")


# --------------------------------------------------------------------------
# State of each loan
# --------------------------------------------------------------------------
def state_from_dummies(df):
    """addr_state code of every row from the addr_state_* dummies (all zero -> WY).

    Raises if a row has more than one dummy set.
    """
    cols = [c for c in df.columns if str(c).startswith(STATE_DUMMY_PREFIX)]
    if len(cols) != 50:
        raise ValueError(f"Expected 50 {STATE_DUMMY_PREFIX}* columns, found {len(cols)}")
    D = df[cols].to_numpy()
    s = D.sum(axis=1)
    if (s > 1).any():
        raise ValueError(f"{int((s > 1).sum())} row(s) have more than one state dummy set")
    codes = np.array([c[len(STATE_DUMMY_PREFIX):] for c in cols])
    out = np.where(s == 0, REFERENCE_STATE, codes[D.argmax(axis=1)])
    return out


# --------------------------------------------------------------------------
# Placebo map
# --------------------------------------------------------------------------
def placebo_donor(states, issue_month, seed=PLACEBO_SEED):
    """{state: donor state} for one issue month: one permutation of all areas.

    The generator is seeded with (seed, month ordinal), so the map for a month
    does not depend on the other months in a data set.
    """
    states = sorted(states)
    rng = np.random.default_rng([int(seed), int(pd.Period(issue_month, freq="M").ordinal)])
    return dict(zip(states, rng.permutation(states)))


# --------------------------------------------------------------------------
# Values per loan
# --------------------------------------------------------------------------
def state_mev_values(issue_month, state, table=None, placebo=False, seed=PLACEBO_SEED):
    """(n x 5) float32 state MEV values for loans with the given issue months and states.

    placebo=True: each loan gets the five values of its donor state for that month
    (joint permutation, see placebo_donor).
    Returns (array, column names). Column names are prefixed "state_" so they can
    never clash with a national MEV column.
    """
    if table is None:
        table = load_state_mev_table()
    issue_month = pd.PeriodIndex(issue_month, freq="M")
    state = np.asarray(state).astype(str)
    if len(issue_month) != len(state):
        raise ValueError("issue_month and state have different lengths")
    look_state = state.copy()
    if placebo:
        areas = table.index.get_level_values("state").unique()
        for m in pd.PeriodIndex(sorted(set(issue_month)), freq="M"):
            donor = placebo_donor(areas, m, seed)
            rows = issue_month == m
            look_state[rows] = [donor[s] for s in state[rows]]
    keys = pd.MultiIndex.from_arrays([look_state, issue_month], names=["state", "issue_month"])
    missing = keys.difference(table.index)
    if len(missing):
        raise KeyError(f"State MEV table has no row for {list(missing[:5])} "
                       f"({len(missing)} missing state-months)")
    vals = table.loc[keys, STATE_MEV_FEATURES].to_numpy(np.float32)
    if np.isnan(vals).any():
        raise ValueError("NaN state MEV values; refusing to impute")
    return vals, [f"state_{c}" for c in STATE_MEV_FEATURES]


def state_mev_long(table=None):
    """Long form (columns state, month, features) for the H2.3 state panel."""
    if table is None:
        table = load_state_mev_table()
    t = table[STATE_MEV_FEATURES].reset_index().rename(columns={"issue_month": "month"})
    return t
