"""
National and state-level MEV (macroeconomic variable) merge for the
experiments/ tree.

National MEVs are fetched by REUSING
dynamic_and_static/LR_RF_classification_scripts/classification_scripts/
merge_mevs.py's build_monthly_mev_table() (fredapi + yfinance fetch,
transforms per CONTEXT.md Section 13.1: UNRATE diff, CPIAUCSL pct_change,
CSUSHPISA pct_change, UMCSENT pct_change, FEDFUNDS level, GDPC1 pct_change,
INDPRO pct_change, USEPUINDXM pct_change, TB3MS diff, NFCI diff, SP500/VIX/
RUSSELL2000 pct_change), rather than re-implementing the fetch/transform
logic. That module's FETCH_START/FETCH_END module-level constants are
monkeypatched before calling build_monthly_mev_table() because its default
range (2007-01 .. 2017-12) does not go far enough back for this project's
Exp01 need: the earliest issue month here is Jan-2007, and a 1-month lag
needs the Dec-2006 MEV value (which itself needs Nov-2006 to not be NaN
after diff/pct_change) -- merge_mevs.py's own callers (the 35 dynamic
windows) never need anything earlier than May-2007, so its default range
was never widened for this use case.

Lag policy: 1 month, exactly as merge_mevs.py's existing window-level
merge -- MEV value used for a loan issued in month M is the (transformed)
MEV observation for month M-1. Enforced by an explicit leakage-guard
assertion in merge_national_mevs(), not just assumed.
"""

import copy
import importlib.util
import sys
from pathlib import Path

import pandas as pd
from fredapi import Fred
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parents[2]

_MERGE_MEVS_PATH = (
    REPO_ROOT
    / "dynamic_and_static"
    / "LR_RF_classification_scripts"
    / "classification_scripts"
    / "merge_mevs.py"
)


def _load_merge_mevs_module():
    """Import merge_mevs.py by path (read-only reuse; never modified on disk)."""
    spec = importlib.util.spec_from_file_location("_reused_merge_mevs", _MERGE_MEVS_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fetch_national_mev_table(fetch_start="2006-09-01", fetch_end="2015-06-30"):
    """
    Returns a DataFrame indexed by PeriodIndex(freq='M'), one column per of
    the 13 national MEV series, transformed per merge_mevs.TRANSFORMATIONS.

    fetch_start is padded back to 2006-09 (well before the earliest need,
    Dec-2006) so the diff/pct_change transform's leading-NaN row lands
    before any month this project actually looks up. fetch_end is padded
    to 2015-06 (after the latest need, Feb-2015, the lag month for the
    latest test issue month Mar-2015).
    """
    mm = _load_merge_mevs_module()
    # Monkeypatch the module-level constants the fetch functions close over.
    mm.FETCH_START = fetch_start
    mm.FETCH_END = fetch_end
    table = mm.build_monthly_mev_table()
    return table, mm.TRANSFORMATIONS, mm.FRED_SERIES, mm.YAHOO_TICKERS


def merge_national_mevs(df, issue_d_col="issue_d", lag_months=1, fetch_start="2006-09-01", fetch_end="2015-06-30"):
    """
    Adds the 13 national MEV columns to a copy of df, one value per row,
    looked up from that row's issue month minus `lag_months`.

    Leakage guard: asserts, for every row, that the MEV source month used
    is strictly before that row's issue month (by construction with a
    positive lag_months, but checked explicitly rather than assumed).

    Raises (does not silently impute) if any required lag month is missing
    or NaN in the fetched table -- per spec, MEV data must never be
    fabricated/imputed silently.
    """
    if lag_months <= 0:
        raise ValueError("lag_months must be a positive integer (loan-relative lag)")

    mev_table, transformations, fred_series, yahoo_tickers = fetch_national_mev_table(
        fetch_start=fetch_start, fetch_end=fetch_end
    )
    mev_cols = list(mev_table.columns)

    issue_period = pd.to_datetime(df[issue_d_col], format="%b-%Y").dt.to_period("M")
    lag_period = issue_period - lag_months

    # Leakage guard -- explicit assertion, not just relied on by construction.
    if not (lag_period < issue_period).all():
        bad = (~(lag_period < issue_period)).sum()
        raise AssertionError(
            f"MEV leakage guard failed: {bad} row(s) have lag_period >= issue_period "
            "(the MEV source month must be strictly before the loan's issue month)."
        )

    missing_months = sorted(set(lag_period.unique()) - set(mev_table.index))
    if missing_months:
        raise KeyError(
            f"No fetched MEV data for lag month(s) {missing_months}. "
            "Widen fetch_start/fetch_end -- do not impute."
        )

    lookup = mev_table.reindex(lag_period.values)
    if lookup.isna().any().any():
        nan_cols = lookup.columns[lookup.isna().any()].tolist()
        raise ValueError(
            f"Fetched MEV data contains NaN for required lag months in columns {nan_cols} "
            "(this happens for the first fetched month under diff/pct_change transforms -- "
            "widen fetch_start further back). Refusing to silently impute."
        )

    lookup.index = df.index
    out = df.copy()
    for col in mev_cols:
        out[col] = lookup[col]

    return out, mev_cols


# ---------------------------------------------------------------------------
# State-level MEV scaffolding (implemented + unit-tested now as shared code;
# Exp01's run.py does not call this path -- reserved for Exp02).
# ---------------------------------------------------------------------------

STATE_UR_TRANSFORM = "diff"       # {STATE}UR: unemployment rate, same policy as national UNRATE
STATE_STHPI_TRANSFORM = "pct_change"  # {STATE}STHPI: state house price index, same policy as national CSUSHPISA

DEFAULT_HPI_EXTRA_LAG_MONTHS = 2  # config default; STHPI is quarterly, published with extra lag


def _fred_series_monthly(fred, series_id, fetch_start, fetch_end):
    s = fred.get_series(series_id, observation_start=fetch_start, observation_end=fetch_end)
    s.index = pd.to_datetime(s.index).to_period("M")
    s = s.groupby(level=0).mean()
    return s


def fetch_state_mev_table(states, fetch_start="2006-06-01", fetch_end="2017-12-31", fred_api_key=None):
    """
    Fetches {STATE}UR (monthly unemployment rate) and {STATE}STHPI
    (quarterly house price index) for each state code in `states`
    (2-letter USPS codes, DC included -- DC uses the standard {STATE}UR /
    {STATE}STHPI naming, no special-casing, per Phase 0 verification).

    Returns a dict: {state: DataFrame indexed by PeriodIndex(freq='M') with
    columns 'UR' (diff-transformed) and 'STHPI' (pct_change-transformed,
    forward-filled from its native quarterly frequency to monthly, i.e.
    every month in a quarter carries that quarter's pct_change value)}.

    Does not raise if a series is unavailable for a given state -- callers
    (Exp02) decide leakage-guard/availability policy; this function only
    fetches and transforms.
    """
    import os

    api_key = fred_api_key or os.environ.get("FRED_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("FRED_API_KEY is not set.")
    fred = Fred(api_key=api_key)

    out = {}
    for state in states:
        ur_id = f"{state}UR"
        sthpi_id = f"{state}STHPI"
        ur = _fred_series_monthly(fred, ur_id, fetch_start, fetch_end)
        sthpi = _fred_series_monthly(fred, sthpi_id, fetch_start, fetch_end)

        ur_t = ur.diff()
        sthpi_t = sthpi.pct_change()
        # STHPI is native-quarterly; asfreq+ffill onto a monthly index so every
        # month within a quarter carries that quarter's transformed value.
        sthpi_t = sthpi_t.asfreq("M").ffill()

        df = pd.DataFrame({"UR": ur_t, "STHPI": sthpi_t})
        out[state] = df

    return out


def state_mev_publish_lag_months(hpi_extra_lag_months=DEFAULT_HPI_EXTRA_LAG_MONTHS):
    """
    Publish-lag policy for state MEVs (Exp02 scaffolding):
      - {STATE}UR: monthly series, same 1-month lag as national MEVs.
      - {STATE}STHPI: quarterly series. A quarter's STHPI value is usable
        only once it would actually have been published before the loan's
        issue month: publish month = quarter-end month + hpi_extra_lag_months.
        E.g. Q1 (Jan-Mar) ends in March; with hpi_extra_lag_months=2, Q1's
        STHPI is not usable until issue month >= May (Mar + 2).
    Returns a dict {'UR': 1, 'STHPI': quarter_end_extra_lag} for callers to
    apply their own per-series lookup logic.
    """
    return {"UR": 1, "STHPI_extra_lag_months": hpi_extra_lag_months}
