"""
TIMING UPDATE (2026-12-08): the default is now publication timing -- each series is
taken from the latest period published by the issue month (CSUSHPISA M-2, GDPC1 latest
published quarter, the other eleven M-1), read from the cached table built by
dissertation/scripts/national_mev/build_national_mev_by_issue_month.py. Output goes to
dynamic/data_mev_pub/. The 1-month rule described below is kept as --timing lag
(writes dynamic/data_mev/, the October 2026 inputs). See load_mev_by_issue_month().

Isolated MEV (macroeconomic variable) preprocessing step for the DYNAMIC
LR/RF pipeline only (see CONTEXT.md Phase 2 kickoff notes -- static mode is
out of scope until an issue_d distribution exists for the static training
block).

WHY THIS EXISTS / WHY IT'S WINDOW-LEVEL, NOT LOAN-LEVEL
---------------------------------------------------------------------------
Per-loan issue_d does not survive anywhere in this repo past the initial
data-prep stage -- train_N.csv / test_N.csv are already OHE-encoded with no
issue_d or id column, and the intermediate file that had them
(./runs/split_70_30/.../p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_*.csv)
was never committed (same missing-artifact pattern as Fix 3 in CONTEXT.md
Section 7). What DOES survive is a window-level issue-month distribution,
computed at some earlier point and left in
dynamic_and_static/ANN_classification_scripts/p2p-mlp-handoff/p2p-mlp-handoff/data/
as {train,test}_issue_d_window_freq.csv -- a crosstab of
(calendar month) x (window index) -> loan count.

So each window's MEV value is a loan-count-weighted blend across whichever
calendar months that window actually contains, with a 1-month lag applied
to EACH contributing month before blending (never to the blended result):

    window_mev = sum(count(month=m) / total(window) * mev_value(m - 1) for m in months_in_window)

All loans within a window share the same MEV values -- this is a window-
level approximation, not per-loan precision. Documented as a limitation.

DATA LEAKAGE GUARD
---------------------------------------------------------------------------
For every (window, contributing month) pair, this script asserts the MEV
source month used is strictly earlier than that contributing month. Since
we always look up month-1, this holds by construction, but the check is
explicit rather than assumed, per the original brief.

SERIES COVERAGE (updated 2026-08-30 after MEV list reconciliation)
---------------------------------------------------------------------------
INDPRO (Industrial Production Index), USEPUINDXM (US Economic Policy
Uncertainty, monthly), TB3MS (3-Month Treasury Bill secondary market rate),
and NFCI (Chicago Fed National Financial Conditions Index, weekly --
averaged to monthly) were added to FRED_SERIES to cover MEVs cited in
Baumohl et al. (2024) and Croux et al. (2020) that earlier project notes
flagged as missing (see MEV list.xlsx). NFCI is the "credit conditions"
series and TB3MS is the "short-term/Treasury bill rate" series from that
list -- both are judgment calls (the literature names the concept, not a
specific ticker), documented here rather than decided silently.

TRANSFORMATIONS (added 2026-08-30, per eda_mevs.py ADF results)
---------------------------------------------------------------------------
Raw levels of most series are non-stationary (ADF fails to reject the unit
root at 5% for 8/9 original series -- see
results/eda_mev/adf_stationarity_results.csv). TRANSFORMATIONS below picks
per-series policy ("level" / "diff" / "pct_change") based on (a) which
transform actually achieves stationarity in eda_mevs.py's transformed-ADF
pass and (b) which transform the cited literature specifies for that
concept (e.g. Croux et al. (2020) specify Russell 2000 *returns*, not the
level). UNRATE, CSUSHPISA, and INDPRO remain non-stationary even after
the chosen transform (diff/pct_change beats the raw level's p-value but
doesn't cross 0.05) -- documented as a residual limitation, not hidden.
Rate-type series (UNRATE, TB3MS) use "diff" (point change) rather than
"pct_change" because a percentage change of a rate that approaches zero
(e.g. TB3MS near-ZIRP) is unstable/undefined. NFCI is already a
standardized, sign-changing index for the same reason. FEDFUNDS and VIX/
NFCI-adjacent series that were already stationary, or where the
literature treats the series as a level, keep "level".
"""

import os
from pathlib import Path

import pandas as pd
# fredapi / yfinance are imported inside the two live-fetch functions only, so
# scripts that read the cached, publication-timed tables need neither package.

_SCRIPT_DIR = Path(__file__).resolve().parent
_DYNAMIC_DIR = _SCRIPT_DIR / "dynamic"
_FREQ_TABLE_DIR = (
    _SCRIPT_DIR.parents[1]
    / "ANN_classification_scripts"
    / "p2p-mlp-handoff"
    / "p2p-mlp-handoff"
    / "data"
)

FRED_SERIES = [
    "UNRATE", "CPIAUCSL", "CSUSHPISA", "UMCSENT", "FEDFUNDS", "GDPC1",
    "INDPRO", "USEPUINDXM", "TB3MS", "NFCI",
]
YAHOO_TICKERS = {"^GSPC": "SP500", "^VIX": "VIX", "^RUT": "RUSSELL2000"}

TRANSFORMATIONS = {
    "UNRATE": "diff",
    "CPIAUCSL": "pct_change",
    "CSUSHPISA": "pct_change",
    "UMCSENT": "pct_change",
    "FEDFUNDS": "level",
    "GDPC1": "pct_change",
    "INDPRO": "pct_change",
    "USEPUINDXM": "pct_change",
    "TB3MS": "diff",
    "NFCI": "diff",
    "SP500": "pct_change",
    "VIX": "pct_change",
    "RUSSELL2000": "pct_change",
}

# Wide enough to cover every window's 1-month-lagged lookup with margin, and
# to absorb the leading NaN that diff/pct_change introduces on the first
# fetched month (2007-01) -- the earliest issue month across train/test is
# Jun-2007, so the earliest MEV lookup needed is May-2007, never Jan-2007.
FETCH_START = "2007-01-01"
FETCH_END = "2017-12-31"


def _fetch_fred_monthly():
    api_key = os.environ.get("FRED_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "FRED_API_KEY is not set. Get a free key from fred.stlouisfed.org "
            "and set it before running this script, e.g.:\n"
            '  $env:FRED_API_KEY = "your-key-here"'
        )
    from fredapi import Fred
    fred = Fred(api_key=api_key)

    series = {}
    for series_id in FRED_SERIES:
        s = fred.get_series(series_id, observation_start=FETCH_START, observation_end=FETCH_END)
        s.index = pd.to_datetime(s.index).to_period("M")
        # Native frequency varies (monthly/quarterly/weekly) -- averaging
        # observations that fall in the same month handles all three
        # uniformly (a single monthly observation's "mean" is just itself).
        s = s.groupby(level=0).mean()
        series[series_id] = s

    df = pd.DataFrame(series)
    # Forward-fill months with no native observation (e.g. GDPC1's quarterly gaps).
    df = df.asfreq("M").ffill()
    return df


def _fetch_yahoo_monthly():
    import yfinance as yf
    series = {}
    for ticker, col_name in YAHOO_TICKERS.items():
        hist = yf.download(ticker, start=FETCH_START, end=FETCH_END, progress=False, auto_adjust=True)
        # "M" not "ME" -- this environment pins pandas 2.0.3 (see CONTEXT.md),
        # and the "ME" alias requires pandas >= 2.2.
        monthly = hist["Close"].resample("M").mean()
        monthly.index = monthly.index.to_period("M")
        series[col_name] = monthly.squeeze()

    df = pd.DataFrame(series)
    return df


def _apply_transformations(mev_monthly):
    """Per-series level/diff/pct_change per TRANSFORMATIONS -- see module docstring."""
    out = pd.DataFrame(index=mev_monthly.index)
    for col in mev_monthly.columns:
        policy = TRANSFORMATIONS.get(col, "level")
        if policy == "level":
            out[col] = mev_monthly[col]
        elif policy == "diff":
            out[col] = mev_monthly[col].diff()
        elif policy == "pct_change":
            out[col] = mev_monthly[col].pct_change()
        else:
            raise ValueError(f"Unknown transformation policy '{policy}' for series '{col}'")
    return out


def build_raw_monthly_mev_table():
    """One row per calendar month, one column per MEV series, raw FRED/Yahoo units (no transform)."""
    fred_df = _fetch_fred_monthly()
    yahoo_df = _fetch_yahoo_monthly()
    return fred_df.join(yahoo_df, how="outer").sort_index()


def build_monthly_mev_table():
    """Same as build_raw_monthly_mev_table(), transformed per TRANSFORMATIONS."""
    return _apply_transformations(build_raw_monthly_mev_table())


# ---------------------------------------------------------------------------
# Publication-timed national MEVs (default timing since 2026-12-08)
# ---------------------------------------------------------------------------
# The original rule above (every series at issue month - 1) let two series reach
# a loan before they were published: CSUSHPISA (released about two months after
# its reference month) and GDPC1 (quarterly; dated at the quarter's first month
# and forward-filled, so a February loan received the current quarter's growth,
# published only at the end of April). The publication-timed tables below take
# each series from the latest period already published by the issue month
# (CSUSHPISA M-2, GDPC1 latest published quarter, the other eleven M-1). They are
# built from the cached raw table by
#   dissertation/scripts/national_mev/build_national_mev_by_issue_month.py
# and read here, so the dynamic merges, the EDA and the resolved holdout all use
# exactly the same values and the same rule.

_REPO_ROOT = _SCRIPT_DIR.parents[2]
_NATIONAL_MEV_DIR = _REPO_ROOT / "dissertation" / "data" / "national_mev"
PUBLICATION_TABLE = _NATIONAL_MEV_DIR / "derived" / "national_mev_by_issue_month.csv"
PUBLICATION_RAW_TABLE = _NATIONAL_MEV_DIR / "derived" / "national_mev_raw_by_issue_month.csv"
GDPC1_QUARTERLY_CACHE = _NATIONAL_MEV_DIR / "raw" / "fred" / "GDPC1.csv"
MONTHLY_RAW_CACHE = (_REPO_ROOT / "experiments" / "Short term analysis" / "data" / "derived"
                     / "mev_raw_monthly.csv")
SERIES = list(TRANSFORMATIONS)          # the 13 series, in the order used everywhere
QUARTERLY_SERIES = {"GDPC1"}


def load_mev_by_issue_month(kind="transformed"):
    """The 13 national MEVs indexed by ISSUE month (PeriodIndex 'M').

    kind "transformed": the model inputs (TRANSFORMATIONS, GDPC1 as quarter-on-quarter growth);
    kind "raw": raw levels from the same source periods.
    The leakage guard is re-checked from the stored source periods (src_<SERIES>): every source
    period must end strictly before the issue month.
    """
    path = PUBLICATION_TABLE if kind == "transformed" else PUBLICATION_RAW_TABLE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing -- run "
                                "dissertation/scripts/national_mev/build_national_mev_by_issue_month.py first")
    t = pd.read_csv(path)
    t["issue_month"] = pd.PeriodIndex(t["issue_month"], freq="M")
    t = t.set_index("issue_month")
    for s in SERIES:
        src = t[f"src_{s}"].astype(str)
        if s in QUARTERLY_SERIES:
            end = pd.PeriodIndex(src, freq="Q").asfreq("M", how="end")
        else:
            end = pd.PeriodIndex(src, freq="M")
        if not (end < t.index).all():
            raise AssertionError(f"Leakage guard failed in {path.name}: {s} uses a period that does not "
                                 "end before the issue month")
    return t[SERIES]


def mev_values_for_issue_months(issue_month, table):
    """One row of `table` (from load_mev_by_issue_month) per issue month, in the given order.
    Raises on a missing issue month or NaN (never imputes)."""
    issue_month = pd.PeriodIndex(issue_month, freq="M")
    missing = pd.PeriodIndex(sorted(set(issue_month)), freq="M").difference(table.index)
    if len(missing):
        raise KeyError(f"No national MEV row for issue month(s) {[str(m) for m in missing[:5]]} -- "
                       "widen --start-issue/--end-issue in build_national_mev_by_issue_month.py")
    vals = table.loc[issue_month].reset_index(drop=True)
    if vals.isna().any(axis=None):
        raise ValueError("NaN national MEV values for some issue months; refusing to impute")
    return vals


def load_gdpc1_quarterly():
    """GDPC1 at its native quarterly frequency: (level, quarter-on-quarter growth), PeriodIndex 'Q'."""
    if not GDPC1_QUARTERLY_CACHE.exists():
        raise FileNotFoundError(f"{GDPC1_QUARTERLY_CACHE} is missing -- run "
                                "build_national_mev_by_issue_month.py first (it downloads GDPC1)")
    d = pd.read_csv(GDPC1_QUARTERLY_CACHE, parse_dates=["date"])
    s = d.set_index("date")["value"].astype(float).dropna()
    s.index = pd.DatetimeIndex(s.index).to_period("Q")
    s = s.sort_index()
    return s, s.pct_change()


def load_cached_monthly_mev_tables():
    """(raw, transformed) monthly tables of the 13 series, from the cached raw table the models use
    (no network). For describing the series themselves (EDA Part 2), not for joining to loans.

    GDPC1 is quarterly: every month carries its own reference quarter's level (raw) and
    quarter-on-quarter growth (transformed). The older monthly table took pct_change after a
    forward fill, which put the quarter's whole growth into its first month and 0 into the
    other two. Stationarity and autocorrelation tests for GDPC1 must still use
    load_gdpc1_quarterly() (one observation per quarter).
    """
    raw = pd.read_csv(MONTHLY_RAW_CACHE)
    raw = raw.rename(columns={raw.columns[0]: "month"})
    raw["month"] = pd.PeriodIndex(raw["month"], freq="M")
    raw = raw.set_index("month")[SERIES]
    transformed = _apply_transformations(raw)
    level_q, growth_q = load_gdpc1_quarterly()
    quarter = raw.index.asfreq("Q")
    raw["GDPC1"] = level_q.reindex(quarter).values
    transformed["GDPC1"] = growth_q.reindex(quarter).values
    return raw, transformed


def _weighted_window_mevs(freq_table_path, mev_monthly=None, mev_by_issue_month=None):
    """
    freq_table_path: {train,test}_issue_d_window_freq.csv
      columns: issue_d_orig, issue_d_month, issue_d_year, window_0 .. window_34
      each window_N column holds loan counts per issue month (NaN if none)

    Returns a DataFrame indexed by window number, one column per MEV series,
    holding the loan-count-weighted blend for that window.

    Pass exactly one of:
      mev_by_issue_month -- publication-timed table (load_mev_by_issue_month): each
                            contributing issue month takes its own row (default timing);
      mev_monthly        -- the pre-2026-12-08 rule: each contributing month m takes the
                            transformed value of month m - 1.
    """
    if (mev_monthly is None) == (mev_by_issue_month is None):
        raise ValueError("pass exactly one of mev_monthly / mev_by_issue_month")
    freq = pd.read_csv(freq_table_path)
    freq["period"] = pd.PeriodIndex(
        pd.to_datetime(freq["issue_d_year"].astype(int).astype(str) + "-"
                       + freq["issue_d_month"].astype(int).astype(str), format="%Y-%m"),
        freq="M",
    )

    window_cols = [c for c in freq.columns if c.startswith("window_")]
    rows = {}
    for wc in window_cols:
        window_idx = int(wc.split("_")[1])
        sub = freq[["period", wc]].dropna(subset=[wc])
        if sub.empty:
            continue
        total = sub[wc].sum()
        if mev_by_issue_month is not None:
            # Publication timing: the table is already keyed by issue month and its
            # source periods were checked when it was loaded.
            vals = mev_values_for_issue_months(sub["period"], mev_by_issue_month)
            w = (sub[wc] / total).to_numpy()
            rows[window_idx] = pd.Series(vals.to_numpy().T @ w, index=vals.columns)
            continue
        weighted = pd.Series(0.0, index=mev_monthly.columns)
        for _, r in sub.iterrows():
            issue_month = r["period"]
            lag_month = issue_month - 1
            # Leakage guard: the MEV source month must be strictly before the issue month.
            assert lag_month < issue_month, (
                f"Leakage guard failed for window {window_idx}: "
                f"lag_month={lag_month} is not before issue_month={issue_month}"
            )
            if lag_month not in mev_monthly.index:
                raise KeyError(
                    f"No MEV data for {lag_month} (needed for window {window_idx}, "
                    f"issue month {issue_month}). Widen FETCH_START/FETCH_END."
                )
            if mev_monthly.loc[lag_month].isna().any():
                raise ValueError(
                    f"MEV data for {lag_month} contains NaN (needed for window {window_idx}, "
                    f"issue month {issue_month}). This happens for the first fetched month "
                    f"under diff/pct_change transforms -- widen FETCH_START further back."
                )
            weight = r[wc] / total
            weighted += weight * mev_monthly.loc[lag_month]
        rows[window_idx] = weighted

    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


# Output folder per timing rule. "data_mev" holds the October 2026 runs' inputs and is
# never overwritten by the default (publication) timing.
OUT_DIR_BY_TIMING = {"publication": "data_mev_pub", "lag": "data_mev"}


def merge_mevs(mode="dynamic", timing="publication"):
    if mode != "dynamic":
        raise NotImplementedError(
            "merge_mevs.py only supports mode='dynamic' -- no issue_d distribution "
            "exists yet for the static training block. See module docstring."
        )
    if timing not in OUT_DIR_BY_TIMING:
        raise ValueError(f"timing must be one of {list(OUT_DIR_BY_TIMING)}")

    if timing == "publication":
        table = load_mev_by_issue_month("transformed")      # cached, no network
        kw = {"mev_by_issue_month": table}
        mev_cols = list(table.columns)
    else:
        mev_monthly = build_monthly_mev_table()             # live FRED/Yahoo fetch
        kw = {"mev_monthly": mev_monthly}
        mev_cols = list(mev_monthly.columns)

    test_window_mevs = _weighted_window_mevs(_FREQ_TABLE_DIR / "test_issue_d_window_freq.csv", **kw)
    train_window_mevs = _weighted_window_mevs(_FREQ_TABLE_DIR / "train_issue_d_window_freq.csv", **kw)

    data_dir = _DYNAMIC_DIR / "data"
    out_dir = _DYNAMIC_DIR / OUT_DIR_BY_TIMING[timing]
    out_dir.mkdir(exist_ok=True)

    for window_idx in range(35):
        train_name = f"train_{window_idx}"
        test_name = f"test_{window_idx}"

        train_df = pd.read_csv(data_dir / f"{train_name}.csv")
        for col in mev_cols:
            train_df[col] = train_window_mevs.loc[window_idx, col]
        train_df.to_csv(out_dir / f"{train_name}.csv", index=False)

        test_df = pd.read_csv(data_dir / f"{test_name}.csv")
        for col in mev_cols:
            test_df[col] = test_window_mevs.loc[window_idx, col]
        test_df.to_csv(out_dir / f"{test_name}.csv", index=False)

        print(f"[window {window_idx}] wrote {train_name}.csv, {test_name}.csv with {len(mev_cols)} MEV columns")

    # run_experiment.py reads these index files from data_rel -- copy unchanged.
    for index_file in ["info.csv", "sampling_info.csv"]:
        src = data_dir / index_file
        if src.exists():
            pd.read_csv(src).to_csv(out_dir / index_file, index=False)

    print(f"\nDone. MEV-augmented data written to {out_dir}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Window-blended national MEV merge for the dynamic windows.")
    ap.add_argument("--timing", choices=list(OUT_DIR_BY_TIMING), default="publication",
                    help="publication (default): writes dynamic/data_mev_pub/ from the cached publication-"
                         "timed table; lag: the pre-2026-12-08 rule (live fetch), writes dynamic/data_mev/")
    a = ap.parse_args()
    merge_mevs(mode="dynamic", timing=a.timing)
