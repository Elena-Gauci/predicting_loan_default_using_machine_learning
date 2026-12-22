"""
build_national_mev_by_issue_month.py -- national MEVs timed by publication date.

Replaces the single "issue month - 1" lag for the 13 national MEVs of arm C
with a per-series publication rule, the same rule the state MEV table uses
(dissertation/scripts/state_mev/build_state_mev.py):

    a value counts as known for a loan issued in month M if it was published
    during M or earlier, i.e.  (last month of its reference period) + publication lag <= M.

Why (decided 2026-12-08): with one 1-month lag, two series reached the
models before they were published.
  * CSUSHPISA (S&P/Case-Shiller) appears about two months after its
    reference month (measured from ALFRED first-release dates in the MLP
    extension, inputs/MANIFEST_national_mev.json: lag 2). The value for M-1
    was not public during M.
  * GDPC1 is quarterly. merge_mevs.py dated each quarter at its first month
    and forward-filled it, so a loan issued in February 2013 received Q1 2013
    growth, first published at the end of April 2013 (2-3 months of
    look-ahead). Taking pct_change of the forward-filled monthly series also
    put the whole quarterly growth into the quarter's first month and 0 into
    the other two.

| Series                                   | Native   | Transform (unchanged from CONTEXT.md 13.1)  | Publication lag | Source for issue month M     |
|------------------------------------------|----------|---------------------------------------------|-----------------|------------------------------|
| UNRATE, CPIAUCSL, UMCSENT, FEDFUNDS,     | monthly  | as before                                   | 1 month         | M-1 (unchanged)              |
| INDPRO, USEPUINDXM, TB3MS, NFCI, SP500,  |          |                                             |                 |                              |
| VIX, RUSSELL2000                         |          |                                             |                 |                              |
| CSUSHPISA                                | monthly  | pct_change                                  | 2 months        | M-2                          |
| GDPC1                                    | quarterly| pct_change on QUARTERLY data (q/q growth)   | 1 month         | latest quarter, end + 1 <= M |

The twelve monthly series use exactly the raw values the existing arm C used
(experiments/Short term analysis/data/derived/mev_raw_monthly.csv); the
script checks that transforming them reproduces mev_transformed_monthly.csv.
Only their timing changes (CSUSHPISA) or nothing changes (the other eleven).
GDPC1 is re-read from FRED at its native quarterly frequency, because the
cache starts in January 2007 and Q1 2007 growth needs Q4 2006.

Outputs (dissertation/data/national_mev/derived/):
  * national_mev_by_issue_month.csv -- one row per issue month, the 13 series
    (same column names and order as mev_transformed_monthly.csv) and, for
    each, the source period used (src_<SERIES>).
  * national_mev_raw_by_issue_month.csv -- the same layout with raw levels at
    the same source periods (for the EDA's crisis-coverage part).
  * MANIFEST.json -- rules, checks passed, GDPC1 fetch date.

GDPC1 is cached in dissertation/data/national_mev/raw/fred/GDPC1.csv; later
runs reuse it (--refresh downloads again).

Usage (PowerShell, conda env p2p-dissertation, OneDrive stopped):
    $env:FRED_API_KEY = "your-key-here"
    python dissertation/scripts/national_mev/build_national_mev_by_issue_month.py
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = REPO_ROOT / "dissertation" / "data" / "national_mev"
CACHE_DIR = REPO_ROOT / "experiments" / "Short term analysis" / "data" / "derived"
RAW_MONTHLY = CACHE_DIR / "mev_raw_monthly.csv"
TRANSFORMED_MONTHLY = CACHE_DIR / "mev_transformed_monthly.csv"

# Transform per series, as CONTEXT.md Section 13.1 / merge_mevs.TRANSFORMATIONS.
TRANSFORMS = {
    "UNRATE": "diff", "CPIAUCSL": "pct_change", "CSUSHPISA": "pct_change", "UMCSENT": "pct_change",
    "FEDFUNDS": "level", "GDPC1": "pct_change", "INDPRO": "pct_change", "USEPUINDXM": "pct_change",
    "TB3MS": "diff", "NFCI": "diff", "SP500": "pct_change", "VIX": "pct_change", "RUSSELL2000": "pct_change",
}
SERIES = list(TRANSFORMS)                  # column order of mev_transformed_monthly.csv

# Months after the end of the reference period until the value is published.
PUBLICATION_LAG = {s: 1 for s in SERIES}
PUBLICATION_LAG["CSUSHPISA"] = 2           # ALFRED-measured (MLP extension manifest)
QUARTERLY = {"GDPC1"}                      # handled at native quarterly frequency


def apply_transform(s, how):
    """The CONTEXT.md 13.1 transform of one series (at whatever frequency it is given)."""
    if how == "level":
        return s
    if how == "diff":
        return s.diff()
    if how == "pct_change":
        return s.pct_change()
    raise ValueError(how)


def read_monthly_cache(path):
    """Cached monthly table -> DataFrame with a monthly PeriodIndex."""
    t = pd.read_csv(path)
    t = t.rename(columns={t.columns[0]: "month"})
    t["month"] = pd.PeriodIndex(t["month"], freq="M")
    return t.set_index("month")


def load_gdpc1(raw_dir, offline, refresh):
    """GDPC1 at quarterly frequency (PeriodIndex 'Q'), cached as raw/fred/GDPC1.csv."""
    path = raw_dir / "fred" / "GDPC1.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not refresh:
        df = pd.read_csv(path, parse_dates=["date"])
        how = "cache"
    else:
        if offline:
            raise FileNotFoundError(f"{path} is missing and --offline was given.")
        key = os.environ.get("FRED_API_KEY", "").strip()
        if not key:
            sys.exit('FRED_API_KEY is not set. In PowerShell: $env:FRED_API_KEY = "your-key-here"')
        from fredapi import Fred
        s = Fred(api_key=key).get_series("GDPC1", observation_start="2005-01-01", observation_end="2017-12-31")
        df = pd.DataFrame({"date": pd.to_datetime(s.index), "value": s.values})
        df.to_csv(path, index=False)
        how = "fred " + datetime.now(timezone.utc).strftime("%Y-%m-%d")
    s = df.set_index("date")["value"].astype(float).dropna()
    s.index = pd.DatetimeIndex(s.index).to_period("Q")
    full = pd.period_range(s.index.min(), s.index.max(), freq="Q")
    if s.index.duplicated().any() or len(full.difference(s.index)):
        raise ValueError("GDPC1: duplicated or missing quarters")
    return s.sort_index(), how


def latest_published_quarter(issue_month, lag):
    """Latest quarter q with (last month of q) + lag <= issue month."""
    last_end = issue_month - lag
    q = last_end.asfreq("Q")
    if q.asfreq("M", how="end") > last_end:
        q = q - 1
    return q


def build(data_dir, start_issue, end_issue, offline, refresh):
    out_dir = data_dir / "derived"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = read_monthly_cache(RAW_MONTHLY)
    cached_t = read_monthly_cache(TRANSFORMED_MONTHLY)
    if list(raw.columns) != SERIES or list(cached_t.columns) != SERIES:
        raise ValueError("Cached MEV tables do not have the expected 13 columns in the expected order")
    checks = {}

    # 1. Same inputs as the existing arm C: transforming the raw cache reproduces the
    #    transformed cache for the twelve monthly series.
    monthly_t = {}
    for s in SERIES:
        if s in QUARTERLY:
            continue
        monthly_t[s] = apply_transform(raw[s], TRANSFORMS[s])
        a, b = monthly_t[s].dropna(), cached_t[s].reindex(monthly_t[s].dropna().index)
        if not np.allclose(a.values, b.values, rtol=1e-9, atol=1e-12):
            raise ValueError(f"{s}: transformed raw cache does not reproduce mev_transformed_monthly.csv")
    checks["monthly_series_match_existing_arm_c_inputs"] = True

    # 2. GDPC1 at quarterly frequency; compare its levels with the forward-filled cache
    #    (first month of each quarter) to show both come from the same FRED vintage.
    gdp_q, gdp_fetch = load_gdpc1(data_dir / "raw", offline, refresh)
    gdp_t = apply_transform(gdp_q, TRANSFORMS["GDPC1"])
    first_months = raw["GDPC1"][raw.index.month.isin([1, 4, 7, 10])]
    first_months.index = first_months.index.asfreq("Q")
    common_q = first_months.index.intersection(gdp_q.index)
    gdp_max_rel_diff = float((gdp_q[common_q] / first_months[common_q] - 1).abs().max())

    # 3. Issue-month tables: transformed values (the model inputs) and, from the same source
    #    periods, raw levels (used by the EDA's crisis-coverage part).
    months = pd.period_range(start_issue, end_issue, freq="M")
    rows, raw_rows = [], []
    for m in months:
        row, raw_row = {"issue_month": str(m)}, {"issue_month": str(m)}
        for s in SERIES:
            if s in QUARTERLY:
                src = latest_published_quarter(m, PUBLICATION_LAG[s])
                row[s] = gdp_t.get(src, np.nan)
                raw_row[s] = gdp_q.get(src, np.nan)
            else:
                src = m - PUBLICATION_LAG[s]
                row[s] = monthly_t[s].get(src, np.nan)
                raw_row[s] = raw[s].get(src, np.nan)
            row[f"src_{s}"] = raw_row[f"src_{s}"] = str(src)
        rows.append(row)
        raw_rows.append(raw_row)
    table = pd.DataFrame(rows)
    raw_table = pd.DataFrame(raw_rows)

    # 4. Checks: finite values; every source period published by the issue month and
    #    strictly before it (the arm C leakage guard).
    for name, t in (("transformed", table), ("raw", raw_table)):
        v = t[SERIES].to_numpy(float)
        if not np.isfinite(v).all():
            bad = t.loc[~np.isfinite(v).all(axis=1), ["issue_month"] + SERIES]
            raise ValueError(f"Non-finite national MEV values in the {name} table (extend the caches?):\n{bad.head()}")
    checks["all_values_finite"] = True
    im = pd.PeriodIndex(table["issue_month"], freq="M")
    for s in SERIES:
        if s in QUARTERLY:
            end = pd.PeriodIndex(table[f"src_{s}"], freq="Q").asfreq("M", how="end")
        else:
            end = pd.PeriodIndex(table[f"src_{s}"], freq="M")
        if not ((end + PUBLICATION_LAG[s]) <= im).all() or not (end < im).all():
            raise ValueError(f"{s}: a source period is used before its publication month")
    checks["no_value_before_publication"] = True

    table.to_csv(out_dir / "national_mev_by_issue_month.csv", index=False, float_format="%.10g")
    raw_table.to_csv(out_dir / "national_mev_raw_by_issue_month.csv", index=False, float_format="%.10g")
    manifest = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "dissertation/scripts/national_mev/build_national_mev_by_issue_month.py",
        "issue_months": [str(months[0]), str(months[-1])],
        "n_rows": len(table),
        "rule": "value usable in issue month M if (end of reference period) + publication lag <= M",
        "publication_lag_months": PUBLICATION_LAG,
        "quarterly_series": sorted(QUARTERLY),
        "transforms": TRANSFORMS,
        "inputs": {"monthly_raw_cache": str(RAW_MONTHLY.relative_to(REPO_ROOT)),
                   "checked_against": str(TRANSFORMED_MONTHLY.relative_to(REPO_ROOT)),
                   "gdpc1": "raw/fred/GDPC1.csv (" + gdp_fetch + ")"},
        "gdpc1_max_relative_difference_vs_cache": gdp_max_rel_diff,
        "checks_passed": checks,
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(table)} issue months ({months[0]} to {months[-1]}) to "
          f"{out_dir / 'national_mev_by_issue_month.csv'}")
    print("Checks passed:", ", ".join(checks))
    print(f"GDPC1 vs cached levels: max relative difference {gdp_max_rel_diff:.2e}"
          + ("" if gdp_max_rel_diff < 1e-6 else "  <-- different FRED vintage; check before use"))
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--start-issue", default="2007-04",
                   help="first issue month (YYYY-MM); the monthly cache starts 2007-01, so CSUSHPISA "
                        "(M-2, pct_change) is first available for 2007-04")
    p.add_argument("--end-issue", default="2016-12", help="last issue month (YYYY-MM)")
    p.add_argument("--offline", action="store_true", help="use the cached GDPC1 file only")
    p.add_argument("--refresh", action="store_true", help="download GDPC1 again")
    a = p.parse_args()
    if a.offline and a.refresh:
        p.error("--offline and --refresh cannot be combined")
    build(a.data_dir, a.start_issue, a.end_issue, a.offline, a.refresh)


if __name__ == "__main__":
    main()
