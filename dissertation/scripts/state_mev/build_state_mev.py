"""
build_state_mev.py -- build the state-level MEV table for arm D (H3.2, H4.3).

One table, shared by the dynamic design, the resolved holdout and the EDA:
one row per (state, issue month), five state-level MEVs, already lagged so
that every value would have been published by the loan's issue month.

Variables (final set, agreed 2026-12-08; arm D = arm A + these five):

| Column            | Source                              | Native freq | Transform                         | Timing for issue month M                         |
|-------------------|-------------------------------------|-------------|-----------------------------------|--------------------------------------------------|
| ur_diff           | FRED {ST}UR (BLS LAUS, SA)          | monthly     | first difference                  | value for M-1                                    |
| sthpi_yoy         | FRED {ST}STHPI (FHFA all-trans, NSA)| quarterly   | % change vs same quarter 1 yr ago | latest quarter with quarter end + 2 months <= M  |
| phci_pct          | FRED {ST}PHCI (Philadelphia Fed, SA)| monthly     | % change                          | value for M-1                                    |
| epu_s_dlog        | Baker, Davis & Levy EPU_State{ST}   | monthly     | diff of log(1 + EPU)              | value for M-1                                    |
| cpi_region_yoy    | FRED CUUR0{1-4}00SA0 (BLS, NSA)     | monthly     | % change vs same month 1 yr ago   | value for M-1 (state -> Census region)           |

Why these transforms (details in the thesis methods and in CONTEXT.md):
  * ur_diff and phci_pct use the same transform as the national UNRATE and
    INDPRO/GDPC1 (CONTEXT.md Section 13.1), so arms C and D are comparable.
  * STHPI and regional CPI are NOT seasonally adjusted. Year-on-year change
    removes the seasonal pattern (both periods share it); quarter-on-quarter
    or month-on-month change would keep it.
  * EPU_State is exactly 0 in some small-state months, so pct_change would be
    infinite there. diff(log(1 + x)) is the zero-safe version of pct_change.
  * Percentage changes are stored as fractions (0.01 = 1%), as pandas
    pct_change gives and as the national pipeline stores them.

DC (Washington, D.C.; LendingClub treats it as a state):
  * DCUR, DCSTHPI and EPU_StateDC exist and are used as they are.
  * The Philadelphia Fed publishes coincident indexes for the 50 states only,
    so DC loans get the national index USPHCI (same 2007 = 100 scale).
  * BLS places DC in the South Census region, so it gets the South CPI.

Outputs (in <data-dir>/derived/):
  * state_mev_by_issue_month.csv -- the modelling table (state, issue_month,
    the five columns, and the source period of every value for auditing).
  * state_mev_source_long.csv    -- every series at its own frequency, raw and
    transformed, before lagging (input for the EDA stationarity checks).
  * MANIFEST.json                -- settings, FRED series list, fetch dates,
    checks passed, row counts.

Raw FRED downloads are cached in <data-dir>/raw/fred/<SERIES_ID>.csv. Once a
series is cached it is reused, so later runs give the same numbers even if
FRED revises the data. Use --refresh to download again.

Usage (PowerShell, conda env p2p-dissertation, OneDrive stopped):
    $env:FRED_API_KEY = "your-key-here"
    python dissertation/scripts/state_mev/build_state_mev.py
    python dissertation/scripts/state_mev/build_state_mev.py --offline   # cached files only
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

# This file lives in <repo>/dissertation/scripts/state_mev/, so parents[2]
# is <repo>/dissertation and the data folder is <repo>/dissertation/data/state_mev.
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "state_mev"

EPU_FILE = "State_Policy_Uncertainty.xlsx"   # downloaded by hand, see raw/README.md

# The 51 values of addr_state in the LendingClub data (50 states + DC).
STATES = [
    "AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA", "HI", "IA",
    "ID", "IL", "IN", "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN", "MO", "MS",
    "MT", "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA",
    "RI", "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV", "WY",
]

# Census regions as BLS uses them for the regional CPI (BLS also places DC in
# the South). Key = FRED series ID of the region's all-items CPI-U (NSA).
CPI_REGIONS = {
    "CUUR0100SA0": ("Northeast", ["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"]),
    "CUUR0200SA0": ("Midwest", ["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO",
                                "NE", "ND", "SD"]),
    "CUUR0300SA0": ("South", ["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV",
                              "AL", "KY", "MS", "TN", "AR", "LA", "OK", "TX"]),
    "CUUR0400SA0": ("West", ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK",
                             "CA", "HI", "OR", "WA"]),
}

# States with no Philadelphia Fed coincident index -> use the national one.
PHCI_FALLBACK = {"DC": "USPHCI"}

# Output column names (the arm D feature names, before any "state_" prefix a
# consumer may add). Order = order of the columns in the output table.
FEATURES = ["ur_diff", "sthpi_yoy", "phci_pct", "epu_s_dlog", "cpi_region_yoy"]


# ---------------------------------------------------------------------------
# FRED download with a local CSV cache
# ---------------------------------------------------------------------------

def fred_series_ids():
    """Every FRED series this script needs, in a fixed order."""
    ids = [f"{s}UR" for s in STATES]
    ids += [f"{s}STHPI" for s in STATES]
    ids += [f"{s}PHCI" for s in STATES if s not in PHCI_FALLBACK]
    ids += sorted(set(PHCI_FALLBACK.values()))
    ids += list(CPI_REGIONS)
    return ids


def load_fred_series(series_id, raw_dir, fetch_start, fetch_end, offline, refresh, fred, fetch_log):
    """Return one FRED series as a pandas Series indexed by date.

    Reads <raw_dir>/<series_id>.csv if it exists (and --refresh is not set);
    otherwise downloads it with fredapi and saves it there first.
    """
    path = raw_dir / f"{series_id}.csv"
    if path.exists() and not refresh:
        df = pd.read_csv(path, parse_dates=["date"])
        fetch_log[series_id] = "cache"
    else:
        if offline:
            raise FileNotFoundError(f"{path} is missing and --offline was given.")
        s = fred.get_series(series_id, observation_start=fetch_start, observation_end=fetch_end)
        df = pd.DataFrame({"date": pd.to_datetime(s.index), "value": s.values})
        df.to_csv(path, index=False)
        fetch_log[series_id] = "fred " + datetime.now(timezone.utc).strftime("%Y-%m-%d")
    s = df.set_index("date")["value"].astype(float).dropna()
    if s.empty:
        raise ValueError(f"{series_id}: no observations")
    return s


def to_monthly(s):
    """Date-indexed series -> PeriodIndex('M'). One value per month is expected."""
    out = s.copy()
    out.index = pd.DatetimeIndex(out.index).to_period("M")
    if out.index.duplicated().any():
        raise ValueError(f"{s.name}: more than one value per month")
    return out.sort_index()


def to_quarterly(s):
    """Date-indexed series (FRED dates a quarter by its first day) -> PeriodIndex('Q')."""
    out = s.copy()
    out.index = pd.DatetimeIndex(out.index).to_period("Q")
    if out.index.duplicated().any():
        raise ValueError(f"{s.name}: more than one value per quarter")
    return out.sort_index()


def check_regular(s, label):
    """Stop if a series has gaps (a missing month/quarter would shift diff/pct_change)."""
    full = pd.period_range(s.index.min(), s.index.max(), freq=s.index.freq)
    missing = full.difference(s.index)
    if len(missing):
        raise ValueError(f"{label}: {len(missing)} missing periods, e.g. {list(missing[:3])}")


# ---------------------------------------------------------------------------
# EPU (hand-downloaded Excel file)
# ---------------------------------------------------------------------------

def load_epu_state(raw_dir):
    """EPU_State{ST} for all 51 areas, PeriodIndex('M'), one column per state."""
    path = raw_dir / EPU_FILE
    d = pd.read_excel(path)
    d = d.dropna(subset=["year", "month"])           # drop any footnote rows
    idx = pd.PeriodIndex(
        [pd.Period(year=int(y), month=int(m), freq="M") for y, m in zip(d["year"], d["month"])],
        freq="M",
    )
    cols = {f"EPU_State{s}": s for s in STATES}
    missing = [c for c in cols if c not in d.columns]
    if missing:
        raise ValueError(f"{EPU_FILE}: columns missing: {missing}")
    epu = d[list(cols)].rename(columns=cols)
    epu.index = idx
    if (epu < 0).any().any():
        raise ValueError("EPU_State has negative values; log(1 + x) would be invalid")
    return epu.sort_index().astype(float)


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

def transform_all(raw):
    """Apply the agreed transform to every series.

    raw: dict name -> raw Series (monthly or quarterly PeriodIndex).
    Returns dict name -> transformed Series (same index; leading NaNs where
    the transform needs earlier observations).
    """
    out = {}
    for name, s in raw.items():
        kind = name.split(":")[0]
        if kind == "UR":
            out[name] = s.diff()                      # same as national UNRATE
        elif kind == "STHPI":
            out[name] = s.pct_change(4)               # 4 quarters = year-on-year
        elif kind == "PHCI":
            out[name] = s.pct_change()                # same as national INDPRO / GDPC1
        elif kind == "EPU":
            out[name] = np.log1p(s).diff()            # zero-safe pct_change
        elif kind == "CPI":
            out[name] = s.pct_change(12)              # 12 months = year-on-year
        else:
            raise KeyError(name)
    return out


# ---------------------------------------------------------------------------
# Publication timing
# ---------------------------------------------------------------------------

def monthly_source(issue_month):
    """Monthly series: a loan issued in month M uses the value for M-1 (as for the national MEVs)."""
    return issue_month - 1


def sthpi_source_quarter(issue_month, publish_lag_months):
    """Latest quarter q whose value is published by issue month M.

    FHFA publishes a quarter about two months after it ends, so q is usable
    when (last month of q) + publish_lag_months <= M.
    Example (lag 2): M = 2015-05 -> Q1 2015 (ends March, published May).
                     M = 2015-01 -> Q3 2014 (Q4 2014 is not out until February).
    """
    last_end = issue_month - publish_lag_months       # latest quarter-end month allowed
    q = last_end.asfreq("Q")
    if q.asfreq("M", how="end") > last_end:            # q has not ended by last_end
        q = q - 1
    return q


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build(data_dir, start_issue, end_issue, publish_lag, offline, refresh):
    raw_dir = data_dir / "raw"
    fred_dir = raw_dir / "fred"
    out_dir = data_dir / "derived"
    fred_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    first_issue = pd.Period(start_issue, freq="M")
    last_issue = pd.Period(end_issue, freq="M")
    # Fetch window: year-on-year change of the earliest source period needs one
    # more year of history, and the quarterly lag reaches back up to ~5 months.
    fetch_start = (first_issue - 24).to_timestamp().strftime("%Y-%m-%d")
    fetch_end = last_issue.to_timestamp(how="end").strftime("%Y-%m-%d")

    # fredapi is only needed when something must be downloaded.
    fred = None
    ids = fred_series_ids()
    need_download = refresh or any(not (fred_dir / f"{i}.csv").exists() for i in ids)
    if need_download and not offline:
        from fredapi import Fred
        key = os.environ.get("FRED_API_KEY", "").strip()
        if not key:
            sys.exit('FRED_API_KEY is not set. In PowerShell: $env:FRED_API_KEY = "your-key-here"')
        fred = Fred(api_key=key)

    # ---- load raw series (name = "KIND:area") ----
    fetch_log = {}
    raw = {}
    for s in STATES:
        raw[f"UR:{s}"] = to_monthly(load_fred_series(f"{s}UR", fred_dir, fetch_start, fetch_end,
                                                     offline, refresh, fred, fetch_log))
        raw[f"STHPI:{s}"] = to_quarterly(load_fred_series(f"{s}STHPI", fred_dir, fetch_start, fetch_end,
                                                          offline, refresh, fred, fetch_log))
        phci_id = PHCI_FALLBACK.get(s, f"{s}PHCI")
        raw[f"PHCI:{s}"] = to_monthly(load_fred_series(phci_id, fred_dir, fetch_start, fetch_end,
                                                       offline, refresh, fred, fetch_log))
    for cpi_id in CPI_REGIONS:
        raw[f"CPI:{cpi_id}"] = to_monthly(load_fred_series(cpi_id, fred_dir, fetch_start, fetch_end,
                                                           offline, refresh, fred, fetch_log))
    epu = load_epu_state(raw_dir)
    for s in STATES:
        raw[f"EPU:{s}"] = epu[s].loc[pd.Period(fetch_start, freq="M"):last_issue]

    for name, s in raw.items():
        check_regular(s, name)

    trans = transform_all(raw)

    # ---- long source table (for the EDA): every series, raw and transformed ----
    region_of = {st: cid for cid, (_, sts) in CPI_REGIONS.items() for st in sts}

    def source_id(kind, area):
        """The actual source series behind a (kind, area) pair, e.g. PHCI:DC -> USPHCI."""
        if kind == "PHCI":
            return PHCI_FALLBACK.get(area, f"{area}PHCI")
        if kind == "EPU":
            return f"EPU_State{area}"
        if kind == "CPI":
            return area
        return f"{area}{kind}"

    long_rows = []
    for name in raw:
        kind, area = name.split(":")
        long_rows.append(pd.DataFrame({
            "series": kind, "area": area, "source_id": source_id(kind, area),
            "period": raw[name].index.astype(str),
            "raw": raw[name].values, "transformed": trans[name].reindex(raw[name].index).values,
        }))
    source_long = pd.concat(long_rows, ignore_index=True)

    # ---- issue-month table ----
    months = pd.period_range(first_issue, last_issue, freq="M")
    rows = []
    for s in STATES:
        cpi_id = region_of[s]
        for m in months:
            src_m = monthly_source(m)
            src_q = sthpi_source_quarter(m, publish_lag)
            rows.append({
                "state": s,
                "issue_month": str(m),
                "ur_diff": trans[f"UR:{s}"].get(src_m, np.nan),
                "sthpi_yoy": trans[f"STHPI:{s}"].get(src_q, np.nan),
                "phci_pct": trans[f"PHCI:{s}"].get(src_m, np.nan),
                "epu_s_dlog": trans[f"EPU:{s}"].get(src_m, np.nan),
                "cpi_region_yoy": trans[f"CPI:{cpi_id}"].get(src_m, np.nan),
                # audit columns: where each value came from
                "monthly_source_month": str(src_m),
                "sthpi_source_quarter": str(src_q),
                "phci_series": PHCI_FALLBACK.get(s, f"{s}PHCI"),
                "cpi_region": CPI_REGIONS[cpi_id][0],
            })
    table = pd.DataFrame(rows)

    # ---- checks (stop rather than write a bad table) ----
    checks = {}
    vals = table[FEATURES].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        bad = table.loc[~np.isfinite(vals).all(axis=1), ["state", "issue_month"] + FEATURES]
        raise ValueError(f"Non-finite values in the issue-month table:\n{bad.head(10)}")
    checks["all_values_finite"] = True

    if len(table) != len(STATES) * len(months) or table.duplicated(["state", "issue_month"]).any():
        raise ValueError("Table is not exactly one row per (state, issue month)")
    checks["one_row_per_state_month"] = True

    # Look-ahead guard: every source period must be published by the issue month.
    im = pd.PeriodIndex(table["issue_month"], freq="M")
    sm = pd.PeriodIndex(table["monthly_source_month"], freq="M")
    sq_end = pd.PeriodIndex(table["sthpi_source_quarter"], freq="Q").asfreq("M", how="end")
    if not (sm < im).all():
        raise ValueError("A monthly source month is not before its issue month")
    if not ((sq_end + publish_lag) <= im).all():
        raise ValueError("An STHPI quarter is used before its publication month")
    checks["no_look_ahead"] = True

    if set(table.loc[table.state == "DC", "phci_series"]) != {"USPHCI"}:
        raise ValueError("DC is not using USPHCI")
    checks["dc_uses_usphci"] = True
    if sorted(region_of) != sorted(STATES):
        raise ValueError("Census-region map does not cover exactly the 51 areas")
    checks["region_map_complete"] = True

    # Zero EPU months inside the source window actually used (kept, documented).
    used = epu.loc[(first_issue - 2):(last_issue - 1)]
    epu_zero = {s: int(n) for s, n in (used == 0).sum().items() if n > 0}

    # ---- write ----
    table.to_csv(out_dir / "state_mev_by_issue_month.csv", index=False, float_format="%.10g")
    source_long.to_csv(out_dir / "state_mev_source_long.csv", index=False, float_format="%.10g")
    manifest = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "dissertation/scripts/state_mev/build_state_mev.py",
        "issue_months": [str(first_issue), str(last_issue)],
        "n_states": len(STATES),
        "n_rows": len(table),
        "features": FEATURES,
        "transforms": {
            "ur_diff": "{ST}UR first difference",
            "sthpi_yoy": "{ST}STHPI pct_change(4) on quarterly data (year-on-year)",
            "phci_pct": "{ST}PHCI pct_change (DC: USPHCI)",
            "epu_s_dlog": "diff(log(1 + EPU_State{ST}))",
            "cpi_region_yoy": "Census-region CPI-U (NSA) pct_change(12), state mapped to region",
        },
        "timing": {
            "monthly_series": "value for issue_month - 1",
            "sthpi": f"latest quarter with quarter-end month + {publish_lag} <= issue_month",
        },
        "fred_fetch_window": [fetch_start, fetch_end],
        "fred_series": fetch_log,
        "epu_file": str(Path("raw") / EPU_FILE),
        "epu_state_zero_months_in_used_window": epu_zero,
        "checks_passed": checks,
        "outputs": ["derived/state_mev_by_issue_month.csv", "derived/state_mev_source_long.csv"],
    }
    with open(out_dir / "MANIFEST.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Wrote {len(table):,} rows ({len(STATES)} areas x {len(months)} issue months) "
          f"to {out_dir / 'state_mev_by_issue_month.csv'}")
    print("Checks passed:", ", ".join(checks))
    if epu_zero:
        print(f"Note: EPU_State is 0 in {sum(epu_zero.values())} state-months of the used window "
              f"(kept; log(1 + x) handles them): {epu_zero}")
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                   help="folder holding raw/ and derived/ (default: dissertation/data/state_mev)")
    p.add_argument("--start-issue", default="2007-01", help="first issue month (YYYY-MM)")
    p.add_argument("--end-issue", default="2016-12", help="last issue month (YYYY-MM)")
    p.add_argument("--hpi-publish-lag", type=int, default=2,
                   help="months after quarter end before an STHPI quarter is usable (default 2)")
    p.add_argument("--offline", action="store_true", help="use cached FRED files only, never download")
    p.add_argument("--refresh", action="store_true", help="download every FRED series again")
    a = p.parse_args()
    if a.offline and a.refresh:
        p.error("--offline and --refresh cannot be combined")
    build(a.data_dir, a.start_issue, a.end_issue, a.hpi_publish_lag, a.offline, a.refresh)


if __name__ == "__main__":
    main()
