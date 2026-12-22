"""
Build the Step 3 national-MEV table (run ONCE, offline, before Step 3).

Step 3 = Step 2 + the NATIONAL analogues of the two state MEVs Step 4a uses,
built with the same transforms and the same publication-timing logic, so
Step 3 vs Step 4a compares "national macro signal" with "state-specific
macro signal" and nothing else:

    state (Step 4a)                        national (Step 3)
    ---------------------------------      ----------------------------------
    state_ur_diff_lag1                     national_ur_diff_lag1
      {ST}UR[m-1] - {ST}UR[m-2]              UNRATE[m-1] - UNRATE[m-2]
    state_sthpi_pct_pub                    national_hpi_pct_pub
      {ST}STHPI quarterly % change of the    CSUSHPISA monthly % change of the
      latest quarter published by month m    latest month published by month m
      (quarter end + 2 months <= m)          (reference month + 2 <= m)

UNRATE / CSUSHPISA are the same series the repo's national-MEV work uses
(CONTEXT.md Section 13.1: UNRATE diff, CSUSHPISA pct_change).

Publication lags -- measured, not assumed
------------------------------------------
ALFRED (FRED's release archive) shows, for every reference month from
2014-09 to 2016-12:
    UNRATE     month t first released in month t+1 (first Friday)
    CSUSHPISA  month t first released in month t+2 (last Tuesday)
This script re-measures both from ALFRED on every run and stops if any
month the table uses was published later than the rule assumes.

As with the state MEVs, "published in month p" counts as available to loans
issued in month p (the state STHPI rule is pub <= m). A lender issuing on
the 1st of the month could not yet have seen a late-month release -- the
same accepted within-month approximation the state MEVs make. Values are the
current FRED vintage (revisions included), also as for the state MEVs.

Writes into inputs/ (next to this script unless --out-dir is given):
    national_mev_by_issue_month.csv   one row per issue month
    national_mev_raw.csv              raw UNRATE / CSUSHPISA levels
    MANIFEST_national_mev.json        sources, rules, measured lags

REQUIRES inputs/issue_d/ (written by prepare_state_mev_inputs.py) for the
list of issue months, and FRED_API_KEY.

Usage (PowerShell, from this folder):
    $env:FRED_API_KEY = "your-key"
    python prepare_national_mev_inputs.py
"""

import argparse
import datetime as dt
import glob
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

UR_LAG_MONTHS = 1              # same 1-month lag as state_ur_diff_lag1
HPI_PUBLICATION_LAG_MONTHS = 2  # CSUSHPISA month t published in month t+2


def read_issue_months(out_dir):
    months = set()
    for f in glob.glob(os.path.join(out_dir, "issue_d", "*.csv")):
        months |= set(pd.read_csv(f)["issue_d"].astype(str))
    if not months:
        raise SystemExit(f"No issue_d files in {out_dir}/issue_d -- run prepare_state_mev_inputs.py first.")
    return months


def measured_release_lags(fred, series_id, months):
    """
    For each reference month in `months`, how many calendar months after it
    ALFRED shows the FIRST release. Returns {reference_month: lag}.
    """
    rel = fred.get_series_all_releases(series_id, realtime_start="2012-01-01")
    rel["ref"] = pd.to_datetime(rel["date"]).dt.to_period("M")
    rel["pub"] = pd.to_datetime(rel["realtime_start"]).dt.to_period("M")
    first = rel.groupby("ref")["pub"].min()
    return {str(m): int((first[m] - m).n) for m in months}


def build_national_table(unrate, hpi, issue_months):
    ur_diff = unrate.diff()          # monthly change in the unemployment rate (pp)
    hpi_pct = hpi.pct_change()       # month-on-month % change in the HPI
    rows = []
    for m_str in sorted(issue_months):
        m = pd.Period(m_str, freq="M")
        ur_src = m - UR_LAG_MONTHS
        hpi_src = m - HPI_PUBLICATION_LAG_MONTHS
        hpi_pub = hpi_src + HPI_PUBLICATION_LAG_MONTHS
        assert ur_src < m and hpi_pub <= m
        rows.append({"issue_month": str(m),
                     "national_ur_diff_lag1": ur_diff[ur_src],
                     "national_hpi_pct_pub": hpi_pct[hpi_src],
                     "ur_source_month": str(ur_src),
                     "hpi_source_month": str(hpi_src),
                     "hpi_publish_month": str(hpi_pub)})
    table = pd.DataFrame(rows)
    if table[["national_ur_diff_lag1", "national_hpi_pct_pub"]].isna().any().any():
        raise AssertionError(f"missing national MEV values:\n{table[table.isna().any(axis=1)]}")
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "inputs"))
    args = ap.parse_args()

    api_key = os.environ.get("FRED_API_KEY", "").strip()
    if not api_key:
        raise SystemExit('FRED_API_KEY is not set. In PowerShell: $env:FRED_API_KEY = "your-key"')
    from fredapi import Fred
    fred = Fred(api_key=api_key)

    issue_months = read_issue_months(args.out_dir)
    print(f"{len(issue_months)} issue months: {min(issue_months)} .. {max(issue_months)}")

    raw = {}
    for sid in ("UNRATE", "CSUSHPISA"):
        s = fred.get_series(sid, observation_start="2012-01-01", observation_end="2017-12-31")
        s.index = pd.to_datetime(s.index).to_period("M")
        raw[sid] = s
    raw_df = pd.DataFrame(raw)
    raw_df.to_csv(os.path.join(args.out_dir, "national_mev_raw.csv"), index_label="month")

    table = build_national_table(raw_df["UNRATE"], raw_df["CSUSHPISA"], issue_months)

    # Verify the assumed publication lags against ALFRED for exactly the
    # reference months the table uses. Stop if any was published LATER than
    # assumed (that would be look-ahead); earlier is harmless.
    ur_lags = measured_release_lags(fred, "UNRATE", pd.PeriodIndex(table["ur_source_month"], freq="M"))
    hpi_lags = measured_release_lags(fred, "CSUSHPISA", pd.PeriodIndex(table["hpi_source_month"], freq="M"))
    late_ur = {m: l for m, l in ur_lags.items() if l > UR_LAG_MONTHS}
    late_hpi = {m: l for m, l in hpi_lags.items() if l > HPI_PUBLICATION_LAG_MONTHS}
    if late_ur or late_hpi:
        raise SystemExit(f"Published later than assumed -- UNRATE {late_ur}, CSUSHPISA {late_hpi}")
    print(f"ALFRED check: UNRATE lags {sorted(set(ur_lags.values()))}, "
          f"CSUSHPISA lags {sorted(set(hpi_lags.values()))} (months) -- OK")

    table.to_csv(os.path.join(args.out_dir, "national_mev_by_issue_month.csv"), index=False)
    print(f"national_mev_by_issue_month.csv: {len(table)} rows, 0 missing values")

    manifest = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "fred_series": ["UNRATE", "CSUSHPISA"],
        "values": "current FRED vintage (revised), as for the state MEVs",
        "transforms": {
            "national_ur_diff_lag1": "UNRATE diff, value from issue_month-1",
            "national_hpi_pct_pub": f"CSUSHPISA m/m pct_change of month issue_month-"
                                    f"{HPI_PUBLICATION_LAG_MONTHS} (its publication month "
                                    f"<= issue month)"},
        "alfred_measured_lags_months": {"UNRATE": sorted(set(ur_lags.values())),
                                        "CSUSHPISA": sorted(set(hpi_lags.values()))},
        "issue_months": sorted(issue_months),
    }
    with open(os.path.join(args.out_dir, "MANIFEST_national_mev.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Done -> {args.out_dir}")


if __name__ == "__main__":
    main()
