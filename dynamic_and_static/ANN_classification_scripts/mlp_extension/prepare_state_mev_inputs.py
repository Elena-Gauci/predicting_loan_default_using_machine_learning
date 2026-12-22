"""
One-off preparation of the Step 4a/4b state-level MEV inputs (was "Step 3"
before national MEVs took that number). Its issue_d/ output is also used by
Step 3 and by prepare_state_covariate_inputs.py.

Run ONCE, on a machine that has this repo's data folders and a FRED API key
($env:FRED_API_KEY). It writes a small, self-contained inputs/ folder that
you copy to the GPU machine next to the scripts -- the GPU run then needs
neither the issue_d recovery tree nor internet access.

Why this is needed (Part 0 findings)
------------------------------------
* The 105 window files the MLP reads (train_N / validation_N / test_N) have
  NO issue date and NO single addr_state column.
* issue_d was already recovered for train_N / test_N in
    dissertation/data/mev_issue_d_recovery/windows_with_issue_d/
  whose rows line up 1:1, in order, with the MLP window files (validated
  70/70 in the MEV recovery work; re-checked here for every file).
* validation_N is byte-identical to test_(N-1) for N >= 1, so its issue_d
  is test_(N-1)'s. validation_0 is the last 5,000 rows of the 70% partition,
  whose issue_d is in
    dissertation/data/mev_issue_d_recovery/intermediate/
        p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_70_percent_with_ids.csv
  Both facts are re-verified below for every window; the script stops on
  any mismatch rather than writing a misaligned file.
* No state-level MEV data is cached anywhere in the repo, so the series are
  fetched fresh from FRED: {STATE}UR (monthly) and {STATE}STHPI (quarterly)
  for the 50 states + DC (same ID pattern as experiments/common/mev_features.py).

Transforms and lags (leakage guard)
-----------------------------------
* state_ur_diff_lag1  = UR[m-1] - UR[m-2] for a loan issued in month m.
  Same transform (diff) and 1-month lag the national UNRATE uses
  (CONTEXT.md Section 13.1); the source month is always < issue month.
* state_sthpi_pct_pub = quarter-on-quarter % change of the most recent
  STHPI quarter that was PUBLISHED by the issue month, where publication =
  quarter-end month + HPI_EXTRA_LAG_MONTHS (default 2, the repo's
  DEFAULT_HPI_EXTRA_LAG_MONTHS). E.g. Q1 (ends Mar) is first used for loans
  issued in May.
* Limitation to note: FRED serves the CURRENT vintage of both series (later
  revisions included), not the values a lender saw at the time -- the same
  limitation as the national MEVs.

Outputs (inputs/ next to this script unless --out-dir is given)
-------------------------------------------------------------
  inputs/issue_d/{train,validation,test}_N.csv   issue_d (YYYY-MM), loan_amnt, int_rate
  inputs/state_mev_by_issue_month.csv            one row per (state, issue_month)
  inputs/state_mev_raw_UR.csv, state_mev_raw_STHPI.csv   raw FRED levels
  inputs/MANIFEST.json                           what was checked / fetched, when

Usage (PowerShell, from this folder, conda env active):
  $env:FRED_API_KEY = "your-key"
  python prepare_state_mev_inputs.py
"""

import argparse
import datetime as dt
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

DEFAULT_DATA_DIR = os.path.join(REPO, "dynamic_and_static", "data")
DEFAULT_RECOVERY_DIR = os.path.join(REPO, "dissertation", "data", "mev_issue_d_recovery")
N_WINDOWS = 35
HPI_EXTRA_LAG_MONTHS = 2

# 50 states + DC. WY has no addr_state_WY dummy (it is the OHE reference
# category) but still needs MEV values.
STATES = ["AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA", "HI",
          "IA", "ID", "IL", "IN", "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN",
          "MO", "MS", "MT", "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH",
          "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA",
          "WI", "WV", "WY"]


def _to_month(series):
    """'Jan-2015' -> '2015-01'."""
    return pd.to_datetime(series, format="%b-%Y").dt.to_period("M").astype(str)


def _features_equal(a, b, name):
    """Assert two frames hold the same feature values in the same row order."""
    cols = [c for c in a.columns]
    missing = [c for c in cols if c not in b.columns]
    if missing:
        raise AssertionError(f"{name}: columns missing from reference: {missing[:5]}")
    if len(a) != len(b):
        raise AssertionError(f"{name}: row count {len(a)} vs {len(b)}")
    if not np.allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), equal_nan=True):
        raise AssertionError(f"{name}: feature values differ -- rows are not aligned")


def build_issue_d_files(data_dir, recovery_dir, out_dir):
    wid = os.path.join(recovery_dir, "windows_with_issue_d")
    out = os.path.join(out_dir, "issue_d")
    os.makedirs(out, exist_ok=True)
    checks = []
    keep = ["issue_d", "loan_amnt", "int_rate"]

    test_issue = {}
    for kind in ("train", "test"):
        for n in range(N_WINDOWS):
            mlp = pd.read_csv(os.path.join(data_dir, f"{kind}_{n}.csv"))
            rec = pd.read_csv(os.path.join(wid, f"{kind}_{n}.csv"))
            _features_equal(mlp, rec, f"{kind}_{n}")
            df = pd.DataFrame({"issue_d": _to_month(rec["issue_d"]),
                               "loan_amnt": rec["loan_amnt"], "int_rate": rec["int_rate"]})
            df[keep].to_csv(os.path.join(out, f"{kind}_{n}.csv"), index=False)
            if kind == "test":
                test_issue[n] = df
            checks.append({"file": f"{kind}_{n}", "rows": len(df), "aligned": True,
                           "issue_months": sorted(df["issue_d"].unique().tolist())})
        print(f"{kind}: 35 files aligned and written")

    # validation_N (N >= 1) == test_(N-1)
    for n in range(1, N_WINDOWS):
        val = pd.read_csv(os.path.join(data_dir, f"validation_{n}.csv"))
        prev = pd.read_csv(os.path.join(data_dir, f"test_{n - 1}.csv"))
        if not val.equals(prev):
            raise AssertionError(f"validation_{n} is not identical to test_{n - 1}")
        test_issue[n - 1].to_csv(os.path.join(out, f"validation_{n}.csv"), index=False)
        checks.append({"file": f"validation_{n}", "rows": len(val), "source": f"test_{n - 1}"})

    # validation_0 == last 5,000 rows of the 70% partition
    big = pd.read_csv(os.path.join(
        recovery_dir, "intermediate",
        "p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_70_percent_with_ids.csv"))
    val0 = pd.read_csv(os.path.join(data_dir, "validation_0.csv"))
    tail = big.tail(len(val0)).reset_index(drop=True)
    _features_equal(val0, tail, "validation_0")
    pd.DataFrame({"issue_d": _to_month(tail["issue_d"]), "loan_amnt": tail["loan_amnt"],
                  "int_rate": tail["int_rate"]}).to_csv(
        os.path.join(out, "validation_0.csv"), index=False)
    checks.append({"file": "validation_0", "rows": len(val0), "source": "70% partition tail"})
    print("validation: 35 files verified and written")
    return checks


def fetch_state_series(api_key):
    from fredapi import Fred
    fred = Fred(api_key=api_key)
    ur, hpi = {}, {}
    for s in STATES:
        u = fred.get_series(f"{s}UR", observation_start="2012-01-01", observation_end="2017-12-31")
        h = fred.get_series(f"{s}STHPI", observation_start="2012-01-01", observation_end="2017-12-31")
        u.index = pd.to_datetime(u.index).to_period("M")
        h.index = pd.to_datetime(h.index).to_period("Q")   # FRED dates quarters by their first day
        ur[s], hpi[s] = u.groupby(level=0).mean(), h.groupby(level=0).mean()
        print(f"  fetched {s}UR ({len(u)} obs), {s}STHPI ({len(h)} obs)")
    return pd.DataFrame(ur), pd.DataFrame(hpi)


def build_mev_table(ur, hpi, issue_months, hpi_extra_lag):
    ur_diff = ur.diff()           # monthly change in unemployment rate (pp)
    hpi_pct = hpi.pct_change()    # quarter-on-quarter % change in HPI
    rows = []
    for m_str in sorted(issue_months):
        m = pd.Period(m_str, freq="M")
        ur_src = m - 1                                         # 1-month lag
        # latest quarter q with (last month of q) + extra lag <= m
        q = (m - hpi_extra_lag).asfreq("Q")
        if (q.asfreq("M", how="end") + hpi_extra_lag) > m:
            q = q - 1
        pub = q.asfreq("M", how="end") + hpi_extra_lag
        assert ur_src < m and pub <= m
        for s in STATES:
            rows.append({"state": s, "issue_month": str(m),
                         "state_ur_diff_lag1": ur_diff.at[ur_src, s],
                         "state_sthpi_pct_pub": hpi_pct.at[q, s],
                         "ur_source_month": str(ur_src),
                         "sthpi_source_quarter": str(q),
                         "sthpi_publish_month": str(pub)})
    table = pd.DataFrame(rows)
    n_nan = int(table[["state_ur_diff_lag1", "state_sthpi_pct_pub"]].isna().sum().sum())
    if n_nan:
        raise AssertionError(f"{n_nan} missing MEV values in the table:\n"
                             f"{table[table.isna().any(axis=1)].head(20)}")
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--recovery-dir", default=DEFAULT_RECOVERY_DIR)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "inputs"))
    ap.add_argument("--hpi-extra-lag", type=int, default=HPI_EXTRA_LAG_MONTHS)
    args = ap.parse_args()

    api_key = os.environ.get("FRED_API_KEY", "").strip()
    if not api_key:
        raise SystemExit('FRED_API_KEY is not set. In PowerShell: $env:FRED_API_KEY = "your-key"')

    os.makedirs(args.out_dir, exist_ok=True)
    checks = build_issue_d_files(args.data_dir, args.recovery_dir, args.out_dir)

    issue_months = set()
    for f in os.listdir(os.path.join(args.out_dir, "issue_d")):
        issue_months |= set(pd.read_csv(os.path.join(args.out_dir, "issue_d", f))["issue_d"])
    print(f"{len(issue_months)} distinct issue months: {min(issue_months)} .. {max(issue_months)}")

    ur, hpi = fetch_state_series(api_key)
    ur.to_csv(os.path.join(args.out_dir, "state_mev_raw_UR.csv"), index_label="month")
    hpi.to_csv(os.path.join(args.out_dir, "state_mev_raw_STHPI.csv"), index_label="quarter")

    table = build_mev_table(ur, hpi, issue_months, args.hpi_extra_lag)
    table.to_csv(os.path.join(args.out_dir, "state_mev_by_issue_month.csv"), index=False)
    print(f"state_mev_by_issue_month.csv: {len(table)} rows, 0 missing values")

    manifest = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "fred_series": [f"{s}UR" for s in STATES] + [f"{s}STHPI" for s in STATES],
        "transforms": {"state_ur_diff_lag1": "UR diff, value from issue_month-1",
                       "state_sthpi_pct_pub": f"STHPI q/q pct_change, latest quarter published by "
                                              f"issue month (quarter end + {args.hpi_extra_lag} months)"},
        "issue_months": sorted(issue_months),
        "alignment_checks": checks,
    }
    with open(os.path.join(args.out_dir, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Done -> {args.out_dir}")


if __name__ == "__main__":
    main()
