"""
fetch_baumohl_mevs.py

Rebuilds the US macroeconomic variables (MEVs) used by Baumoehl, Lyocsa and
Vasanicova (2024), "Macroeconomic environment and the future performance of
loans: Evidence from three peer-to-peer platforms", Int. Rev. Financ. Anal.
95, 103416 (Section 2.7, Table 2), at a monthly frequency.

Run from the p2p-dissertation conda env (fredapi is already installed):
    conda activate p2p-dissertation
    python fetch_baumohl_mevs.py

Outputs (written next to this script):
    baumohl_mevs_monthly.csv   one row per month, 2006-01 to 2017-12
    baumohl_mevs_metadata.csv  FRED's own title/units/frequency/seasonal
                               adjustment for every series (for the
                               definitions comparison)

Notes
-----
* The authors did not publish their MEV file ("data available on request"),
  so the series IDs are my mapping of their verbal descriptions in Table 2.
  IP (2015=100 suggests the OECD series) and CC (OECD consumer confidence)
  are inferences, not stated in the paper.
* P2P credit demand (CD) is not on FRED; it is built from the loan book
  (loans issued in the 60 days before each loan), see p2p_credit_demand().
* The FRED API key is read from the FRED_API_KEY environment variable, or
  from a .env file (line FRED_API_KEY=...) in this folder or any parent
  folder, e.g. the repo root.
"""

import os
from pathlib import Path

import pandas as pd
from fredapi import Fred

HERE = Path(__file__).resolve().parent
START, END = "2006-01-01", "2017-12-31"   # pad around 2007-2016 so lags exist

# Baumoehl symbol -> FRED series ID
SERIES = {
    "SR":   "TB6MS",            # 6-month Treasury bill, % (supply side: short rate)
    "CS":   "DRIWCIL",          # SLOOS net % more willing to lend (QUARTERLY)
    "LR10": "GS10",             # 10-year Treasury, % (only used to build RD)
    "UR":   "UNRATE",           # unemployment rate, %, SA
    "IP":   "USAPROINDMISMEI",  # OECD industrial production, 2015=100, SA
    "CC":   "CSCICP03USM665S",  # OECD composite consumer confidence, normal=100
    "EP":   "USEPUINDXM",       # Economic Policy Uncertainty index
    "VIX":  "VIXCLS",           # CBOE VIX, daily -> monthly average
}


def get_api_key() -> str:
    """Return the FRED key from the environment or the nearest .env file."""
    key = os.environ.get("FRED_API_KEY")
    if key:
        return key.strip()
    for folder in [HERE, *HERE.parents]:          # walk up towards the drive root
        env_file = folder / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("FRED_API_KEY"):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("FRED_API_KEY not found in the environment or any .env file")


def fetch_mevs(fred: Fred) -> pd.DataFrame:
    """Download every series as a month-start-indexed column."""
    cols = {}
    for name, sid in SERIES.items():
        if sid == "VIXCLS":
            # Let FRED average the daily VIX within each month (Table 2:
            # "volatility index, average in given month").
            s = fred.get_series(sid, START, END, frequency="m", aggregation_method="avg")
        else:
            s = fred.get_series(sid, START, END)
        cols[name] = s

    df = pd.DataFrame(cols)
    df.index = pd.to_datetime(df.index).to_period("M").to_timestamp()
    df = df.groupby(level=0).last()               # one row per month

    # DRIWCIL is quarterly: carry each survey value forward until the next
    # survey (forward-fill only, so no future information leaks backwards).
    df["CS"] = df["CS"].ffill()

    # Term spread RD = long rate minus short rate (demand side).
    df["RD"] = df["LR10"] - df["SR"]
    return df.drop(columns="LR10")


def fetch_metadata(fred: Fred) -> pd.DataFrame:
    """FRED's own description of each series, for the definitions table."""
    rows = []
    for name, sid in SERIES.items():
        info = fred.get_series_info(sid)
        rows.append({
            "baumohl_symbol": name, "fred_id": sid, "title": info.get("title"),
            "units": info.get("units"), "frequency": info.get("frequency"),
            "seasonal_adjustment": info.get("seasonal_adjustment"),
            "observation_start": info.get("observation_start"),
            "observation_end": info.get("observation_end"),
            "last_updated": info.get("last_updated"),
        })
    return pd.DataFrame(rows)


def p2p_credit_demand(loans: pd.DataFrame, date_col: str = "issue_d") -> pd.Series:
    """Number of loans issued in the 60 days BEFORE each issue month.

    issue_d has month resolution only, so 60 days ~ the two previous months.
    Run on the FULL loan book (before Fully Paid / Charged Off filtering),
    otherwise the count inherits the right-censoring of the filtered sample.
    """
    months = pd.to_datetime(loans[date_col], format="%b-%Y").dt.to_period("M")
    per_month = months.value_counts().sort_index()
    per_month = per_month.reindex(
        pd.period_range(per_month.index.min(), per_month.index.max(), freq="M"),
        fill_value=0)
    cd = per_month.shift(1).add(per_month.shift(2), fill_value=0)   # months t-1, t-2
    cd.index = cd.index.to_timestamp()
    return cd.rename("CD")


if __name__ == "__main__":
    fred = Fred(api_key=get_api_key())

    mev = fetch_mevs(fred)
    # One-month publication lag variant: a loan issued in month t only sees
    # data released by then (Baumoehl et al. themselves use month t).
    out = mev.join(mev.shift(1).add_suffix("_lag1"))
    out.to_csv(HERE / "baumohl_mevs_monthly.csv", index_label="month")

    meta = fetch_metadata(fred)
    meta.to_csv(HERE / "baumohl_mevs_metadata.csv", index=False)

    print(meta[["baumohl_symbol", "fred_id", "units", "frequency"]].to_string(index=False))
    print(out.loc["2007-01-01":"2016-12-01"].describe().T.round(2))
    print(f"\nSaved to {HERE}")
