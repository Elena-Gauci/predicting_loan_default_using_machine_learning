"""
build_mev_comparison.py

Compares the macroeconomic variables (MEVs) themselves -- which variables
exist, their time frame, frequency and whether they are national or state
level -- across three sources:

  * Elena's runs (national MEVs of the LR/RF and Exp01 runs, and the
    national/state MEVs of the MLP extension Steps 3, 4a, 4b)
  * Baumoehl, Lyocsa & Vasanicova (2024), IRFA 95, 103416 (Table 2), as
    rebuilt by fetch_baumohl_mevs.py
  * Nigmonov, Shams & Alam (2021), Data in Brief 39, 107666
    (Mendeley Data doi:10.17632/wb3ndt69gf.3)

It does NOT look at how the MEVs are joined to loans.

Inputs (all relative to this script's folder):
  baumohl_mevs_monthly.csv, baumohl_mevs_metadata.csv   from fetch_baumohl_mevs.py
  Nigmonov/P2P_Macro_Data.dta                            from the Mendeley zip
  ../../dynamic_and_static/ANN_classification_scripts/mlp_extension/inputs/
                                                         MLP national/state MEV tables

Output:
  MEV_comparison.xlsx  (or one CSV per sheet if openpyxl is not installed)
    Variables    concept-by-concept: your series vs Nigmonov vs Baumoehl,
                 with level and whether it is a candidate you have not tested
    Time frames  period covered by each source / run
    Your MEVs, Nigmonov MEVs, Baumohl MEVs   one row per variable

Run (PowerShell, conda env active):
    python build_mev_comparison.py
Reading the 3 GB .dta takes a few minutes; it is read in chunks.
"""

import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
# Repo root = two folders up (experiments/MEV testing -> repo); override with
# the P2P_REPO environment variable if the folder is moved.
REPO = Path(os.environ.get("P2P_REPO", HERE.parents[1]))
MLP_INPUTS = REPO / "dynamic_and_static" / "ANN_classification_scripts" / "mlp_extension" / "inputs"
NIG_DTA = HERE / "Nigmonov" / "P2P_Macro_Data.dta"

# ---------------------------------------------------------------------------
# 1. Catalogue: what each variable is (from the papers, Stata labels and code)
#    concept is the common key used to line the three sources up.
# ---------------------------------------------------------------------------

# Your runs. National series and fetch window: merge_mevs.py (FETCH_START
# 2007-01, FETCH_END 2017-12; Exp01 refetch 2006-09 to 2015-06 via
# experiments/common/mev_features.py). State series: mlp_extension inputs.
YOURS = [
    # series, description, concept, level, frequency, source, runs
    ("UNRATE", "Unemployment rate", "Unemployment rate", "National", "Monthly", "FRED", "LR/RF dynamic, Exp01, static diag., MLP Step 3"),
    ("CPIAUCSL", "CPI, all urban consumers", "Inflation / CPI", "National", "Monthly", "FRED", "LR/RF dynamic, Exp01, static diag."),
    ("CSUSHPISA", "S&P/Case-Shiller US house price index", "House prices", "National", "Monthly", "FRED", "LR/RF dynamic, Exp01, static diag., MLP Step 3"),
    ("UMCSENT", "Univ. of Michigan consumer sentiment", "Consumer confidence", "National", "Monthly", "FRED", "LR/RF dynamic, Exp01, static diag."),
    ("FEDFUNDS", "Effective federal funds rate", "Policy interest rate", "National", "Monthly", "FRED", "LR/RF dynamic, Exp01, static diag."),
    ("GDPC1", "Real GDP", "Real GDP", "National", "Quarterly", "FRED", "LR/RF dynamic, Exp01, static diag."),
    ("INDPRO", "Industrial production index (2017=100)", "Industrial production", "National", "Monthly", "FRED", "LR/RF dynamic, Exp01, static diag."),
    ("USEPUINDXM", "Economic policy uncertainty index", "Policy uncertainty", "National", "Monthly", "FRED", "LR/RF dynamic, Exp01, static diag."),
    ("TB3MS", "3-month Treasury bill rate", "Short-term T-bill rate", "National", "Monthly", "FRED", "LR/RF dynamic, Exp01, static diag."),
    ("NFCI", "Chicago Fed National Financial Conditions Index", "Financial / credit conditions", "National", "Weekly", "FRED", "LR/RF dynamic, Exp01, static diag."),
    ("SP500", "S&P 500 index (^GSPC)", "Equity market", "National", "Daily", "Yahoo", "LR/RF dynamic, Exp01, static diag."),
    ("VIX", "CBOE volatility index (^VIX)", "Market volatility", "National", "Daily", "Yahoo", "LR/RF dynamic, Exp01, static diag."),
    ("RUSSELL2000", "Russell 2000 index (^RUT)", "Equity market", "National", "Daily", "Yahoo", "LR/RF dynamic, Exp01, static diag."),
    ("{ST}UR", "State unemployment rate", "Unemployment rate", "State", "Monthly", "FRED", "MLP Steps 4a, 4b"),
    ("{ST}STHPI", "FHFA state house price index", "House prices", "State", "Quarterly", "FRED", "MLP Steps 4a, 4b"),
    ("{ST}POP", "State resident population", "Population", "State", "Annual", "FRED", "MLP Step 4b"),
    ("MEHOINUS{ST}A646N", "State median household income", "Income / earnings", "State", "Annual", "FRED", "MLP Step 4b"),
    ("REP vote share", "Republican presidential vote share", "Political", "State", "Every 4 years", "MIT Election Lab", "MLP Step 4b"),
    ("Believe in God share", "Share believing in God, Pew RLS 2014", "Religion", "State", "Time-invariant", "Pew 2014", "MLP Step 4b"),
]

# Baumoehl et al. Table 2 (US). Series IDs are the ones fetch_baumohl_mevs.py
# used; IP and CC IDs are inferred from the paper's description.
BAUMOHL = [
    ("SR", "6-month T-bill rate", "Short-term T-bill rate", "TB6MS"),
    ("CS", "SLOOS: banks' willingness to make consumer instalment loans", "Financial / credit conditions", "DRIWCIL"),
    ("RD", "10-year minus 6-month rate", "Term spread", "GS10 - TB6MS"),
    ("UR", "Unemployment rate", "Unemployment rate", "UNRATE"),
    ("IP", "Industrial production (2015=100)", "Industrial production", "USAPROINDMISMEI"),
    ("CC", "OECD consumer confidence", "Consumer confidence", "CSCICP03USM665S"),
    ("EP", "Economic policy uncertainty", "Policy uncertainty", "USEPUINDXM"),
    ("VIX", "CBOE VIX, monthly average", "Market volatility", "VIXCLS"),
    ("CD", "Loans issued on the platform in previous 60 days", "P2P loan volume", "built from loan book"),
]
BAUMOHL_PAPER_PERIOD = ("2010-01", "2020-01")   # Table 2 note, US sample

# Nigmonov et al.: MEV columns of P2P_Macro_Data.dta. Descriptions and
# frequencies from the Data in Brief variable list and the Stata labels. Derived log columns are
# left out (same information as the level).
NIGMONOV = [
    ("unem_rate", "State unemployment rate", "Unemployment rate", "Monthly (SA)"),
    ("unemployment", "Number of unemployed, state", "Unemployment rate", "Not stated (BLS LAUS count)"),
    ("employment", "Number employed, state", "Employment", "Not stated (BLS LAUS count)"),
    ("labor_force", "Labour force, state", "Employment", "Not stated (BLS LAUS count)"),
    ("earnings", "Average weekly earnings, state", "Income / earnings", "Monthly"),
    ("empl_expan", "Employment gained from expansions", "Business dynamics", "Not stated"),
    ("empl_exp_prop", "Employment gained from expansions, share", "Business dynamics", "Not stated"),
    ("empl_birth", "Employment gained by establishment births", "Business dynamics", "Not stated"),
    ("empl_birth_per", "Employment gained by births, percent", "Business dynamics", "Not stated"),
    ("new_bus", "Number of new businesses", "Business dynamics", "Monthly"),
    ("new_bus_per", "New businesses, percent", "Business dynamics", "Monthly"),
    ("gdpindex", "Real GDP quantity index (2009=100)", "Real GDP", "Quarterly"),
    ("gdpreal", "Real GDP, chained 2009 dollars", "Real GDP", "Quarterly"),
    ("gdpcontrib", "Contribution to % change in real GDP", "Real GDP", "Quarterly"),
    ("gdppercap", "GDP per capita", "Real GDP", "Not stated"),
    ("cpi", "CPI (regional, urban centres)", "Inflation / CPI", "Monthly"),
    ("cpiregion", "Regional CPI", "Inflation / CPI", "Monthly"),
    ("inf", "Inflation, % (regional CPI)", "Inflation / CPI", "Monthly"),
    ("inf_6m", "Inflation, 6-month lag", "Inflation / CPI", "Monthly"),
    ("CPIUS", "US CPI", "Inflation / CPI", "Monthly"),
    ("infUS", "US inflation, %", "Inflation / CPI", "Monthly"),
    ("Muni", "1-year municipal bond yield", "Municipal bond yield", "Monthly (average of daily)"),
    ("muni_m", "Municipal bond yield, monthly average", "Municipal bond yield", "Monthly (average of daily)"),
    ("muni_points", "Municipal bond yield, % points", "Municipal bond yield", "Monthly (average of daily)"),
    ("muni_6m", "Municipal bond yield, 6-month lag", "Municipal bond yield", "Monthly (average of daily)"),
    ("FEDFUNDS", "Federal funds rate", "Policy interest rate", "Not stated"),
    ("FED_lag6", "Federal funds rate, 6-month lag", "Policy interest rate", "Not stated"),
    ("riskprem", "Bank lending rate minus T-bill rate", "Financial / credit conditions", "Not stated"),
    ("popestimate", "Population estimate", "Population", "Annual estimates"),
    ("internetuser", "Internet users", "Internet use", "Yearly, 2008-2016"),
    ("internetuserprop", "Internet users, share", "Internet use", "Yearly, 2008-2016"),
    ("dem", "Democratic vote share", "Political", "Election years 2008, 2012, 2016"),
    ("rep", "Republican vote share", "Political", "Election years 2008, 2012, 2016"),
    ("red", "Republican-majority state dummy", "Political", "Election years 2008, 2012, 2016"),
    ("christianity", "Share Christian", "Religion", "Time-invariant"),
    ("religiousity", "Share believing in God", "Religion", "Time-invariant"),
    ("loan_vol", "LendingClub loan volume in state", "P2P loan volume", "Monthly"),
    ("loan_vol6m", "LendingClub loan volume in state, 6 months", "P2P loan volume", "Monthly"),
]


# ---------------------------------------------------------------------------
# 2. Profile the series themselves
# ---------------------------------------------------------------------------

def profile_baumohl():
    """Period, frequency and units of each Baumoehl series as fetched."""
    vals = pd.read_csv(HERE / "baumohl_mevs_monthly.csv", parse_dates=["month"], index_col="month")
    meta = pd.read_csv(HERE / "baumohl_mevs_metadata.csv").set_index("baumohl_symbol")
    rows = []
    for sym, desc, concept, sid in BAUMOHL:
        s = vals[sym].dropna() if sym in vals else pd.Series(dtype=float)
        m = meta.loc[sym] if sym in meta.index else None
        rows.append({
            "Variable": sym, "Description": desc, "Concept": concept, "Series ID": sid,
            "Level": "National (platform level for CD)" if sym == "CD" else "National",
            "Frequency": m["frequency"] if m is not None else ("Monthly" if sym == "RD" else "Monthly (built)"),
            "Units": m["units"] if m is not None else "",
            "Paper period": f"{BAUMOHL_PAPER_PERIOD[0]} to {BAUMOHL_PAPER_PERIOD[1]}",
            "Fetched from": s.index.min().strftime("%Y-%m") if len(s) else "not fetched",
            "Fetched to": s.index.max().strftime("%Y-%m") if len(s) else "not fetched",
            "FRED series available to": m["observation_end"] if m is not None else "",
        })
    return pd.DataFrame(rows)


def profile_nigmonov(chunksize=40_000):
    """Period and level (state vs national) of each MEV column in the Nigmonov file.

    Only the distinct (state, month, value) combinations are kept, so memory
    stays small. The month used is the file's `last_date`, the month each
    stored MEV value refers to.
    """
    cols = ["addr_state", "last_date"] + [v for v, _, _, _ in NIGMONOV]
    parts = []
    reader = pd.read_stata(NIG_DTA, columns=cols, iterator=True, chunksize=chunksize,
                           convert_categoricals=False)
    for chunk in reader:
        parts.append(chunk.drop_duplicates())
        if len(parts) >= 20:                       # compact periodically
            parts = [pd.concat(parts).drop_duplicates()]
    u = pd.concat(parts).drop_duplicates()
    u["month"] = pd.to_datetime(u["last_date"]).dt.to_period("M")
    u["year"] = u["month"].dt.year

    rows = []
    for var, desc, concept, freq in NIGMONOV:
        d = u[["addr_state", "month", "year", var]].dropna().drop_duplicates(["addr_state", "month"])
        # Level: does the value differ across states in the same month?
        n_states_vals = d.groupby("month")[var].nunique()
        level = "State" if (n_states_vals > 1).mean() > 0.5 else "National"
        rows.append({
            "Variable": var, "Description": desc, "Concept": concept, "Level": level,
            "Frequency (Data in Brief)": freq,
            "From": str(d["month"].min()), "To": str(d["month"].max()),
            "States": d["addr_state"].nunique(),
        })
    return pd.DataFrame(rows)


def profile_yours():
    """Your series, with the MLP inputs' actual period read from file."""
    df = pd.DataFrame(YOURS, columns=["Series", "Description", "Concept", "Level",
                                      "Frequency", "Source", "Runs"])
    # National LR/RF/Exp01 series: fetch window from merge_mevs.py / mev_features.py
    df["Values from"] = "2006-09"      # earliest fetch (Exp01)
    df["Values to"] = "2017-12"        # latest fetch (merge_mevs.py)
    # MLP inputs: read the real ranges
    ur = pd.read_csv(MLP_INPUTS / "state_mev_raw_UR.csv")
    hpi = pd.read_csv(MLP_INPUTS / "state_mev_raw_STHPI.csv")
    nat = pd.read_csv(MLP_INPUTS / "national_mev_raw.csv")
    pop = pd.read_csv(MLP_INPUTS / "state_covariates_raw_population.csv")
    inc = pd.read_csv(MLP_INPUTS / "state_covariates_raw_income.csv")
    vote = pd.read_csv(MLP_INPUTS / "state_rep_vote_share_raw.csv")
    ranges = {
        "{ST}UR": (ur["month"].min(), ur["month"].max()),
        "{ST}STHPI": (hpi["quarter"].min(), hpi["quarter"].max()),
        "{ST}POP": (str(pop["year"].min()), str(pop["year"].max())),
        "MEHOINUS{ST}A646N": (str(inc["year"].min()), str(inc["year"].max())),
        "REP vote share": (str(vote["election_year"].min()), str(vote["election_year"].max())),
        "Believe in God share": ("2014", "2014"),
    }
    for k, (a, b) in ranges.items():
        df.loc[df["Series"] == k, ["Values from", "Values to"]] = [a, b]
    # MLP Step 3 national series were fetched separately (national_mev_raw.csv)
    df.loc[df["Series"].isin(["UNRATE", "CSUSHPISA"]), "MLP Step 3 values"] = \
        f"{nat['month'].min()} to {nat['month'].max()}"
    return df


def time_frames(yours_df):
    """One row per source / run: the period its MEVs cover."""
    mlp_issue = pd.read_csv(MLP_INPUTS / "state_mev_by_issue_month.csv")["issue_month"]
    rows = [
        ("Your runs", "LR/RF dynamic + national MEVs", "National",
         "Loans issued 2015-01 to 2016-12 (35 windows)", "Fetched 2007-01 to 2017-12"),
        ("Your runs", "Static MEV-only diagnostics", "National",
         "Loans issued 2007-06 to 2016-12", "Fetched 2007-01 to 2017-12"),
        ("Your runs", "Exp01 temporal holdout, arm C", "National",
         "Loans issued 2007-06 to 2015-03", "Fetched 2006-09 to 2015-06"),
        ("Your runs", "MLP Step 3 (national UR, HPI)", "National",
         f"Loans issued {mlp_issue.min()} to {mlp_issue.max()}",
         yours_df.loc[yours_df.Series == "UNRATE", "MLP Step 3 values"].iloc[0]),
        ("Your runs", "MLP Steps 4a, 4b (state MEVs, covariates)", "State",
         f"Loans issued {mlp_issue.min()} to {mlp_issue.max()}",
         "UR 2012-01 to 2017-12; STHPI 2012Q1 to 2017Q4"),
        ("Baumoehl et al. (2024)", "US macro sample (Table 2)", "National",
         "Lending Club loans issued from Feb-2012, ended before Mar-2020",
         f"{BAUMOHL_PAPER_PERIOD[0]} to {BAUMOHL_PAPER_PERIOD[1]} (your fetch: see Baumohl MEVs sheet)"),
    ]
    return pd.DataFrame(rows, columns=["Source", "Run / sample", "Level", "Loans", "MEV period"])


# ---------------------------------------------------------------------------
# 3. Side-by-side variables table, with candidates you have not tested
# ---------------------------------------------------------------------------

def side_by_side(y, n, b):
    """One row per concept. A Nigmonov/Baumoehl variable is a candidate when
    its concept is not in your runs at the same level (national/state)."""
    yours_keys = set(zip(y["Concept"], y["Level"]))
    concepts = list(dict.fromkeys(list(y["Concept"]) + list(n["Concept"]) + list(b["Concept"])))

    def fmt(df, name_col, level_col):
        return lambda c: "; ".join(f"{r[name_col]} ({r[level_col]})" for _, r in df[df.Concept == c].iterrows())

    fy, fn = fmt(y, "Series", "Level"), fmt(n, "Variable", "Level")
    fb = fmt(b.assign(LevelShort=b["Level"].str.split(" ").str[0]), "Variable", "LevelShort")
    rows = []
    for c in concepts:
        cands = []
        for _, r in n[n.Concept == c].iterrows():
            if (c, r["Level"]) not in yours_keys:
                cands.append(f"{r['Variable']} [N, {r['Level'].lower()}]")
        for _, r in b[b.Concept == c].iterrows():
            lvl = r["Level"].split(" ")[0]
            if (c, lvl) not in yours_keys:
                cands.append(f"{r['Variable']} [B, {lvl.lower()}]")
        rows.append({"Concept": c, "Your runs": fy(c), "Nigmonov et al.": fn(c),
                     "Baumoehl et al.": fb(c), "Not yet in your runs": "; ".join(cands)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    b = profile_baumohl()
    y = profile_yours()
    print("Reading the Nigmonov .dta in chunks (a few minutes)...")
    n = profile_nigmonov()
    sheets = {
        "Variables": side_by_side(y, n, b),
        "Time frames": pd.concat([time_frames(y), pd.DataFrame([{
            "Source": "Nigmonov et al. (2021)", "Run / sample": "P2P_Macro_Data.dta",
            "Level": "State (most variables)", "Loans": "Lending Club loans in the file",
            "MEV period": f"{n['From'].min()} to {n['To'].max()}"}])], ignore_index=True),
        "Your MEVs": y.drop(columns=["MLP Step 3 values"], errors="ignore"),
        "Nigmonov MEVs": n,
        "Baumohl MEVs": b,
    }
    out = HERE / "MEV_comparison.xlsx"
    try:
        import openpyxl  # noqa: F401
        with pd.ExcelWriter(out, engine="openpyxl") as xw:
            for name, df in sheets.items():
                df.to_excel(xw, sheet_name=name, index=False)
                ws = xw.sheets[name]
                for col in ws.columns:   # readable column widths
                    width = max(len(str(c.value or "")) for c in col)
                    ws.column_dimensions[col[0].column_letter].width = min(60, max(10, width))
                ws.freeze_panes = "B2"
        print(f"Saved {out}")
    except ImportError:
        for name, df in sheets.items():
            df.to_csv(HERE / f"MEV_comparison_{name.replace(' ', '_')}.csv", index=False)
        print(f"openpyxl not installed: saved CSVs in {HERE}")
