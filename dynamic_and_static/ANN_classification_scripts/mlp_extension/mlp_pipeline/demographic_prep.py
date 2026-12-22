"""
Step 4b inputs: the four demographic / political / religious state covariates.

build_demographic_inputs() returns ONE row per (state, issue month) with

    log_state_population         log(resident population, persons)
    log_state_median_hh_income   log(median household income, nominal $)
    state_rep_vote_share         Republican share of the presidential vote
    state_believe_in_god_share   share of adults who believe in God or a
                                 universal spirit

plus provenance columns saying WHICH reference year / election / survey
each value came from and WHEN it was published, so data.py can re-check the
no-look-ahead rule at merge time instead of trusting this module.

It is run offline, once, by prepare_state_covariate_inputs.py (it needs
network access to FRED and the Pew microdata file); the training pipeline
only ever reads the resulting CSV.

Why four variables need THREE different alignment functions
-----------------------------------------------------------
The rule is the same for all four -- "for a loan issued in month M, use the
value a lender could actually have looked up during M" -- but the variables
are published on completely different schedules, so the rule has to be
implemented three ways. Each gets its own clearly named function below
rather than one generic "join", so the difference cannot be hidden:

1. align_annual_latest_published()   population, median household income
   Annual series, each reference year published with a lag of months:
       population (Census, 1 July estimate): FRED first shows year Y's
           value around late Dec of Y to Feb of Y+1 (e.g. 2014 value:
           2015-01-26; 2015 value: 2015-12-22).
       income (Census CPS ASEC): year Y is published mid-September of Y+1
           (e.g. 2014 value: 2015-09-16).
   So the value a loan sees steps forward once a year, at a DIFFERENT month
   for each series -- a forward-fill keyed on the actual publication date,
   not on the calendar year. The dates come from ALFRED (FRED's archive of
   past releases) per state and per year, not from an assumed fixed lag.
   Rule: latest reference year whose first-release month is STRICTLY
   before M. Strict because releases land part-way through a month, and a
   loan issued earlier in that month could not have used them.

2. align_election_step_function()    Republican vote share
   Changes only every four years, and only once the result is certified,
   not on election day. States certify through late November / early
   December; the last federal deadline is the "safe harbour" date (six days
   before the Electoral College votes), and the Electoral College votes in
   mid-December (15 Dec 2008, 17 Dec 2012, 19 Dec 2016). We therefore treat
   an election as usable from the January after it (ELECTION_AVAILABLE_FROM).
   For this data set (loans issued 2015-01 .. 2016-12) that means every
   loan uses the 2012 result: the 2016 result was not certified everywhere
   until after the last issue month. So the variable is constant over time
   WITHIN this sample; the step-function is still implemented properly so
   the rule is explicit and would be right for any other date range.

3. align_time_invariant()            belief in God
   One survey (Pew Research Center 2014 Religious Landscape Study,
   fieldwork June-Sept 2014), applied to every month. There is deliberately
   NO time dimension: religiosity is a slow-moving state trait, and the
   next wave (2023-24) is far outside the sample. Documented caveat, agreed
   with the supervisor: Pew published the belief-in-God results on
   3 Nov 2015, so for loans issued Jan-Oct 2015 the exact figures were not
   yet public (a small, accepted look-ahead on a quasi-constant trait).

Value vintages (decision: use REVISED values)
---------------------------------------------
Population and income VALUES are the current FRED vintage (later revisions
included), the same choice the state UR/STHPI MEVs make. Only the TIMING
(which reference year a loan may see) comes from ALFRED's first-release
dates. Consequence to state in the methodology chapter: a loan sees the
right year, but that year's value as later revised.

Nominal, not real, income
-------------------------
MEHOINUS{ST}A646N (current dollars). The real series (A672N) is re-based
to the latest year's prices every release (currently 2025 C-CPI-U dollars),
so its values embed price data from long after the loan. Nominal also
matches annual_inc in the loan features, which is nominal.
"""

import logging
import time

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# 50 states + DC. WY has no addr_state_WY dummy (OHE reference category) but
# its loans still need covariate values.
STATES = ["AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA", "HI",
          "IA", "ID", "IL", "IN", "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN",
          "MO", "MS", "MT", "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH",
          "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA",
          "WI", "WV", "WY"]

# Pew labels states by full name; the loan data uses postal codes.
STATE_NAME_TO_CODE = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL",
    "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
    "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI",
    "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
    "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ",
    "New Mexico": "NM", "New York": "NY", "North Carolina": "NC", "North Dakota": "ND",
    "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN",
    "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}
assert sorted(STATE_NAME_TO_CODE.values()) == sorted(STATES)

# FRED series-ID patterns (all 51 verified to exist in Part 0).
FRED_POPULATION = "{s}POP"                 # annual, thousands of persons
FRED_MEDIAN_INCOME = "MEHOINUS{s}A646N"    # annual, current (nominal) dollars

# First month in which each presidential result counts as certified and
# usable (see module docstring, point 2). Only elections that can matter for
# 2007-2016 issue months are listed; a missing election raises, never guesses.
ELECTION_AVAILABLE_FROM = {2008: "2009-01", 2012: "2013-01", 2016: "2017-01"}

# ALFRED is only queried for releases from this date on; it keeps the
# responses small (population vintages go back decades). Every reference
# year we actually use is first released well after it (asserted below).
ALFRED_REALTIME_START = "2012-01-01"


# ---------------------------------------------------------------------------
# Fetching (network) -- FRED values + ALFRED first-release dates
# ---------------------------------------------------------------------------

def _retry(fn, *args, tries=5, **kwargs):
    """FRED allows ~120 requests/min; back off and retry instead of dying."""
    for i in range(tries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:   # fredapi raises plain ValueError/HTTPError
            if i == tries - 1:
                raise
            wait = 5 * (i + 1)
            log.warning("FRED call failed (%s); retrying in %ds", e, wait)
            time.sleep(wait)


def fetch_annual_state_series(fred, pattern, obs_start="2010-01-01", obs_end="2017-12-31"):
    """
    For each state, fetch an annual FRED series and the date each reference
    year was FIRST published.

    Returns (values, first_release): two DataFrames, index = reference year
    (int), columns = state codes. values holds the CURRENT vintage (revised
    values -- see module docstring); first_release holds Timestamps.
    """
    values, first_release = {}, {}
    for s in STATES:
        sid = pattern.format(s=s)
        v = _retry(fred.get_series, sid, observation_start=obs_start, observation_end=obs_end)
        v.index = pd.to_datetime(v.index).year
        values[s] = v

        rel = _retry(fred.get_series_all_releases, sid, realtime_start=ALFRED_REALTIME_START)
        rel["date"] = pd.to_datetime(rel["date"])
        rel["realtime_start"] = pd.to_datetime(rel["realtime_start"])
        first = rel.groupby(rel["date"].dt.year)["realtime_start"].min()
        first_release[s] = first
        log.info("fetched %s: %d values, %d reference years with release dates",
                 sid, len(v), len(first))
    return pd.DataFrame(values).sort_index(), pd.DataFrame(first_release).sort_index()


# ---------------------------------------------------------------------------
# Loading the two non-FRED sources (local files)
# ---------------------------------------------------------------------------

def load_rep_vote_share(mit_csv_path, years=(2008, 2012, 2016)):
    """
    Republican share of the presidential vote per (election year, state), from
    MIT Election Data and Science Lab, "U.S. President 1976-2024" (Harvard
    Dataverse doi:10.7910/DVN/42MVDX, CC0).

    Share = votes for candidates whose party_simplified is REPUBLICAN divided
    by the state's total presidential votes (all candidates, incl. third
    parties and write-ins) -- i.e. the familiar "Romney won 72.8% in Utah"
    figure, not a two-party share.

    Returns DataFrame: index = election year, columns = state codes.
    """
    d = pd.read_csv(mit_csv_path)
    d = d[d["year"].isin(years)]
    rep = d[d["party_simplified"] == "REPUBLICAN"].groupby(["year", "state_po"])["candidatevotes"].sum()
    # totalvotes is repeated on every candidate row of a state; check it is
    # consistent before taking one copy.
    tot_nuniq = d.groupby(["year", "state_po"])["totalvotes"].nunique()
    if (tot_nuniq != 1).any():
        raise ValueError(f"inconsistent totalvotes in {mit_csv_path}: {tot_nuniq[tot_nuniq != 1]}")
    tot = d.groupby(["year", "state_po"])["totalvotes"].first()
    share = (rep / tot).unstack("state_po")
    missing = [(y, s) for y in years for s in STATES
               if y not in share.index or s not in share.columns or pd.isna(share.at[y, s])]
    if missing:
        raise ValueError(f"No Republican vote share for {missing[:10]}")
    return share[STATES]


def load_religiosity_from_pew_sav(sav_path):
    """
    Share of adults who believe in God or a universal spirit, per state, from
    the Pew Research Center 2014 Religious Landscape Study microdata
    (35,071 respondents, at least 300 in every state and DC).

    Question QG1 "Do you believe in God or a universal spirit?"
      1 Yes, 2 No, 3 (VOL) Other, 9 (VOL) Don't know/Refused.
    Share = WEIGHTED fraction answering Yes, with No / Other / DK all kept in
    the denominator (Pew's own reporting convention). Weighted by WEIGHT,
    the survey's national weight. National result 88.6% matches Pew's
    published 89%, which validates the variable/weight choice.

    With ~300 respondents in small states the sampling error is roughly
    +/- 4-6 percentage points; that noise is inherent in the source.

    Needs pyreadstat (only for this offline prep step, not for training).
    Returns DataFrame indexed by state code: believe_in_god_share, n_respondents.
    """
    import pyreadstat

    df, meta = pyreadstat.read_sav(sav_path, usecols=["state", "WEIGHT", "qg1"])
    names = meta.variable_value_labels["state"]
    df["code"] = df["state"].map(names).map(STATE_NAME_TO_CODE)
    if df["code"].isna().any():
        raise ValueError(f"Unmapped Pew state codes: {sorted(df.loc[df['code'].isna(), 'state'].unique())}")
    if df["qg1"].isna().any():
        raise ValueError("QG1 has missing values -- it was expected to be asked of everyone")

    out = df.groupby("code").apply(lambda g: pd.Series({
        "believe_in_god_share": float(np.average(g["qg1"] == 1, weights=g["WEIGHT"])),
        "n_respondents": int(len(g)),
    }))
    out["n_respondents"] = out["n_respondents"].astype(int)
    missing = sorted(set(STATES) - set(out.index))
    if missing:
        raise ValueError(f"Pew file has no respondents for {missing}")
    return out.loc[STATES]


# ---------------------------------------------------------------------------
# The three alignment rules (see module docstring for WHY they differ)
# ---------------------------------------------------------------------------

def align_annual_latest_published(values, first_release, issue_months, name):
    """
    Rule 1 -- annual forward-fill keyed on publication date.

    For every (state, issue month M): the latest reference year Y whose
    first-release month is STRICTLY before M. The release date is looked up
    per state and per year (ALFRED), not assumed to be a fixed lag.

    Returns a long DataFrame: state, issue_month, <name>, <name>_ref_year,
    <name>_release_month.
    """
    rows = []
    for m_str in sorted(issue_months):
        m = pd.Period(m_str, freq="M")
        for s in STATES:
            rel = first_release[s].dropna()
            rel_month = rel.dt.to_period("M")
            usable = rel_month[rel_month < m]
            if usable.empty:
                raise ValueError(f"{name}: no {s} value published before {m}")
            year = int(usable.index.max())
            # Guard for the ALFRED_REALTIME_START clip: a year first seen on
            # exactly the clip date may really be older (its true first
            # release is hidden), so it cannot be trusted as a release date.
            if rel[year] <= pd.Timestamp(ALFRED_REALTIME_START):
                raise ValueError(f"{name}: {s} year {year} release date is clipped by "
                                 f"ALFRED_REALTIME_START; move it earlier")
            if year not in values.index or pd.isna(values.at[year, s]):
                raise ValueError(f"{name}: {s} has a release date for {year} but no value")
            rows.append({"state": s, "issue_month": str(m),
                         name: float(values.at[year, s]),
                         f"{name}_ref_year": year,
                         f"{name}_release_month": str(rel_month[year])})
    return pd.DataFrame(rows)


def align_election_step_function(rep_share, issue_months):
    """
    Rule 2 -- step function that jumps only when an election is certified.

    For every (state, issue month M): the most recent election whose result
    is usable from ELECTION_AVAILABLE_FROM[year] <= M.
    Returns: state, issue_month, state_rep_vote_share, election_year,
    election_available_month.
    """
    avail = {y: pd.Period(p, freq="M") for y, p in ELECTION_AVAILABLE_FROM.items()}
    rows = []
    for m_str in sorted(issue_months):
        m = pd.Period(m_str, freq="M")
        usable = [y for y, p in avail.items() if p <= m]
        if not usable:
            raise ValueError(f"No certified election before {m}; extend ELECTION_AVAILABLE_FROM")
        year = max(usable)
        if year not in rep_share.index:
            raise ValueError(f"Election {year} missing from the vote-share table")
        for s in STATES:
            rows.append({"state": s, "issue_month": str(m),
                         "state_rep_vote_share": float(rep_share.at[year, s]),
                         "election_year": year,
                         "election_available_month": str(avail[year])})
    return pd.DataFrame(rows)


def align_time_invariant(religiosity, issue_months):
    """
    Rule 3 -- no time dimension: the same 2014 value for every issue month.

    Implemented as an explicit broadcast (rather than a state-only join at
    merge time) so the output table has the same (state, issue_month) shape
    as the other covariates and data.py needs only one lookup.
    """
    rows = []
    for m_str in sorted(issue_months):
        for s in STATES:
            rows.append({"state": s, "issue_month": str(pd.Period(m_str, freq="M")),
                         "state_believe_in_god_share":
                             float(religiosity.at[s, "believe_in_god_share"]),
                         "religiosity_source": "Pew RLS 2014 (fieldwork 2014-06..09)"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def build_demographic_inputs(issue_months, population, population_release,
                             income, income_release, rep_share, religiosity):
    """
    Combine the four covariates into one (state, issue_month) table.

    Takes already-loaded inputs (see fetch_* / load_* above) so the alignment
    logic can be tested without network access.

    Logs are taken here, on the raw levels, and nowhere else:
      * population arrives in THOUSANDS of persons -> x1000 first, so the
        column really is log(persons);
      * income is in dollars.
    Both are then standardised by the train-only scaler like every other
    numeric feature, so the log base is irrelevant to the model.
    """
    pop = align_annual_latest_published(population, population_release, issue_months, "population")
    inc = align_annual_latest_published(income, income_release, issue_months, "income")
    rep = align_election_step_function(rep_share, issue_months)
    rel = align_time_invariant(religiosity, issue_months)

    out = (pop.merge(inc, on=["state", "issue_month"])
              .merge(rep, on=["state", "issue_month"])
              .merge(rel, on=["state", "issue_month"]))
    if len(out) != len(STATES) * len(set(issue_months)):
        raise AssertionError(f"covariate table has {len(out)} rows, expected "
                             f"{len(STATES) * len(set(issue_months))}")

    out["log_state_population"] = np.log(out["population"] * 1000.0)
    out["log_state_median_hh_income"] = np.log(out["income"])
    cols = ["state", "issue_month",
            "log_state_population", "log_state_median_hh_income",
            "state_rep_vote_share", "state_believe_in_god_share",
            # provenance -- re-checked by data.merge_demographic_covariates
            "population", "population_ref_year", "population_release_month",
            "income", "income_ref_year", "income_release_month",
            "election_year", "election_available_month", "religiosity_source"]
    out = out[cols].sort_values(["issue_month", "state"]).reset_index(drop=True)
    value_cols = cols[2:6]
    if out[value_cols].isna().any().any() or not np.isfinite(out[value_cols].to_numpy()).all():
        raise AssertionError("non-finite values in the covariate table")
    return out
