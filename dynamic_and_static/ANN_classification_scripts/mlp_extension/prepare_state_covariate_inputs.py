"""
Build the Step 4b state-covariate table (run ONCE, offline, before Step 4b).

Writes into inputs/ (next to this script, unless --out-dir is given):
    state_covariates_by_issue_month.csv   one row per (state, issue month):
        log_state_population, log_state_median_hh_income,
        state_rep_vote_share, state_believe_in_god_share
        + provenance columns (reference year, release month, election year)
    state_covariates_raw_population.csv    FRED {ST}POP values (thousands)
    state_covariates_raw_income.csv        FRED MEHOINUS{ST}A646N values ($)
    state_covariates_release_dates.csv     ALFRED first-release date per
                                           (series, state, reference year)
    state_rep_vote_share_raw.csv           MIT Election Lab REP share, 2008-2016
    state_religiosity_pew2014.csv          Pew 2014 RLS state aggregates
                                           (51 rows -- derived statistics only;
                                           the microdata itself is NOT copied)
    MANIFEST_state_covariates.json         sources, versions, rules, run time

All the timing/alignment logic lives in mlp_pipeline/demographic_prep.py;
this script only fetches, calls it, and writes files. The GPU machine never
runs this script -- it just needs the resulting inputs/ folder.

Requirements beyond the training environment (this machine only):
  * FRED_API_KEY environment variable (same as prepare_state_mev_inputs.py)
  * pyreadstat, to read the Pew .sav file -- ONLY if the Pew aggregate CSV
    is not already present in --out-dir (it is reused if it is)
  * network access to api.stlouisfed.org and dataverse.harvard.edu

The Pew microdata is licensed by Pew Research Center for research use and
must not be redistributed, so keep the .sav OUT of git; only the 51-row
aggregate this script writes is meant to travel with the pipeline.

Usage (PowerShell, from this folder, conda env active):
    $env:FRED_API_KEY = "your-key"
    python prepare_state_covariate_inputs.py
    python prepare_state_covariate_inputs.py --pew-sav "D:\\path\\to\\RLS2014.sav"
"""

import argparse
import datetime as dt
import glob
import json
import logging
import os
import urllib.request

import pandas as pd

from mlp_pipeline.demographic_prep import (
    ALFRED_REALTIME_START, ELECTION_AVAILABLE_FROM, FRED_MEDIAN_INCOME, FRED_POPULATION,
    STATES, build_demographic_inputs, fetch_annual_state_series, load_rep_vote_share,
    load_religiosity_from_pew_sav)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_PEW_GLOB = os.path.join(REPO, "Pew-Research-Center-2014-U.S.-Religious-Landscape-Study",
                                "Dataset - *.sav")

# MIT Election Lab "U.S. President 1976-2024", Harvard Dataverse, CC0.
# The file id is pinned so a later dataset version cannot silently change
# the numbers; the version actually downloaded is recorded in the manifest.
MIT_DATASET_DOI = "doi:10.7910/DVN/42MVDX"
MIT_FILE_ID = 13887042          # 1976-2024-president.csv (dataset version 10.1)

PEW_AGG_FILE = "state_religiosity_pew2014.csv"

# Dataverse answers 403 to urllib's default "Python-urllib" User-Agent.
_HTTP_HEADERS = {"User-Agent": "p2p-loan-dissertation/prepare_state_covariate_inputs"}


def _http_get(url):
    req = urllib.request.Request(url, headers=_HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def download_mit_president_csv(dest):
    """Download the MIT file once; return (path, dataset version string)."""
    meta_url = f"https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId={MIT_DATASET_DOI}"
    v = json.loads(_http_get(meta_url))["data"]["latestVersion"]
    version = f"{v['versionNumber']}.{v['versionMinorNumber']}"
    file_ids = [f["dataFile"]["id"] for f in v["files"]]
    if MIT_FILE_ID not in file_ids:
        raise SystemExit(f"MIT file id {MIT_FILE_ID} is no longer in dataset version {version}; "
                         "check the Dataverse page and update MIT_FILE_ID.")
    with open(dest, "wb") as f:
        f.write(_http_get(f"https://dataverse.harvard.edu/api/access/datafile/{MIT_FILE_ID}"))
    return dest, version


def read_issue_months(out_dir):
    """Every distinct issue month across the 105 prepared issue_d files."""
    months = set()
    for f in glob.glob(os.path.join(out_dir, "issue_d", "*.csv")):
        months |= set(pd.read_csv(f)["issue_d"].astype(str))
    if not months:
        raise SystemExit(f"No issue_d files in {out_dir}/issue_d -- run prepare_state_mev_inputs.py first.")
    return months


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "inputs"))
    ap.add_argument("--pew-sav", default=None,
                    help="Pew 2014 RLS .sav file (default: the copy in the repo root folder). "
                         "Not needed if inputs/state_religiosity_pew2014.csv already exists.")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    api_key = os.environ.get("FRED_API_KEY", "").strip()   # the key may carry stray spaces
    if not api_key:
        raise SystemExit('FRED_API_KEY is not set. In PowerShell: $env:FRED_API_KEY = "your-key"')
    from fredapi import Fred
    fred = Fred(api_key=api_key)

    out = args.out_dir
    issue_months = read_issue_months(out)
    print(f"{len(issue_months)} issue months: {min(issue_months)} .. {max(issue_months)}")

    # --- 1. MIT election returns (first: fails fast, before slow FRED calls)
    raw_mit = os.path.join(out, "_mit_1976_2024_president.csv")
    _, mit_version = download_mit_president_csv(raw_mit)
    rep = load_rep_vote_share(raw_mit)
    rep.to_csv(os.path.join(out, "state_rep_vote_share_raw.csv"), index_label="election_year")
    os.remove(raw_mit)   # keep only the 3 x 51 values we use

    # --- 2. FRED annual series + ALFRED release dates ----------------------
    pop, pop_rel = fetch_annual_state_series(fred, FRED_POPULATION)
    inc, inc_rel = fetch_annual_state_series(fred, FRED_MEDIAN_INCOME)
    pop.to_csv(os.path.join(out, "state_covariates_raw_population.csv"), index_label="year")
    inc.to_csv(os.path.join(out, "state_covariates_raw_income.csv"), index_label="year")
    rel_long = pd.concat([
        pop_rel.stack().rename("first_release").reset_index().assign(series=FRED_POPULATION),
        inc_rel.stack().rename("first_release").reset_index().assign(series=FRED_MEDIAN_INCOME)])
    rel_long.columns = ["year", "state", "first_release", "series"]
    rel_long.to_csv(os.path.join(out, "state_covariates_release_dates.csv"), index=False)

    # --- 3. Pew religiosity (reuse the aggregate if already built) ---------
    agg_path = os.path.join(out, PEW_AGG_FILE)
    sav = args.pew_sav or next(iter(glob.glob(DEFAULT_PEW_GLOB)), None)
    if sav and os.path.exists(sav):
        relig = load_religiosity_from_pew_sav(sav)
        relig.to_csv(agg_path, index_label="state")
        pew_source = os.path.basename(sav)
    elif os.path.exists(agg_path):
        relig = pd.read_csv(agg_path, index_col="state")
        pew_source = f"reused existing {PEW_AGG_FILE}"
    else:
        raise SystemExit("Pew 2014 RLS .sav not found and no existing aggregate -- pass --pew-sav.")

    # --- 4. Align + write ----------------------------------------------------
    table = build_demographic_inputs(issue_months, pop, pop_rel, inc, inc_rel, rep, relig)
    table.to_csv(os.path.join(out, "state_covariates_by_issue_month.csv"), index=False)
    print(f"state_covariates_by_issue_month.csv: {len(table)} rows, 0 missing values")

    # Which reference years / elections actually got used -- the quick
    # sanity view for the methodology chapter.
    used = (table.groupby("issue_month")
                 .agg(population_ref_year=("population_ref_year", "max"),
                      income_ref_year=("income_ref_year", "max"),
                      election_year=("election_year", "max")))
    print(used.to_string())

    manifest = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "issue_months": sorted(issue_months),
        "sources": {
            "population": {"fred_pattern": FRED_POPULATION, "units": "thousands of persons",
                           "values": "current FRED vintage (revised)",
                           "timing": "ALFRED first-release date per state/year, "
                                     f"releases since {ALFRED_REALTIME_START}"},
            "median_household_income": {"fred_pattern": FRED_MEDIAN_INCOME,
                                        "units": "current (nominal) dollars",
                                        "values": "current FRED vintage (revised)",
                                        "timing": "ALFRED first-release date per state/year"},
            "rep_vote_share": {"source": "MIT Election Data and Science Lab, U.S. President 1976-2024",
                               "doi": MIT_DATASET_DOI, "file_id": MIT_FILE_ID,
                               "dataset_version": mit_version, "license": "CC0 1.0",
                               "definition": "REPUBLICAN candidatevotes / totalvotes"},
            "believe_in_god_share": {"source": "Pew Research Center 2014 Religious Landscape Study",
                                     "file": pew_source,
                                     "definition": "weighted (WEIGHT) share answering Yes to QG1 "
                                                   "'Do you believe in God or a universal spirit?'",
                                     "published": "2015-11-03 (accepted look-ahead for "
                                                  "2015-01..2015-10 issue months)"},
        },
        "alignment_rules": {
            "log_state_population / log_state_median_hh_income":
                "latest reference year first released STRICTLY before the issue month",
            "state_rep_vote_share": {"rule": "latest election with available month <= issue month",
                                     "available_from": ELECTION_AVAILABLE_FROM},
            "state_believe_in_god_share": "time-invariant (same value every month)",
        },
        "states": STATES,
    }
    with open(os.path.join(out, "MANIFEST_state_covariates.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Done -> {out}")


if __name__ == "__main__":
    main()
