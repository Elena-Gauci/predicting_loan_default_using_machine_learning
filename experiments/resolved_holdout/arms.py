"""
Feature arms for the resolved holdout (RQ4, RQ5).

  A          the 133 borrower features of the 70% file (Mizzi's feature set,
             including the 50 addr_state_* dummies, WY = reference)
  B          A + issue_month_ordinal (months since 2007-01)
  C          A + 13 national MEVs, transformed as CONTEXT.md 13.1, each used once
             published (config mev.timing "publication": CSUSHPISA M-2, GDPC1 latest
             published quarter, the other eleven M-1); "lag" = the pre-2026-12-08 rule
  D          A + the five state MEVs of experiments/common/state_mev.py (the
             addr_state_* dummies are already in A)                       -- H4.3
  D_placebo  as D, with the five values taken from another state: one permutation
             of the 51 areas per issue month, all series together (seed 935) -- H4.3

Arms D and D_placebo stop with "H4.3 on hold" if config `state_mev.enabled` is
false or `state_mev.series` is empty.

MEV leakage guard: the MEV month used for a loan must be strictly before its
issue month. Checked explicitly in `mev_lag_guard` (unit-tested with a
synthetic leak), never assumed.
"""

import numpy as np
import pandas as pd

import common as C

ARMS_ENABLED = ["A", "B", "C"]
ARMS_STATE = ["D", "D_placebo"]
ALL_ARMS = ARMS_ENABLED + ARMS_STATE
H44_MESSAGE = "H4.3 on hold: state MEV set not finalised"


class H44OnHold(SystemExit):
    """Raised for arm D / D_placebo while state MEVs are disabled (a clean stop, not a crash)."""


def check_arm_allowed(arm, cfg):
    """Stops for D / D_placebo unless state MEVs are enabled AND a series list is given."""
    if arm not in ALL_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ALL_ARMS}")
    if arm in ARMS_STATE:
        sm = cfg["state_mev"]
        if not sm.get("enabled", False):
            raise H44OnHold(f"{H44_MESSAGE} (state_mev.enabled is false; arm {arm} not built).")
        if not sm.get("series"):
            raise H44OnHold(f"{H44_MESSAGE} (state_mev.series is empty; arm {arm} not built).")


# --------------------------------------------------------------------------
# National MEVs
# --------------------------------------------------------------------------
def mev_lag_guard(issue_month, mev_month):
    """Raises unless every MEV month is strictly before the loan's issue month."""
    issue_month = pd.PeriodIndex(issue_month, freq="M")
    mev_month = pd.PeriodIndex(mev_month, freq="M")
    bad = ~(mev_month < issue_month)
    if bad.any():
        raise AssertionError(f"MEV leakage guard failed: {int(bad.sum())} row(s) use an MEV month that is not "
                             "strictly before the issue month.")


def load_cached_mev_table(cfg):
    """Transformed national MEV table (13 series), indexed by month (Period)."""
    t = pd.read_csv(C.repo_path(cfg["inputs"]["mev_transformed_csv"]))
    t = t.rename(columns={t.columns[0]: "month"})
    t["month"] = pd.PeriodIndex(t["month"], freq="M")
    return t.set_index("month")


def national_mev_table_path(cfg):
    """Repo-relative path of the national MEV table arm C reads under the configured timing."""
    if cfg["mev"].get("timing", "lag") == "publication":
        return cfg["inputs"]["mev_issue_month_csv"]
    return cfg["inputs"]["mev_transformed_csv"] if cfg["mev"]["source"] == "cached" else "live FRED/Yahoo"


def load_issue_month_mev_table(cfg):
    """Publication-timed national MEV table: values and source periods, indexed by issue month."""
    t = pd.read_csv(C.repo_path(cfg["inputs"]["mev_issue_month_csv"]))
    t["issue_month"] = pd.PeriodIndex(t["issue_month"], freq="M")
    return t.set_index("issue_month")


def national_mev_block_publication(issue_month, cfg, table=None):
    """(n x 13) MEV values for each loan, read by issue month from the publication-timed table.

    The table records the source period of every value (src_<SERIES>: a month, or a quarter for
    GDPC1). The leakage guard is re-applied here from those columns: every source period must end
    strictly before the issue month. Raises on a missing issue month or NaN (never imputes).
    """
    issue_month = pd.PeriodIndex(issue_month, freq="M")
    if table is None:
        table = load_issue_month_mev_table(cfg)
    series = [c for c in table.columns if not c.startswith("src_")]
    months = pd.PeriodIndex(sorted(set(issue_month)), freq="M")
    missing = months.difference(table.index)
    if len(missing):
        raise KeyError(f"National MEV table has no row for issue month(s) {list(missing[:5])}")
    for s in series:
        src = table.loc[months, f"src_{s}"].astype(str)
        freq = "Q" if src.str.contains("Q").all() else "M"
        src_end = pd.PeriodIndex(src, freq=freq)
        if freq == "Q":
            src_end = src_end.asfreq("M", how="end")
        mev_lag_guard(months, src_end)
    vals = table.loc[issue_month, series]
    if vals.isna().any().any():
        raise ValueError(f"NaN MEV values for columns {vals.columns[vals.isna().any()].tolist()}; refusing to impute")
    return vals.to_numpy(np.float32), series


def national_mev_block(issue_month, cfg, table=None, lag=None):
    """(n x 13) national MEV values for each loan.

    Timing "publication" (config default): see national_mev_block_publication. An explicit `lag`
    argument always selects the "lag" rule below (used by the leakage test).

    Timing "lag": values looked up at issue month - lag.

    source "cached": the transformed table cached by the short-term analysis
    (same transforms as merge_mevs.py); source "live": refetched via
    experiments/common/mev_features.merge_national_mevs (network).
    Raises on a missing or NaN month (never imputes).
    """
    if lag is None and cfg["mev"].get("timing", "lag") == "publication":
        return national_mev_block_publication(issue_month, cfg, table)
    lag = int(cfg["mev"]["lag_months"] if lag is None else lag)
    issue_month = pd.PeriodIndex(issue_month, freq="M")
    src = issue_month - lag
    mev_lag_guard(issue_month, src)
    if cfg["mev"]["source"] == "live" and table is None:
        from experiments.common.mev_features import merge_national_mevs
        df = pd.DataFrame({"issue_d": issue_month.strftime("%b-%Y")})
        out, cols = merge_national_mevs(df, issue_d_col="issue_d", lag_months=lag,
                                        fetch_start=cfg["mev"]["live_fetch_start"],
                                        fetch_end=cfg["mev"]["live_fetch_end"])
        return out[cols].to_numpy(np.float32), cols
    if table is None:
        table = load_cached_mev_table(cfg)
    missing = sorted(set(src) - set(table.index))
    if missing:
        raise KeyError(f"MEV table has no row for lag month(s) {missing[:5]}")
    vals = table.reindex(src)
    if vals.isna().any().any():
        raise ValueError(f"NaN MEV values for columns {vals.columns[vals.isna().any()].tolist()}; refusing to impute")
    return vals.to_numpy(np.float32), list(table.columns)


# --------------------------------------------------------------------------
# State MEVs (H4.3): shared lookup in experiments/common/state_mev.py
# --------------------------------------------------------------------------
def state_mev_block(issue_month, addr_state, cfg, table=None, placebo=False):
    """(n x 5) state MEV values for each loan, from the shared publication-timed table.

    Placebo: within each issue month one permutation of the 51 areas, applied to all
    five series together (seed state_mev.placebo_seed; same map as the dynamic design
    and the MLP). The table's source periods are re-checked against the issue month
    by experiments.common.state_mev.load_state_mev_table.
    """
    check_arm_allowed("D_placebo" if placebo else "D", cfg)
    from experiments.common import state_mev as SM
    if list(cfg["state_mev"]["series"]) != SM.STATE_MEV_FEATURES:
        raise ValueError(f"state_mev.series {cfg['state_mev']['series']} differs from the shared set "
                         f"{SM.STATE_MEV_FEATURES}")
    if table is None:
        table = SM.load_state_mev_table(C.repo_path(cfg["inputs"]["state_mev_csv"]))
    return SM.state_mev_values(issue_month, addr_state, table, placebo=placebo,
                               seed=int(cfg["state_mev"]["placebo_seed"]))


# --------------------------------------------------------------------------
# Building an arm's matrix from the prep cache
# --------------------------------------------------------------------------
def build_arm_matrix(arrays, meta, split, arm, cfg):
    """X for one split ('train'/'test') and arm, from the cached blocks; returns (X, column names)."""
    check_arm_allowed(arm, cfg)
    X = arrays[f"X_{split}_A"]
    cols = list(meta["base_feature_cols"])
    if arm == "A":
        out = X
    elif arm == "B":
        out = np.hstack([X, arrays[f"ordinal_{split}"].reshape(-1, 1)])
        cols = cols + ["issue_month_ordinal"]
    elif arm == "C":
        out = np.hstack([X, arrays[f"mev_{split}"]])
        cols = cols + list(meta["mev_cols"])
    else:  # D / D_placebo: blocks built at prep (state_mev_block)
        key = "state_mev" if arm == "D" else "state_mev_placebo"
        out = np.hstack([X, arrays[f"{key}_{split}"]])
        cols = cols + list(meta["state_mev_cols"])
    C.assert_no_leak(cols)
    return out.astype(np.float32, copy=False), cols
