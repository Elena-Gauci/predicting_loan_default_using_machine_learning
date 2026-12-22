"""
Resolved holdout, leakage checks:
  * no id, issue_d, y_*, mob_*, flag_*, post_* (or loan_status, term) column can
    enter X, for any arm (A, B, C, D, D_placebo) and either target;
  * the real source header gives exactly the 133 borrower features;
  * the MEV lag guard catches a synthetic leak (MEV month = issue month), and
    the cached table passes for every month of the population with lag 1;
  * state MEVs (arm D): the shared table's source periods all end before the
    issue month, a planted leak is caught, and the placebo is a joint
    within-month permutation (same values per month, all five series moved together).

Run: python experiments/tests/test_resolved_leakage.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resolved_holdout"))
import common as C  # noqa: E402
import arms as A    # noqa: E402

FORBIDDEN = ["id", "issue_d", "loan_status", "term", "term_months", "y_default", "y_early12",
             "y_early12_min", "y_early12_max", "mob_at_chargeoff", "mob_at_chargeoff_min",
             "mob_at_chargeoff_max", "flag_capped_primary", "flag_timing_inconsistent",
             "post_last_pymnt_d", "post_raw_loan_status", "split", "split_sensitivity"]


def test_feature_filter_synthetic():
    """feature_columns drops every forbidden name, keeps ordinary features."""
    cols = ["loan_amnt", "int_rate", "addr_state_CA"] + FORBIDDEN
    feats = C.feature_columns(cols)
    for c in FORBIDDEN:
        assert c not in feats, c
    assert {"loan_amnt", "int_rate", "addr_state_CA"} <= set(feats)
    try:
        C.assert_no_leak(["loan_amnt", "y_early12"])
    except AssertionError:
        pass
    else:
        raise AssertionError("assert_no_leak missed y_early12")


def test_real_header():
    """Real 70% file: 133 features, none forbidden, 50 addr_state dummies."""
    cfg = C.load_config()
    header = pd.read_csv(C.repo_path(cfg["inputs"]["source_csv"]), nrows=0).columns
    feats = C.feature_columns(header)
    assert len(feats) == 133, len(feats)
    assert sum(c.startswith("addr_state_") for c in feats) == 50
    assert not set(feats) & set(FORBIDDEN)


def _synthetic_cache(n=20):
    """A tiny prep cache with the real feature names."""
    cfg = C.load_config()
    header = pd.read_csv(C.repo_path(cfg["inputs"]["source_csv"]), nrows=0).columns
    feats = C.feature_columns(header)
    rng = np.random.default_rng(0)
    arrays, meta = {}, {"base_feature_cols": feats, "mev_cols": ["UNRATE", "NFCI"], "n_base_features": len(feats),
                        "state_mev_cols": ["state_ur_diff", "state_sthpi_yoy"]}
    for s in ("train", "test"):
        arrays[f"X_{s}_A"] = rng.normal(size=(n, len(feats))).astype(np.float32)
        arrays[f"ordinal_{s}"] = np.arange(n, dtype=np.float32)
        arrays[f"mev_{s}"] = rng.normal(size=(n, 2)).astype(np.float32)
        arrays[f"state_mev_{s}"] = rng.normal(size=(n, 2)).astype(np.float32)
        arrays[f"state_mev_placebo_{s}"] = rng.normal(size=(n, 2)).astype(np.float32)
    return cfg, arrays, meta


def test_arms_have_no_forbidden_columns():
    """Every enabled arm, for both targets (same X for both), passes the leak check."""
    cfg, arrays, meta = _synthetic_cache()
    for target in C.TARGETS:
        for arm in A.ALL_ARMS:
            for split in ("train", "test"):
                X, cols = A.build_arm_matrix(arrays, meta, split, arm, cfg)
                assert X.shape[1] == len(cols)
                assert not set(cols) & set(FORBIDDEN), (target, arm, set(cols) & set(FORBIDDEN))
                assert not any(str(c).startswith(C.RESOLVED_NON_FEATURE_PREFIXES) for c in cols)
    # A leak injected into the metadata is caught.
    meta_bad = dict(meta, mev_cols=["UNRATE", "y_early12"])
    try:
        A.build_arm_matrix(arrays, meta_bad, "train", "C", cfg)
    except AssertionError:
        pass
    else:
        raise AssertionError("leaked column in an arm not caught")


def test_mev_lag_guard():
    """Synthetic leak (lag 0) is caught; the real cached table passes with lag 1."""
    cfg = C.load_config()
    months = pd.period_range("2010-01", "2010-06", freq="M")
    try:
        A.mev_lag_guard(months, months)
    except AssertionError:
        pass
    else:
        raise AssertionError("MEV month == issue month not caught")
    try:
        A.national_mev_block(months, cfg, lag=0)
    except AssertionError:
        pass
    else:
        raise AssertionError("lag 0 not caught by national_mev_block")
    pop_months = pd.period_range("2007-06", "2013-11", freq="M")
    # Old rule, requested explicitly: still works (reproduces runs prepared before 2026-12-08).
    vals, cols = A.national_mev_block(pop_months, cfg, lag=1)
    assert vals.shape == (len(pop_months), 13) and not np.isnan(vals).any()
    assert len(cols) == 13


def test_mev_publication_timing():
    """Config default = publication timing: the real table passes for every population month,
    uses CSUSHPISA at M-2 and GDPC1 only once published, and a planted leak is caught."""
    cfg = C.load_config()
    assert cfg["mev"]["timing"] == "publication"
    pop_months = pd.period_range("2007-06", "2013-11", freq="M")
    vals, cols = A.national_mev_block(pop_months, cfg)
    assert vals.shape == (len(pop_months), 13) and not np.isnan(vals).any()
    old = A.load_cached_mev_table(cfg)
    assert cols == list(old.columns), "column names/order differ from the old arm C table"
    t = A.load_issue_month_mev_table(cfg)
    src = t.loc[pop_months]
    # CSUSHPISA two months back; the eleven other monthly series one month back.
    assert (pd.PeriodIndex(src["src_CSUSHPISA"], freq="M") == pop_months - 2).all()
    for s in cols:
        if s not in ("CSUSHPISA", "GDPC1"):
            assert (pd.PeriodIndex(src[f"src_{s}"], freq="M") == pop_months - 1).all(), s
            assert np.allclose(t.loc[pop_months, s], old[s].reindex(pop_months - 1)), f"{s} values changed"
    # GDPC1: the quarter's last month + 1 <= issue month, e.g. Feb-2013 -> 2012Q4, Apr-2013 -> 2013Q1.
    q_end = pd.PeriodIndex(src["src_GDPC1"], freq="Q").asfreq("M", how="end")
    assert ((q_end + 1) <= pop_months).all()
    assert t.loc[pd.Period("2013-02", "M"), "src_GDPC1"] == "2012Q4"
    assert t.loc[pd.Period("2013-04", "M"), "src_GDPC1"] == "2013Q1"
    # A leak planted in the table (source month = issue month) is caught by the guard.
    bad = t.copy()
    bad.loc[pd.Period("2010-03", "M"), "src_UNRATE"] = "2010-03"
    try:
        A.national_mev_block(pop_months, cfg, table=bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("planted leak in the publication table not caught")


def test_state_mev_publication_timing():
    """Real state table: every source period ends before the issue month; a planted leak is caught."""
    sys.path.insert(0, str(C.REPO_ROOT))
    from experiments.common import state_mev as SM
    cfg = C.load_config()
    path = C.repo_path(cfg["inputs"]["state_mev_csv"])
    t = SM.load_state_mev_table(path)          # raises if any row is not publication-timed
    assert len(t) == 51 * 120, len(t)
    raw = pd.read_csv(path)
    bad = raw.copy()
    bad.loc[0, "monthly_source_month"] = bad.loc[0, "issue_month"]   # value of the issue month itself
    try:
        SM.check_publication_timing(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("planted state MEV leak (monthly) not caught")
    bad = raw.copy()
    m = pd.Period(bad.loc[0, "issue_month"], freq="M")
    bad.loc[0, "sthpi_source_quarter"] = str(m.asfreq("Q"))          # quarter not yet ended
    try:
        SM.check_publication_timing(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("planted state MEV leak (STHPI quarter) not caught")


def test_state_mev_placebo_joint():
    """Placebo: per month the same set of rows as the real values, all five series from one donor state."""
    sys.path.insert(0, str(C.REPO_ROOT))
    from experiments.common import state_mev as SM
    cfg = C.load_config()
    t = SM.load_state_mev_table(C.repo_path(cfg["inputs"]["state_mev_csv"]))
    states = sorted(t.index.get_level_values("state").unique())
    for month in ("2008-11", "2012-06", "2016-12"):
        mm = [month] * len(states)
        real, cols = A.state_mev_block(mm, states, cfg, table=t)
        plac, _ = A.state_mev_block(mm, states, cfg, table=t, placebo=True)
        assert cols == [f"state_{c}" for c in SM.STATE_MEV_FEATURES]
        # same rows, permuted as whole rows (joint shuffle)
        assert sorted(map(tuple, real.tolist())) == sorted(map(tuple, plac.tolist())), month
        donor = SM.placebo_donor(states, month, cfg["state_mev"]["placebo_seed"])
        for i, st in enumerate(states):
            j = states.index(donor[st])
            assert np.array_equal(plac[i], real[j]), (month, st)
    # The map of a month does not depend on the other months in the data
    a, _ = A.state_mev_block(["2012-06", "2012-06"], ["CA", "NV"], cfg, table=t, placebo=True)
    b, _ = A.state_mev_block(["2009-01", "2012-06", "2012-06"], ["TX", "CA", "NV"], cfg, table=t, placebo=True)
    assert np.array_equal(a, b[1:])


def test_state_from_dummies():
    sys.path.insert(0, str(C.REPO_ROOT))
    from experiments.common import state_mev as SM
    cfg = C.load_config()
    header = pd.read_csv(C.repo_path(cfg["inputs"]["source_csv"]), nrows=0).columns
    dummies = [c for c in header if str(c).startswith("addr_state_")]
    df = pd.DataFrame(0, index=range(3), columns=dummies)
    df.loc[0, "addr_state_CA"] = 1
    df.loc[1, "addr_state_DC"] = 1                     # row 2: all zero -> WY
    assert list(SM.state_from_dummies(df)) == ["CA", "DC", "WY"]
    df.loc[2, ["addr_state_CA", "addr_state_NV"]] = 1
    try:
        SM.state_from_dummies(df)
    except ValueError:
        pass
    else:
        raise AssertionError("two state dummies in one row not caught")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("test_resolved_leakage.py: ALL PASSED")
