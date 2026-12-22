"""
Loading one dynamic window, scaling it, and merging the extra features of
Steps 3-4b (national MEVs, state MEVs, state covariates) -- dispatched by
apply_feature_set() from config.MEV_MERGE_REGISTRY.

What is preserved from train_mlp.py (its "Cell 9" logic)
-------------------------------------------------------
* Files are read from <data_dir>/<name>.csv; loan_status cast to int and
  split off as the target.
* val_random=True  -> validation = 15% random sample of train_N
                      (random_state=22903), removed from train.
  val_random=False -> validation = validation_N.csv (all real runs use this).
  Part 0 finding: validation_N.csv is byte-identical to test_(N-1).csv for
  N >= 1, and validation_0.csv is the last 5,000 rows of the 70% partition.
  So the time order is train_N -> validation_N -> test_N (no look-ahead).
* remove_features=True drops the 110 categorical dummies (FEATURES_TO_REMOVE).
* Scaling: StandardScaler fit on X_train ONLY, applied to the 23 numeric
  columns (every column not in FEATURES_TO_REMOVE); the 0/1 dummies are left
  unscaled.

Deviations (all behaviour-neutral)
---------------------------------
* columns_to_scale is sorted instead of a Python set. The original used
  list(set(...)), whose order varies between processes; StandardScaler works
  column-by-column, so the scaled values are identical either way. Sorting
  just makes the scaler's internal arrays deterministic.
* StandardScaler(copy=True) plus explicit reassignment, instead of
  copy=False. Same numbers; avoids silently mutating a caller's DataFrame.
* The function returns a dict instead of setting module-level variables.
"""

import logging
import os
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import TARGET_COL

log = logging.getLogger(__name__)

# The 110 categorical (one-hot) features -- copied verbatim from
# train_mlp.py's features_to_remove. They are (a) dropped when
# remove_features=True and (b) excluded from scaling otherwise.
FEATURES_TO_REMOVE = [
    'grade_A', 'grade_B', 'grade_C', 'grade_D', 'grade_E', 'grade_F',
    'sub_grade_A1', 'sub_grade_A2', 'sub_grade_A3', 'sub_grade_A4', 'sub_grade_A5',
    'sub_grade_B1', 'sub_grade_B2', 'sub_grade_B3', 'sub_grade_B4', 'sub_grade_B5',
    'sub_grade_C1', 'sub_grade_C2', 'sub_grade_C3', 'sub_grade_C4', 'sub_grade_C5',
    'sub_grade_D1', 'sub_grade_D2', 'sub_grade_D3', 'sub_grade_D4', 'sub_grade_D5',
    'sub_grade_E1', 'sub_grade_E2', 'sub_grade_E3', 'sub_grade_E4', 'sub_grade_E5',
    'sub_grade_F1', 'sub_grade_F2', 'sub_grade_F3', 'sub_grade_F4', 'sub_grade_F5',
    'sub_grade_G1', 'sub_grade_G2', 'sub_grade_G3', 'sub_grade_G4',
    'emp_length_1 year', 'emp_length_10+ years', 'emp_length_2 years',
    'emp_length_3 years', 'emp_length_4 years', 'emp_length_5 years',
    'emp_length_6 years', 'emp_length_7 years', 'emp_length_8 years',
    'emp_length_9 years',
    'home_ownership_ANY', 'home_ownership_MORTGAGE', 'home_ownership_NONE',
    'home_ownership_OTHER', 'home_ownership_OWN',
    'verification_status_Not Verified', 'verification_status_Source Verified',
    'addr_state_AK', 'addr_state_AL', 'addr_state_AR', 'addr_state_AZ',
    'addr_state_CA', 'addr_state_CO', 'addr_state_CT', 'addr_state_DC',
    'addr_state_DE', 'addr_state_FL', 'addr_state_GA', 'addr_state_HI',
    'addr_state_IA', 'addr_state_ID', 'addr_state_IL', 'addr_state_IN',
    'addr_state_KS', 'addr_state_KY', 'addr_state_LA', 'addr_state_MA',
    'addr_state_MD', 'addr_state_ME', 'addr_state_MI', 'addr_state_MN',
    'addr_state_MO', 'addr_state_MS', 'addr_state_MT', 'addr_state_NC',
    'addr_state_ND', 'addr_state_NE', 'addr_state_NH', 'addr_state_NJ',
    'addr_state_NM', 'addr_state_NV', 'addr_state_NY', 'addr_state_OH',
    'addr_state_OK', 'addr_state_OR', 'addr_state_PA', 'addr_state_RI',
    'addr_state_SC', 'addr_state_SD', 'addr_state_TN', 'addr_state_TX',
    'addr_state_UT', 'addr_state_VA', 'addr_state_VT', 'addr_state_WA',
    'addr_state_WI', 'addr_state_WV',
    'initial_list_status_f',
    'application_type_DIRECT_PAY', 'application_type_INDIVIDUAL',
]

# Names of the columns Steps 4a/4b append. Kept here so model.py / tests can
# refer to them without hard-coding strings twice.
STATE_MEV_COLUMNS = ["state_ur_diff_lag1", "state_sthpi_pct_pub"]

# Fail loudly if more than this fraction of rows cannot be matched to a
# (state, issue month) MEV value. Part 0 expectation: 0 unmatched rows.
MEV_MAX_UNMATCHED_FRAC = 0.001


def _read_split(data_dir, name):
    """Read one CSV and split into (X, y) exactly as train_mlp.py does."""
    df = pd.read_csv(os.path.join(data_dir, name + ".csv"))
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    y = df[TARGET_COL]
    X = df.drop([TARGET_COL], axis=1)
    return X, y


def load_window_data(run_config, data_dir):
    """
    Load train/validation/test for one window, following train_mlp.py.

    Returns a dict with keys X_train, y_train, X_val, y_val, X_test, y_test
    (all UNSCALED -- call scale_window_data() afterwards; Steps 3-4b merge
    their extra features in between, so the new columns get scaled too).
    """
    X_train, y_train = _read_split(data_dir, run_config.train_data)
    X_test, y_test = _read_split(data_dir, run_config.test_data)

    if run_config.val_random:
        # Original branch, unchanged: 15% random validation split out of
        # train_N. (No real run uses it -- all rows have val_random=False --
        # but it is kept for parity with the original script.)
        full_train = X_train.copy()
        full_train[TARGET_COL] = y_train
        val_set = full_train.sample(frac=0.15, random_state=22903)
        train_set = full_train.drop(val_set.index)
        y_val = val_set[TARGET_COL]
        X_val = val_set.drop([TARGET_COL], axis=1)
        y_train = train_set[TARGET_COL]
        X_train = train_set.drop([TARGET_COL], axis=1)
        log.info("Validation set chosen randomly!")
    else:
        X_val, y_val = _read_split(data_dir, run_config.validation_data)
        log.info("Validation set not chosen randomly, read from file!")

    if run_config.remove_features:
        X_train = X_train.drop(FEATURES_TO_REMOVE, axis=1)
        X_val = X_val.drop(FEATURES_TO_REMOVE, axis=1)
        X_test = X_test.drop(FEATURES_TO_REMOVE, axis=1)
        log.info("Categorical features removed!")
    else:
        log.info("Categorical features not removed!")

    # Every split must have identical columns in identical order, otherwise
    # the network would silently see columns in the wrong positions.
    assert list(X_train.columns) == list(X_val.columns) == list(X_test.columns), \
        "train/validation/test feature columns differ"

    return {"X_train": X_train, "y_train": y_train,
            "X_val": X_val, "y_val": y_val,
            "X_test": X_test, "y_test": y_test}


def scale_window_data(data, scaled=True):
    """
    Standardise the numeric columns. The scaler is fit on X_train ONLY and
    then applied to validation/test -- no information from val/test leaks
    into the scaling parameters.

    Returns (data, scaler). scaler is None when scaled=False. The scaler is
    returned so imbalance.py can assert it was fit on exactly X_train.
    """
    if not scaled:
        log.info("Data not scaled!")
        return data, None

    columns_to_scale = sorted(set(data["X_train"].columns) - set(FEATURES_TO_REMOVE))
    scaler = StandardScaler()
    out = dict(data)
    for key in ("X_train", "X_val", "X_test"):
        out[key] = data[key].copy()
    out["X_train"][columns_to_scale] = scaler.fit_transform(data["X_train"][columns_to_scale])
    out["X_val"][columns_to_scale] = scaler.transform(data["X_val"][columns_to_scale])
    out["X_test"][columns_to_scale] = scaler.transform(data["X_test"][columns_to_scale])
    # Remember which columns were scaled, for the invariant check.
    scaler.columns_scaled_ = columns_to_scale
    log.info("Data scaled (%d numeric columns)!", len(columns_to_scale))
    return out, scaler


# ---------------------------------------------------------------------------
# Steps 4a/4b: state-level MEV merge
# ---------------------------------------------------------------------------

def decode_addr_state(X):
    """
    Rebuild a single 2-letter state code from the addr_state_XX dummies.

    NOT a plain argmax: WY is the dropped OHE reference category, so a
    Wyoming loan has ALL 50 dummies = 0 and argmax would wrongly return the
    first column (AK). Rows summing to 0 are therefore assigned 'WY'. Rows
    summing to >1 are impossible for valid one-hot data and raise.
    Mirrors experiments/common/data_loading.py::decode_addr_state().
    """
    dummy_cols = [c for c in X.columns if c.startswith("addr_state_")]
    if len(dummy_cols) != 50:
        raise ValueError(f"Expected 50 addr_state_* columns, found {len(dummy_cols)}")
    block = X[dummy_cols]
    row_sums = block.sum(axis=1)
    bad = int((~row_sums.isin([0, 1])).sum())
    if bad:
        raise ValueError(f"{bad} rows have an invalid addr_state one-hot block")
    decoded = block.idxmax(axis=1).str[len("addr_state_"):]
    return decoded.where(row_sums == 1, other="WY")


def _issue_d_source_name(run_config, split):
    """
    Which prepared issue_d file lines up row-for-row with this split.
    With val_random=True the validation rows come from train_N, so they are
    looked up in train_N's issue_d file (by original row index).
    """
    if split == "train":
        return run_config.train_data
    if split == "test":
        return run_config.test_data
    if split == "validation":
        return run_config.train_data if run_config.val_random else run_config.validation_data
    raise ValueError(f"Unknown split {split!r}")


def aligned_issue_months(X, run_config, split, mev_inputs_dir):
    """
    Return a Series (indexed like X) with each loan's issue month 'YYYY-MM'.

    Shared by every merge that is keyed on issue month (state MEVs,
    national MEVs, state covariates), so all of them use the SAME guarded
    row alignment instead of three copies that could drift apart.

    Must be called on UNSCALED X: the alignment check compares the raw
    loan_amnt / int_rate values stored next to issue_d in the prepared file.
    """
    src = _issue_d_source_name(run_config, split)
    issue_path = os.path.join(mev_inputs_dir, "issue_d", src + ".csv")
    issue = pd.read_csv(issue_path)

    # The window CSVs have no id/issue_d column, so the issue_d file is
    # joined by ROW POSITION (validated 70/70 in the MEV recovery work).
    # X.index is the original row position in the source file (pandas keeps
    # it through .drop/.sample), so .loc[X.index] also handles val_random.
    try:
        issue = issue.loc[X.index]
    except KeyError as e:
        raise ValueError(f"{issue_path}: row index mismatch with {split} data") from e
    # Guard against a silently shifted join: two raw numeric columns must match.
    for col in ("loan_amnt", "int_rate"):
        if not np.allclose(issue[col].to_numpy(float), X[col].to_numpy(float)):
            raise ValueError(
                f"{issue_path}: '{col}' does not match the {split} rows -- the "
                "issue_d file is not aligned with this window file.")
    return issue["issue_d"].astype(str)


def merge_state_mevs(X, run_config, split, mev_inputs_dir,
                     max_unmatched_frac=MEV_MAX_UNMATCHED_FRAC):
    """
    Append the two state-level MEV columns to X (Steps 4a and 4b).

    Must be called on UNSCALED X, before scale_window_data(), because:
      (a) the row-alignment check below compares raw loan_amnt / int_rate;
      (b) the new MEV columns then get standardised by the same
          train-only scaler as every other numeric feature.

    Inputs are produced once by prepare_state_mev_inputs.py:
      <mev_inputs_dir>/issue_d/<file>.csv   -- issue_d (YYYY-MM), loan_amnt,
            int_rate, one row per row of the matching window file, same order
      <mev_inputs_dir>/state_mev_by_issue_month.csv -- one row per
            (state, issue_month), already lagged so only information
            published BEFORE the issue month is used (leakage guard; the
            source months are stored and re-checked below).
    """
    if not run_config.include_state_mev:
        raise RuntimeError("merge_state_mevs called but include_state_mev=False")

    # --- 1. Row alignment + issue month (shared, guarded helper) ----------
    issue_month = aligned_issue_months(X, run_config, split, mev_inputs_dir)

    # --- 2. State + issue month -> MEV lookup ------------------------------
    keys = pd.DataFrame({"state": decode_addr_state(X).to_numpy(),
                         "issue_month": issue_month.to_numpy()},
                        index=X.index)
    table = pd.read_csv(os.path.join(mev_inputs_dir, "state_mev_by_issue_month.csv"))

    # Leakage guard, re-checked at merge time (not just trusted from prep):
    # every value must come from a period strictly before the issue month.
    im = pd.PeriodIndex(table["issue_month"], freq="M")
    ur_src = pd.PeriodIndex(table["ur_source_month"], freq="M")
    hpi_pub = pd.PeriodIndex(table["sthpi_publish_month"], freq="M")
    if not (ur_src < im).all():
        raise AssertionError("state UR value used from issue month or later (leakage)")
    if not (hpi_pub <= im).all():
        raise AssertionError("state STHPI value used before its publication month (leakage)")

    merged = keys.reset_index().merge(
        table[["state", "issue_month"] + STATE_MEV_COLUMNS],
        on=["state", "issue_month"], how="left").set_index("index")
    merged = merged.loc[X.index]

    unmatched = merged[STATE_MEV_COLUMNS].isna().any(axis=1)
    n_bad = int(unmatched.sum())
    log.info("State MEV merge (%s, %s): %d/%d rows unmatched",
             run_config.test_data, split, n_bad, len(X))
    if n_bad > max_unmatched_frac * len(X):
        examples = keys[unmatched].drop_duplicates().head(10).to_dict("records")
        raise ValueError(
            f"{n_bad}/{len(X)} {split} rows failed the (state, month) MEV join "
            f"(tolerance {max_unmatched_frac:.2%}). Examples: {examples}")
    if n_bad:
        # Within tolerance but non-zero: we still must not feed NaN to the
        # network. Fill with the train-free neutral value 0 (both MEVs are
        # changes, so 0 = "no change") and log it loudly.
        log.warning("Filling %d unmatched rows' MEVs with 0 (no change)", n_bad)

    X = X.copy()
    for col in STATE_MEV_COLUMNS:
        X[col] = merged[col].fillna(0.0).to_numpy()
    return X


# ---------------------------------------------------------------------------
# Step 3: national MEV merge
# ---------------------------------------------------------------------------

# Names of the two columns Step 3 appends -- the national analogues of
# STATE_MEV_COLUMNS, built with the same transforms and the same
# publication-timing rules (see prepare_national_mev_inputs.py):
#   national_ur_diff_lag1  UNRATE[m-1] - UNRATE[m-2]   (cf. state_ur_diff_lag1)
#   national_hpi_pct_pub   CSUSHPISA month-on-month % change of the latest
#                          month PUBLISHED by the issue month (cf.
#                          state_sthpi_pct_pub, which does the same with
#                          the quarterly state index)
NATIONAL_MEV_COLUMNS = ["national_ur_diff_lag1", "national_hpi_pct_pub"]


def merge_national_mevs(X, run_config, split, mev_inputs_dir):
    """
    Append the two national MEV columns to X (Step 3).

    Unlike the state merge, the lookup key is the issue month alone: every
    loan issued in the same month gets the same two values, whatever its
    state. That is exactly the contrast Step 3 vs Step 4a is meant to
    measure (national macro signal vs state-specific macro signal).

    Must be called on UNSCALED X (row-alignment check; and the new columns
    are then standardised by the same train-only scaler as every numeric
    feature). The addr_state dummies are left untouched -- Step 3 is
    "Step 2 + national MEVs", nothing removed.
    """
    issue_month = aligned_issue_months(X, run_config, split, mev_inputs_dir)
    table = pd.read_csv(os.path.join(mev_inputs_dir, "national_mev_by_issue_month.csv"))

    # Leakage guard, re-checked at merge time rather than trusted from prep.
    im = pd.PeriodIndex(table["issue_month"], freq="M")
    if not (pd.PeriodIndex(table["ur_source_month"], freq="M") < im).all():
        raise AssertionError("national UNRATE value used from issue month or later (leakage)")
    if not (pd.PeriodIndex(table["hpi_publish_month"], freq="M") <= im).all():
        raise AssertionError("national CSUSHPISA value used before its publication month (leakage)")

    lookup = table.set_index("issue_month")[NATIONAL_MEV_COLUMNS]
    merged = lookup.reindex(issue_month.to_numpy())
    # A national value exists for every month the prep script saw, so ANY
    # miss means the inputs/ folder is stale -- fail rather than impute.
    missing = merged.isna().any(axis=1).to_numpy()
    if missing.any():
        raise ValueError(f"{int(missing.sum())}/{len(X)} {split} rows have no national MEV "
                         f"row (months e.g. {sorted(set(issue_month[missing]))[:5]}); "
                         "re-run prepare_national_mev_inputs.py")
    log.info("National MEV merge (%s, %s): %d rows, 0 unmatched",
             run_config.test_data, split, len(X))

    X = X.copy()
    for col in NATIONAL_MEV_COLUMNS:
        X[col] = merged[col].to_numpy()
    return X


# ---------------------------------------------------------------------------
# RQ3 steps 3pub / 4apub / 4aplacebo (2026-12-08): shared publication-timed tables
# ---------------------------------------------------------------------------
# The LR/RF dynamic runs, the resolved holdout and these MLP steps all read the
# same two tables (copied into <mev_inputs_dir> by prepare_shared_mev_inputs.py):
#   national_mev_pub_by_issue_month.csv -- 13 national MEVs, src_<SERIES> columns
#       give the source period of every value (build_national_mev_by_issue_month.py)
#   state_mev_pub_by_issue_month.csv    -- five state MEVs per state and issue
#       month (build_state_mev.py)
# The state lookup and the placebo use experiments/common/state_mev.py, the code
# the LR/RF runs and the resolved holdout use, so the values are identical.
# Unlike the older merges, a missing month or state is an error (never filled).

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def _shared_state_mev_module():
    """experiments/common/state_mev.py from the repo (needs the full repo clone)."""
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    try:
        from experiments.common import state_mev
    except ImportError as e:
        raise ImportError("Steps 4apub/4aplacebo need the full repository (experiments/common/"
                          "state_mev.py); run them from a clone of p2p-loan-dissertation") from e
    return state_mev


def merge_national_mevs_pub(X, run_config, split, mev_inputs_dir):
    """Append the 13 publication-timed national MEVs (Step 3pub, H3.1). Unscaled X only."""
    issue_month = aligned_issue_months(X, run_config, split, mev_inputs_dir)
    table = pd.read_csv(os.path.join(mev_inputs_dir, "national_mev_pub_by_issue_month.csv"))
    series = [c for c in table.columns if c != "issue_month" and not c.startswith("src_")]
    if len(series) != 13:
        raise ValueError(f"expected 13 national MEVs, found {len(series)}: {series}")
    im = pd.PeriodIndex(table["issue_month"], freq="M")
    for c in series:   # leakage guard: every source period ends strictly before the issue month
        src = table[f"src_{c}"].astype(str)
        if src.str.contains("Q").all():
            end = pd.PeriodIndex(src, freq="Q").asfreq("M", how="end")
        else:
            end = pd.PeriodIndex(src, freq="M")
        if not (end < im).all():
            raise AssertionError(f"national {c} value used from issue month or later (leakage)")
    lookup = table.set_index("issue_month")[series]
    merged = lookup.reindex(issue_month.to_numpy())
    missing = merged.isna().any(axis=1).to_numpy()
    if missing.any():
        raise ValueError(f"{int(missing.sum())}/{len(X)} {split} rows have no national MEV row "
                         f"(months e.g. {sorted(set(issue_month[missing]))[:5]})")
    log.info("National MEV merge, publication timing (%s, %s): %d rows, 13 columns",
             run_config.test_data, split, len(X))
    X = X.copy()
    for c in series:
        X[c] = merged[c].to_numpy()
    return X


def _merge_state_mevs_shared(X, run_config, split, mev_inputs_dir, placebo):
    SM = _shared_state_mev_module()
    issue_month = aligned_issue_months(X, run_config, split, mev_inputs_dir)
    # load_state_mev_table re-checks that every source period ends before the issue month
    table = SM.load_state_mev_table(os.path.join(mev_inputs_dir, "state_mev_pub_by_issue_month.csv"))
    state = decode_addr_state(X).to_numpy()
    vals, cols = SM.state_mev_values(issue_month.to_numpy(), state, table, placebo=placebo)
    log.info("State MEV merge%s (%s, %s): %d rows, %d columns",
             " (PLACEBO)" if placebo else "", run_config.test_data, split, len(X), len(cols))
    X = X.copy()
    for j, c in enumerate(cols):
        X[c] = vals[:, j]
    return X


def merge_state_mevs_pub(X, run_config, split, mev_inputs_dir):
    """Append the five state MEVs of the loan's own state (Step 4apub, H3.2). Unscaled X only."""
    return _merge_state_mevs_shared(X, run_config, split, mev_inputs_dir, placebo=False)


def merge_state_mevs_placebo_pub(X, run_config, split, mev_inputs_dir):
    """Placebo (Step 4aplacebo): the five values of another state, one permutation of the
    51 areas per issue month applied to all five series (seed 935, as LR/RF)."""
    return _merge_state_mevs_shared(X, run_config, split, mev_inputs_dir, placebo=True)


# ---------------------------------------------------------------------------
# Step 4b: replace the addr_state dummies with continuous state covariates
# ---------------------------------------------------------------------------

# The 50 dummies exactly as they appear in all 105 window files (verified in
# Part 0: one identical header across every train/validation/test file).
# WY has no column -- it is the dropped OHE reference category.
STATE_DUMMY_COLUMNS = [c for c in FEATURES_TO_REMOVE if c.startswith("addr_state_")]
assert len(STATE_DUMMY_COLUMNS) == 50

# The four new Step 4b covariates (the other two are STATE_MEV_COLUMNS).
# How each one is time-aligned is documented in demographic_prep.py.
DEMOGRAPHIC_COLUMNS = ["log_state_population", "log_state_median_hh_income",
                       "state_rep_vote_share", "state_believe_in_god_share"]


def drop_state_dummies(X):
    """
    Remove every addr_state_XX dummy. Returns (X_reduced, n_dropped).

    Strict on purpose: if the file does not hold exactly the 50 expected
    columns (renamed, missing, or an extra state), raise instead of
    dropping "whatever matches" -- otherwise a schema change would silently
    leave some dummies in (or drop the wrong ones) and Step 4b would no
    longer test what it claims to test. The count is logged on every call so
    it is visible in each window's log.
    """
    present = [c for c in X.columns if c.startswith("addr_state_")]
    if sorted(present) != sorted(STATE_DUMMY_COLUMNS):
        raise ValueError(
            f"Expected exactly the 50 known addr_state_* columns, found {len(present)}; "
            f"missing {sorted(set(STATE_DUMMY_COLUMNS) - set(present))[:5]}, "
            f"unexpected {sorted(set(present) - set(STATE_DUMMY_COLUMNS))[:5]}")
    X = X.drop(columns=STATE_DUMMY_COLUMNS)
    log.info("Dropped %d addr_state_* dummy columns -> %d columns remain",
             len(STATE_DUMMY_COLUMNS), X.shape[1])
    return X, len(STATE_DUMMY_COLUMNS)


def merge_demographic_covariates(X, run_config, split, mev_inputs_dir):
    """
    Append the four demographic/political/religious state covariates (Step 4b).

    The prepared table (prepare_state_covariate_inputs.py) already holds one
    row per (state, issue month), with each variable's own publication rule
    applied -- annual forward-fill for population and income, election-cycle
    step function for the Republican share, a constant for religiosity. So
    this function is a plain (state, issue month) lookup; all timing logic
    lives in demographic_prep.py, where it is documented once.

    Needs the addr_state dummies still present (the state is decoded from
    them), so it runs BEFORE drop_state_dummies -- see MEV_MERGE_REGISTRY.
    """
    issue_month = aligned_issue_months(X, run_config, split, mev_inputs_dir)
    keys = pd.DataFrame({"state": decode_addr_state(X).to_numpy(),
                         "issue_month": issue_month.to_numpy()}, index=X.index)
    table = pd.read_csv(os.path.join(mev_inputs_dir, "state_covariates_by_issue_month.csv"))

    # Leakage guard for the two annual FRED series and the election result,
    # re-checked here from the provenance columns the prep script stored.
    # (Religiosity is a single 2014 survey applied to every month by design
    # -- no check possible or intended; see demographic_prep.py.)
    im = pd.PeriodIndex(table["issue_month"], freq="M")
    for col in ("population_release_month", "income_release_month"):
        if not (pd.PeriodIndex(table[col], freq="M") < im).all():
            raise AssertionError(f"{col} is not strictly before the issue month (leakage)")
    if not (pd.PeriodIndex(table["election_available_month"], freq="M") <= im).all():
        raise AssertionError("election result used before it was certified (leakage)")

    merged = keys.reset_index().merge(
        table[["state", "issue_month"] + DEMOGRAPHIC_COLUMNS],
        on=["state", "issue_month"], how="left").set_index("index").loc[X.index]
    # Levels (not changes) have no neutral fill value, so unlike the state
    # MEV merge there is zero tolerance for unmatched rows.
    unmatched = merged[DEMOGRAPHIC_COLUMNS].isna().any(axis=1)
    if unmatched.any():
        examples = keys[unmatched].drop_duplicates().head(10).to_dict("records")
        raise ValueError(f"{int(unmatched.sum())}/{len(X)} {split} rows failed the "
                         f"(state, month) covariate join. Examples: {examples}")
    log.info("State covariate merge (%s, %s): %d rows, 0 unmatched",
             run_config.test_data, split, len(X))

    X = X.copy()
    for col in DEMOGRAPHIC_COLUMNS:
        X[col] = merged[col].to_numpy()
    return X


# ---------------------------------------------------------------------------
# Feature-set dispatcher (reads config.MEV_MERGE_REGISTRY)
# ---------------------------------------------------------------------------

def _drop_state_dummies_step(X, run_config, split, mev_inputs_dir):
    """Adapter: drop_state_dummies has the simpler (X) -> (X, n) signature."""
    X, _ = drop_state_dummies(X)
    return X


_FEATURE_STEP_FUNCS = {
    "merge_national_mevs": merge_national_mevs,
    "merge_state_mevs": merge_state_mevs,
    "merge_demographic_covariates": merge_demographic_covariates,
    "drop_state_dummies": _drop_state_dummies_step,
    "merge_national_mevs_pub": merge_national_mevs_pub,
    "merge_state_mevs_pub": merge_state_mevs_pub,
    "merge_state_mevs_placebo_pub": merge_state_mevs_placebo_pub,
}


def apply_feature_set(data, run_config, mev_inputs_dir):
    """
    Apply the run's feature set (config.MEV_MERGE_REGISTRY) to the train,
    validation and test splits, in registry order. Called on UNSCALED data,
    before scale_window_data(), so every new numeric column is standardised
    by the same train-only scaler as the original 23 numeric features.

    Returns a new dict; the base feature set returns `data` unchanged.
    """
    from .config import MEV_MERGE_REGISTRY

    steps = MEV_MERGE_REGISTRY[run_config.feature_set]
    if not steps:
        return data
    if not mev_inputs_dir:
        raise ValueError(f"feature_set={run_config.feature_set!r} needs mev_inputs_dir")
    if run_config.remove_features:
        # remove_features drops the addr_state dummies up front, but every
        # state-keyed merge needs them to decode the state. No real run uses
        # remove_features=True; refuse rather than guess.
        raise ValueError("remove_features=True is incompatible with non-base feature sets")

    out = dict(data)
    for split, key in (("train", "X_train"), ("validation", "X_val"), ("test", "X_test")):
        X = out[key]
        for name in steps:
            X = _FEATURE_STEP_FUNCS[name](X, run_config, split, mev_inputs_dir)
        out[key] = X
    assert list(out["X_train"].columns) == list(out["X_val"].columns) == list(out["X_test"].columns), \
        "feature columns differ between splits after the feature-set merge"
    log.info("Feature set %r applied (%s): %d input columns",
             run_config.feature_set, " -> ".join(steps), out["X_train"].shape[1])
    return out
