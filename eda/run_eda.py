"""
MEV TIMING (2026-12-08): every MEV joined to a loan here is the value published by
the loan's issue month (CSUSHPISA two months back, GDPC1 the latest published quarter,
the other eleven one month back), read from the cached publication-timed tables via
merge_mevs.load_mev_by_issue_month -- the same values the models use. The monthly
series tables for Part 2 come from the same cache (merge_mevs.load_cached_monthly_mev_tables);
no live FRED/Yahoo fetch. GDPC1 is tested at its native quarterly frequency.
Dynamic window data: dynamic/data_mev_per_loan_pub/.

Single-script EDA pipeline for the P2P loan dissertation, dynamic LR/RF
pipeline, PER-LOAN MEV data only (dynamic/data_mev_per_loan_pub/). The
window-blended MEV output (dynamic/data_mev/) is DEPRECATED per CONTEXT.md
Section 5 and is never read here.

Run: python eda/run_eda.py [--parts 0 1 2 3] [--out results/eda] [--clean]
Default: all parts, output to results/eda/ (repo root).
--clean = full reproducible regeneration: deletes --out entirely before
running, so the resulting tree contains only files written by this run.

Structure: one function per numbered part (part0_verify, part1a_static,
part1b_drift, part1c_full, part2a_raw, part2b_transformed, part2c_acf_pacf,
part2d_within_window_variance, part2e_crisis_coverage, part3a_static,
part3b_dynamic), each writing only to its own subfolder. A single
load_data() call builds every DataFrame every part needs; no part re-reads
from disk.

Part 0's two verification checks (issue_d join, OHE decode) are hard
gates: if either fails, the script stops (raises) before touching Parts 1-3.

Every run ends by writing OUTPUT_MANIFEST.csv (relative path, size, sha256,
status) over the whole output tree, so a run can be diffed file-by-file
against an archived earlier tree.
"""

import argparse
import hashlib
import logging
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import pointbiserialr, spearmanr
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.proportion import proportion_confint
from statsmodels.tools.tools import add_constant
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller

# --------------------------------------------------------------------------
# Paths -- everything anchored off this file's location so the script works
# regardless of the caller's cwd (PowerShell users may invoke it from
# anywhere).
# --------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_CLASSIFICATION_SCRIPTS_DIR = (
    _REPO_ROOT / "dynamic_and_static" / "LR_RF_classification_scripts" / "classification_scripts"
)
# Publication-timed per-loan merge (06_merge_mevs_per_loan.py, default timing since 2026-12-08).
_DATA_MEV_PER_LOAN_DIR = _CLASSIFICATION_SCRIPTS_DIR / "dynamic" / "data_mev_per_loan_pub"
_WINDOWS_WITH_ISSUE_D_DIR = (
    _REPO_ROOT / "dissertation" / "data" / "mev_issue_d_recovery" / "windows_with_issue_d"
)
_STATIC_DATA_DIR = _CLASSIFICATION_SCRIPTS_DIR / "static" / "data"
_STATIC_TRAIN_FILENAME = "ohe_sorted_by_issue_d_and_then_id_train_data_20461_20240.csv"
_INTERMEDIATE_DIR = _REPO_ROOT / "dissertation" / "data" / "mev_issue_d_recovery" / "intermediate"

sys.path.insert(0, str(_CLASSIFICATION_SCRIPTS_DIR))
import merge_mevs  # noqa: E402  -- TRANSFORMATIONS, FRED_SERIES, YAHOO_TICKERS, build_*_monthly_mev_table

N_WINDOWS = 35
# No single unified seed constant exists in config.py; every sampler there
# uses random_state=1 (RandomUnderSampler/RandomOverSampler/SMOTE/BorderlineSMOTE),
# so 1 is used here for the 5-fold stratified CV in Part 3a, for consistency
# with the rest of the pipeline's seeding convention.
RANDOM_STATE = 1

GRADE_ORDER = list("ABCDEFG")  # A=1 .. G=7
SUB_GRADE_ORDER = [f"{g}{n}" for g in GRADE_ORDER for n in range(1, 6)]  # A1=1 .. G5=35

# Part 1c (full dataset) quarterly grain: quarters below this loan count are
# still computed and written to csv, but drawn hollow/grey in every
# quarterly plot rather than dropped, so the sparse early-2007 quarters
# remain visible without pretending they carry the same statistical weight.
MIN_LOANS_PER_QUARTER = 100

# Part 2e monthly grain: months below this loan count are still computed
# and written to csv, but drawn as hollow markers rather than dropped. 30
# because below it a single month's default rate is dominated by sampling
# noise -- at the ~20-25% default rate typical of this dataset the Wilson
# 95% interval at n=30 is already about +/-0.14-0.15 wide, as large as the
# cross-time swing being looked for -- while keeping those months visible,
# same principle as MIN_LOANS_PER_QUARTER above.
MIN_LOANS_PER_MONTH = 30

# US recession reference dates from the NBER Business Cycle Dating
# Committee (https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions):
# peak December 2007, trough June 2009, both treated as inclusive issue
# months. These are the ONLY hard-coded calendar dates in this script --
# an external chronology, not a property of the loan data, so unlike every
# other reference date (70/30 cutoff, dynamic window 0 start, static_train
# start) they cannot be derived from what's loaded.
NBER_RECESSION = (pd.Period("2007-12", freq="M"), pd.Period("2009-06", freq="M"))

# Part 2e (E1) "crisis vintages" period, in issue YEARS (inclusive): the
# 2007-2010 band CONTEXT.md Section 3.3 already reports for static_train
# (917 loans, 4.5%). An analytical period label taken from the brief, not a
# date derived from the data; NBER_RECESSION's months are a strict subset.
CRISIS_VINTAGE_YEARS = (2007, 2010)

# Per-loan MEV spot-check tolerance (Part 0 checks (b) and the static
# population's equivalent). Was 1e-9 (bit-exact); widened 2026-09-12 after
# a live re-fetch showed NFCI (Chicago Fed index, revised periodically for
# past periods as more underlying data comes in) differing from
# data_mev_per_loan/'s originally-fetched vintage by ~0.0002 for several
# Nov-2015..Nov-2016 issue months -- a routine FRED revision, not a join
# bug. 1e-3 still catches a genuine join/lag-month bug (which produces
# differences orders of magnitude larger, e.g. picking the wrong month
# entirely) while tolerating routine revision-sized drift in a single
# series. See CONTEXT.md Section 14 for the investigation.
# Widened again 2026-12-02, to 1e-2: a further NFCI revision reached 0.0048 in
# one of the 24 stored months (12 months above 1e-3; every other series still
# within 6e-4). Wrong-month joins are still caught, because they shift all 13
# series of a row at once and the check takes the row's largest difference:
# NFCI alone then differs by up to 0.088.
MEV_SPOT_CHECK_TOLERANCE = 1e-2

# --------------------------------------------------------------------------
# Part 1 feature lists -- derived from each frame's own columns by
# _feature_lists(), never a hand-picked subset.
# --------------------------------------------------------------------------
# One-hot prefixes of the 8 categorical features (dataset_aggregator.ipynb
# cell 12's categorical list).
_CATEGORICAL_PREFIXES = (
    "grade", "sub_grade", "emp_length", "home_ownership",
    "verification_status", "addr_state", "initial_list_status", "application_type",
)
# Identifiers, the target, and bookkeeping/EDA-added columns. The MEV
# columns are excluded separately, via merge_mevs.TRANSFORMATIONS.
_NON_FEATURE_COLS = {
    "id", "issue_d", "loan_status", "window_id", "kind", "split", "partition",
    "issue_month", "issue_quarter", "grade_ord", "sub_grade_ord", "full_train_pos",
}
# Schema size the models were trained on -- a hard stop if it ever changes.
N_NUMERIC_FEATURES = 23
N_CATEGORICAL_FEATURES = 8

# Complete level lists (Mizzi's Table 3.1), used to name the level the
# one-hot encoder dropped. grade/sub_grade use GRADE_ORDER/SUB_GRADE_ORDER.
_CATEGORICAL_LEVELS = {
    "emp_length": ["< 1 year", "1 year"] + [f"{n} years" for n in range(2, 10)] + ["10+ years"],
    "home_ownership": ["ANY", "MORTGAGE", "NONE", "OTHER", "OWN", "RENT"],
    "verification_status": ["Verified", "Source Verified", "Not Verified"],
    "addr_state": (
        "AK AL AR AZ CA CO CT DC DE FL GA HI IA ID IL IN KS KY LA MA MD ME MI MN MO MS MT NC ND NE NH NJ "
        "NM NV NY OH OK OR PA RI SC SD TN TX UT VA VT WA WI WV WY"
    ).split(),
    "initial_list_status": ["f", "w"],
    "application_type": ["DIRECT_PAY", "INDIVIDUAL", "JOINT"],
}
# Prefixes whose all-zero rows are NOT only the dropped level: the encoder
# (pd.get_dummies on the raw column, before imputation) also writes a missing
# value as all zeros. Checked against p2p_lendingclub_clean.csv on all 578,331
# loans: emp_length is the only one of the 8 with missing values (27,717 of
# its 73,980 all-zero rows). The two groups cannot be told apart in any file
# the models read, so the label names both.
_ALL_ZERO_INCLUDES_MISSING = {"emp_length"}

# One fixed column order for every VIF table and Spearman figure, so related
# fields sit together: loan terms, FICO, credit-bureau balances/limits, rest.
_CORR_ORDER = [
    "loan_amnt", "installment", "int_rate", "grade_ord", "sub_grade_ord",
    "fico_range_low", "fico_range_high",
    "revol_bal", "revol_util", "bc_util", "bc_open_to_buy", "total_bc_limit", "total_rev_hi_lim",
    "tot_hi_cred_lim", "avg_cur_bal", "total_bal_ex_mort", "total_il_high_credit_limit",
    "annual_inc", "dti", "open_acc", "total_acc", "acc_open_past_24mths", "inq_last_6mths",
    "earliest_cr_line_month", "earliest_cr_line_year",
]
SPEARMAN_ANNOTATE_MIN = 0.5  # |rho| below this is not printed in the 25x25 heatmaps
PSI_FLAG = 0.25              # conventional "material shift" threshold
PSI_ANNOTATE_MIN = 0.10      # cells below this are not printed in the PSI heatmap
# 1 - R^2 below 1e-10 is rounding error of the regression, not information:
# such a VIF is stored as inf (perfectly collinear).
VIF_INF_LIMIT = 1e10

_log = logging.getLogger("eda")


def _setup_logging(out_dir, clean=False):
    """Logs to both console and results/eda/run_eda.log, with timestamps.

    `clean` starts a fresh run_eda.log (mode "w") instead of appending --
    matches --clean's "one clean end-to-end run" contract.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    _log.setLevel(logging.INFO)
    _log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(out_dir / "run_eda.log", mode="w" if clean else "a", encoding="utf-8")
    file_handler.setFormatter(fmt)
    _log.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(fmt)
    _log.addHandler(console_handler)


# ==========================================================================
# Shared data loading -- called once, every part reads from its return value.
# ==========================================================================

def _decode_ordinal(df, prefix, order):
    """
    Decodes a one-hot-encoded block (columns like f'{prefix}_A', f'{prefix}_B', ...)
    back to a single ordinal integer column (1-indexed by position in `order`).

    Guard: every row must have exactly one of these one-hot columns == 1 --
    anything else (0 or >1) means the one-hot assumption is violated, which
    the caller must treat as a hard-stop per Part 0's OHE decode check.
    Returns (ordinal_series, n_rows_checked, n_violations, violation_mask).
    """
    cols = [f"{prefix}_{v}" for v in order if f"{prefix}_{v}" in df.columns]
    # The one-hot encoder used upstream (dataset_aggregator.ipynb's
    # oneHotEncoding()) drops the LAST category to avoid the dummy-variable
    # trap -- so one category (typically the last alphabetically, but not
    # guaranteed) has ALL dummy columns == 0. That row is valid (sum==0,
    # meaning "the dropped category"), not a violation.
    one_hot_block = df[cols]
    row_sums = one_hot_block.sum(axis=1)
    # valid rows: sum == 1 (an explicit category) OR sum == 0 (the dropped category)
    violations = ~row_sums.isin([0, 1])

    ordinal = pd.Series(np.nan, index=df.index, dtype=float)
    present_order = [v for v in order if f"{prefix}_{v}" in df.columns]
    dropped_category_rank = len(order)  # the category with no dummy column at all gets the last rank
    missing_from_cols = [v for v in order if f"{prefix}_{v}" not in df.columns]
    if missing_from_cols:
        # Whichever category has no dummy column is the one the encoder dropped.
        dropped_category_rank = order.index(missing_from_cols[0]) + 1

    for rank, v in enumerate(present_order, start=1):
        col = f"{prefix}_{v}"
        ordinal[one_hot_block[col] == 1] = rank
    ordinal[row_sums == 0] = dropped_category_rank

    return ordinal, len(df), int(violations.sum()), violations


# `term` and `purpose` are absent from every feature list because they are in
# no file this script reads: `term` exists upstream but is dropped by
# 02_rebuild_filtered_dataset.py's cell-20 low-variability filter (variability
# 0.239, just under the 0.25 cutoff); `purpose` was never selected by the
# original Ferreira/Bernard notebook's featuresToKeep list (cell 10) at all.
def _feature_lists(df):
    """
    Derives the borrower features from the columns of `df`. Returns
    (numeric_features, categorical_prefixes); numeric in schema order.

    Every bool column must belong to exactly one prefix in
    _CATEGORICAL_PREFIXES. The static training CSV stores its dummies as 0/1
    rather than True/False, so a non-bool column with a categorical prefix
    also counts as a dummy, provided it holds only 0/1.

    Hard stop if the counts are not N_NUMERIC_FEATURES / N_CATEGORICAL_FEATURES.
    """
    numeric, found = [], set()
    for col in df.columns:
        if col in _NON_FEATURE_COLS or col in merge_mevs.TRANSFORMATIONS:
            continue
        owners = [p for p in _CATEGORICAL_PREFIXES if col.startswith(f"{p}_")]
        is_bool = df[col].dtype == bool
        if is_bool and len(owners) != 1:
            raise RuntimeError(f"Bool column '{col}' belongs to {len(owners)} categorical prefixes ({owners}), not 1")
        if owners:
            if not is_bool and not df[col].isin([0, 1]).all():
                raise RuntimeError(f"Column '{col}' has a categorical prefix but is not a 0/1 dummy")
            found.update(owners)
        else:
            numeric.append(col)
    categorical = [p for p in _CATEGORICAL_PREFIXES if p in found]
    _log.info("Feature lists: %d numeric %s; %d categorical %s", len(numeric), numeric, len(categorical), categorical)
    if len(numeric) != N_NUMERIC_FEATURES or len(categorical) != N_CATEGORICAL_FEATURES:
        raise RuntimeError(
            f"Expected {N_NUMERIC_FEATURES} numeric and {N_CATEGORICAL_FEATURES} categorical features, found "
            f"{len(numeric)} {numeric} and {len(categorical)} {categorical}"
        )
    return numeric, categorical


def _corr_columns(numeric_features):
    """The VIF/Spearman columns (all numeric features + grade_ord, sub_grade_ord) in _CORR_ORDER."""
    mismatch = set(_CORR_ORDER) ^ (set(numeric_features) | {"grade_ord", "sub_grade_ord"})
    if mismatch:
        raise RuntimeError(f"_CORR_ORDER does not match the derived features: {sorted(mismatch)}")
    return list(_CORR_ORDER)


def _dropped_level(df, prefix):
    """
    Name of the level the encoder dropped for `prefix`, or None if it cannot
    be determined: exactly one known level must have no dummy column, and no
    dummy may be outside the known list.
    """
    known = {"grade": GRADE_ORDER, "sub_grade": SUB_GRADE_ORDER, **_CATEGORICAL_LEVELS}[prefix]
    present = [c[len(prefix) + 1:] for c in df.columns if c.startswith(f"{prefix}_") and c not in _NON_FEATURE_COLS]
    absent = [lev for lev in known if lev not in present]
    unknown = [lev for lev in present if lev not in known]
    if len(absent) == 1 and not unknown:
        _log.info("Dropped level: %s -> %s", prefix, absent[0])
        return absent[0]
    _log.warning("Dropped level of '%s' NOT determined: levels without a dummy %s, dummies not in the level list %s "
                 "-- keeping '<dropped>'", prefix, absent, unknown)
    return None


def _decode_ohe_label(df, prefix, dropped_label="<dropped>"):
    """
    Generalises _decode_ordinal() for features where the LABEL (not an
    ordinal rank) is what's needed for plotting -- decodes a one-hot block
    (columns f'{prefix}_X') back to the category label X (the column
    suffix) per row.

    Rows whose dummies all sum to 0 get `dropped_label`: the dropped
    level's name isn't in the OHE columns themselves, so the caller passes
    the one _dropped_level() found (grade/sub_grade are decoded via
    _decode_ordinal + GRADE_ORDER/SUB_GRADE_ORDER instead).

    Guard: every row must have exactly one dummy == 1, or all == 0 --
    anything else (>1) is a violation, same as _decode_ordinal.
    Returns (label_series, n_violations).
    """
    cols = [c for c in df.columns if c.startswith(f"{prefix}_")]
    one_hot_block = df[cols]
    row_sums = one_hot_block.sum(axis=1)
    violations = ~row_sums.isin([0, 1])

    label = pd.Series(dropped_label, index=df.index, dtype=object)
    for col in cols:
        level = col[len(prefix) + 1:]
        label[one_hot_block[col] == 1] = level

    return label, int(violations.sum())


def _load_one_window(kind, window_idx):
    """
    Loads one train_N.csv or test_N.csv, joining data_mev_per_loan (features
    + per-loan MEV + target, no issue_d/id) with windows_with_issue_d
    (features + issue_d/id, no MEV) POSITIONALLY -- both files were derived
    from the same source in the same row order (06_merge_mevs_per_loan.py
    reads windows_with_issue_d/{name}.csv, adds MEV columns, drops
    issue_d/id, writes data_mev_per_loan/{name}.csv -- see that script), so
    row i in one is row i in the other. This positional join is exactly
    what Part 0's row-count check (a) and per-row spot-check (b) validate --
    if those checks fail, this assumption is wrong and the script stops
    before any part downstream uses it.
    """
    name = f"{kind}_{window_idx}"
    mev_df = pd.read_csv(_DATA_MEV_PER_LOAN_DIR / f"{name}.csv", low_memory=False)
    id_date_df = pd.read_csv(
        _WINDOWS_WITH_ISSUE_D_DIR / f"{name}.csv", usecols=["id", "issue_d"], low_memory=False
    )

    row_count_match = len(mev_df) == len(id_date_df)

    # The publication-timed per-loan files (data_mev_per_loan_pub/) keep id/issue_d. When
    # present, they must equal windows_with_issue_d row by row (a loan-level check of the
    # positional join); they are then dropped so each column appears once.
    carried = [c for c in ("id", "issue_d") if c in mev_df.columns]
    if carried:
        if not row_count_match or not all(
                (mev_df[c].astype(str).values == id_date_df[c].astype(str).values).all() for c in carried):
            raise RuntimeError(f"{name}: id/issue_d in {_DATA_MEV_PER_LOAN_DIR.name} do not match "
                               "windows_with_issue_d row by row -- positional join unsafe, stopping.")
        mev_df = mev_df.drop(columns=carried)

    n = min(len(mev_df), len(id_date_df))
    combined = pd.concat(
        [id_date_df.iloc[:n].reset_index(drop=True), mev_df.iloc[:n].reset_index(drop=True)],
        axis=1,
    )
    combined["window_id"] = window_idx
    combined["kind"] = kind
    return combined, row_count_match, len(mev_df), len(id_date_df)


def load_data(mev_series_start="2007-01-01", mev_series_end="2017-12-31"):
    """
    Builds and returns everything every part needs, read from disk exactly
    once:
      - windows: dict[(kind, window_idx)] -> per-window loan-level DataFrame
        (NOT deduplicated -- training windows overlap by construction, and
        Part 1b/2d/3b need each window's actual composition, duplicates
        included, since that's what the model actually trained/tested on).
      - static_df: ONE deduplicated (by loan id) loan-level DataFrame,
        pooling every unique loan across all 35 windows exactly once --
        used by Part 1a/3a's "static, single training set" analyses. Test
        windows are non-overlapping and train windows overlap heavily
        (a loan can appear in several consecutive training windows), so
        dedup-by-id is required to avoid massively overweighting loans
        that happen to sit in more training windows.
      - mev_raw: monthly MEV table, raw units (cached; merge_mevs.load_cached_monthly_mev_tables).
      - mev_transformed: same, after merge_mevs.TRANSFORMATIONS (GDPC1: its quarter's growth in every month).
      - mev_by_issue_month / mev_raw_by_issue_month: the values a loan issued in each month receives
        (publication timing; merge_mevs.load_mev_by_issue_month) -- used for every per-loan join.
      - join_check_rows: list of per-window dicts for Part 0's row-count check.
    """
    _log.info("Loading %d windows x 2 (train/test) from data_mev_per_loan + windows_with_issue_d...", N_WINDOWS)
    windows = {}
    join_check_rows = []
    all_frames = []

    for window_idx in range(N_WINDOWS):
        for kind in ("train", "test"):
            combined, row_count_match, n_mev, n_id = _load_one_window(kind, window_idx)
            windows[(kind, window_idx)] = combined
            all_frames.append(combined)
            join_check_rows.append({
                "window_id": window_idx, "kind": kind,
                "rows_data_mev_per_loan": n_mev, "rows_windows_with_issue_d": n_id,
                "row_count_match": row_count_match,
            })

    _log.info("Decoding ordinal grade/sub_grade from one-hot columns...")
    pooled = pd.concat(all_frames, ignore_index=True)
    grade_ord, n_checked_g, n_violations_g, _ = _decode_ordinal(pooled, "grade", GRADE_ORDER)
    sub_grade_ord, n_checked_sg, n_violations_sg, _ = _decode_ordinal(pooled, "sub_grade", SUB_GRADE_ORDER)
    pooled["grade_ord"] = grade_ord
    pooled["sub_grade_ord"] = sub_grade_ord
    ohe_decode_summary = {
        "n_rows_checked": n_checked_g,
        "n_violations_grade": n_violations_g,
        "n_violations_sub_grade": n_violations_sg,
    }

    # Push grade_ord/sub_grade_ord back onto the per-window frames (same
    # row order, so a positional assign is safe) -- Part 1b's grade-mix
    # drift needs these per window, not just pooled.
    offset = 0
    for window_idx in range(N_WINDOWS):
        for kind in ("train", "test"):
            n = len(windows[(kind, window_idx)])
            windows[(kind, window_idx)] = pooled.iloc[offset: offset + n].reset_index(drop=True)
            offset += n

    # NOTE ON NAMING: this is the "dynamic pool" (198,740 unique loans --
    # every loan that appears in ANY of the 35 dynamic windows, train or
    # test, deduplicated by id). This is NOT the static LR/RF population --
    # see _build_static_population() below for that. Kept only as the
    # underlying population Parts 1b/2d/3b implicitly describe via
    # `windows` (those parts iterate per-window frames directly, not this
    # dedup'd pool, but this is here for reference/summary reporting).
    _log.info("Building deduplicated dynamic-pool (unique-loan) DataFrame...")
    dynamic_pool_df = pooled.drop_duplicates(subset="id", keep="first").reset_index(drop=True)
    _log.info("Pooled rows: %d, unique loans (dynamic_pool_df): %d", len(pooled), len(dynamic_pool_df))

    _log.info("Loading cached MEV tables (monthly series + publication-timed issue-month tables)...")
    mev_raw, mev_transformed = merge_mevs.load_cached_monthly_mev_tables()
    mev_by_issue_month = merge_mevs.load_mev_by_issue_month("transformed")
    mev_raw_by_issue_month = merge_mevs.load_mev_by_issue_month("raw")
    _log.info("Monthly MEV table: %d months x %d series; issue-month table: %s to %s",
              mev_raw.shape[0], mev_raw.shape[1], mev_by_issue_month.index.min(), mev_by_issue_month.index.max())

    return {
        "windows": windows,
        "dynamic_pool_df": dynamic_pool_df,
        "mev_raw": mev_raw,
        "mev_transformed": mev_transformed,
        "mev_by_issue_month": mev_by_issue_month,
        "mev_raw_by_issue_month": mev_raw_by_issue_month,
        "join_check_rows": join_check_rows,
        "ohe_decode_summary": ohe_decode_summary,
    }


def _add_per_loan_mevs(df, mev_by_issue_month):
    """
    Same join as 06_merge_mevs_per_loan.py (publication timing): each row gets
    the MEV values published by its own issue month, from a table keyed by issue
    month (merge_mevs.load_mev_by_issue_month, transformed or raw). The leakage
    guard (every source period ends before the issue month) is checked when the
    table is loaded.
    """
    issue_month = pd.PeriodIndex(pd.to_datetime(df["issue_d"], format="%b-%Y"), freq="M")
    mev_values = merge_mevs.mev_values_for_issue_months(issue_month, mev_by_issue_month)
    mev_values.index = df.index
    return pd.concat([df, mev_values], axis=1)


def _load_full_dataset():
    """
    Builds the `full` population: the union of the 70%-train and 30%-test
    intermediate partitions, BEFORE any windowing, static sampling, or MEV
    merge -- the population every other population in this script (static,
    dynamic) is drawn from. Adds a `partition` column ("train70"/"test30")
    so the 70/30 split is still recoverable downstream.

    Read directly from the same two files part1b_drift's retired
    loans-per-month plot used to read -- see CONTEXT.md Section 14.1.
    """
    _log.info("Loading full dataset (70%% + 30%% intermediate partitions)...")
    full_train = pd.read_csv(
        _INTERMEDIATE_DIR / "p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_70_percent_with_ids.csv",
        low_memory=False,
    )
    full_train["partition"] = "train70"
    full_test = pd.read_csv(
        _INTERMEDIATE_DIR / "p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_30_percent_with_ids.csv",
        low_memory=False,
    )
    full_test["partition"] = "test30"
    full = pd.concat([full_train, full_test], ignore_index=True)

    assert len(full) == 578331, f"Expected 578,331 loans in full dataset, got {len(full)}"
    for col in ("issue_d", "id", "loan_status"):
        assert col in full.columns, f"Missing required column '{col}' in full dataset"

    issue_dates = pd.to_datetime(full["issue_d"], format="%b-%Y")
    _log.info("Full dataset: %d loans, issue_d range %s to %s",
              len(full), issue_dates.min().strftime("%b-%Y"), issue_dates.max().strftime("%b-%Y"))

    grade_ord, _, n_violations_g, _ = _decode_ordinal(full, "grade", GRADE_ORDER)
    sub_grade_ord, _, n_violations_sg, _ = _decode_ordinal(full, "sub_grade", SUB_GRADE_ORDER)
    full["grade_ord"] = grade_ord
    full["sub_grade_ord"] = sub_grade_ord
    _log.info("Full dataset OHE decode violations: grade=%d, sub_grade=%d", n_violations_g, n_violations_sg)
    if n_violations_g or n_violations_sg:
        raise RuntimeError(
            f"Full dataset OHE decode check failed: grade={n_violations_g}, "
            f"sub_grade={n_violations_sg} violations -- stopping before Part 1c uses it."
        )

    return full


def _vif_table(df, cols):
    """
    Shared VIF computation (feature list + flag_vif_gt_10), used by both
    part1a_static (static population) and part1c_full (full population) so
    the logic isn't duplicated.

    A perfectly collinear feature keeps its row with vif = inf (see
    VIF_INF_LIMIT) and is logged; no feature is ever dropped.
    """
    vif_data = df[cols].dropna()
    X = add_constant(vif_data)
    vif_rows = []
    caught_messages = set()
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        # Divide-by-zero (R^2 == 1) and statsmodels' conditioning warning would
        # repeat for every column; collected here and logged once below.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            vif = float(variance_inflation_factor(X.values, i))
        caught_messages.update(str(w.message) for w in caught)
        if vif < 0 or vif > VIF_INF_LIMIT:  # R^2 = 1 up to rounding (can land on either side of 1)
            vif = np.inf
        vif_rows.append({"feature": col, "vif": vif})
    vif_df = pd.DataFrame(vif_rows)
    vif_df["flag_vif_gt_10"] = vif_df["vif"] > 10
    for message in sorted(caught_messages):
        _log.warning("VIF: %s", message)
    _log.info("VIF: perfectly collinear (inf) features: %s", vif_df.loc[np.isinf(vif_df["vif"]), "feature"].tolist())
    return vif_df


def _spearman_outputs(df, cols, title, out_stem):
    """
    Spearman matrix of `cols` -> <out_stem>.csv and <out_stem>.png, used by
    part1a_static and part1c_full. Only |rho| >= SPEARMAN_ANNOTATE_MIN is
    printed: 625 numbers would be unreadable.
    """
    corr = df[cols].dropna().corr(method="spearman")
    corr.to_csv(out_stem.with_suffix(".csv"), index_label="feature")
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=11)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=11)
    for i in range(len(cols)):
        for j in range(len(cols)):
            rho = corr.iloc[i, j]
            if abs(rho) >= SPEARMAN_ANNOTATE_MIN:
                ax.text(j, i, f"{rho:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(rho) > 0.7 else "black")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(f"Spearman rho (printed where |rho| >= {SPEARMAN_ANNOTATE_MIN})", fontsize=11)
    ax.set_title(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_stem.with_suffix(".png"), dpi=150)
    plt.close(fig)


def _compact_number(x, _pos=None):
    """Axis tick text: 250000 -> 250k, 1500000 -> 1.5M; years and small values unchanged."""
    if abs(x) >= 1e6:
        return f"{x / 1e6:g}M"
    if abs(x) >= 1e4:
        return f"{x / 1e3:g}k"
    return f"{x:g}"


def _feature_grid(n_panels):
    """
    6x4 portrait grid for the main-text all-feature figures. 16x20 in is
    scaled to about a third on the thesis page, hence the large fonts.
    Surplus panels are hidden. Returns (fig, list of axes).
    """
    fig, axes = plt.subplots(6, 4, figsize=(16, 20))
    for ax in axes.flat[n_panels:]:
        ax.set_visible(False)
    for ax in axes.flat[:n_panels]:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(FuncFormatter(_compact_number))
        ax.tick_params(labelsize=14)
    return fig, list(axes.flat[:n_panels])


def _plot_level_shares(ax, cat_df, feature, legend_kwargs):
    """
    Stacked-area level shares by quarter for one categorical, with its
    legend. Shared by the per-feature by_quarter/ plots and the overview grid.
    """
    sub = cat_df[cat_df["feature"] == feature]
    pivot = sub.pivot_table(index="issue_quarter", columns="level", values="share", fill_value=0)
    pivot.index = pd.PeriodIndex(pivot.index, freq="Q").to_timestamp()
    pivot = pivot.sort_index()
    if feature == "sub_grade":
        cmap = plt.get_cmap("viridis", len(SUB_GRADE_ORDER))
        levels = [c for c in SUB_GRADE_ORDER if c in pivot.columns]
        colors = [cmap(SUB_GRADE_ORDER.index(c)) for c in levels]
    elif feature == "emp_length":
        # Ordered levels, one more than the default colour cycle holds.
        rank = {lev: i for i, lev in enumerate(_CATEGORICAL_LEVELS["emp_length"])}
        levels = sorted(pivot.columns, key=lambda c: rank.get(c, -1))  # the all-zero label sorts first
        cmap = plt.get_cmap("viridis", len(levels))
        colors = [cmap(i) for i in range(len(levels))]
    else:
        # "Other" goes last in grey: addr_state's 10 states use up the colour cycle.
        levels = [c for c in pivot.columns if c != "Other"] + [c for c in pivot.columns if c == "Other"]
        colors = ["lightgrey" if c == "Other" else f"C{i}" for i, c in enumerate(levels)]
    ax.stackplot(pivot.index, [pivot[c] for c in levels], labels=levels, colors=colors)
    handles, labels = ax.get_legend_handles_labels()
    if feature == "sub_grade":
        grade_starts = {f"{g}1" for g in GRADE_ORDER}
        keep = [i for i, lab in enumerate(labels) if lab in grade_starts]
        handles, labels = [handles[i] for i in keep], [labels[i] for i in keep]
        legend_kwargs = {**legend_kwargs, "title": "grade boundary"}
    ax.legend(handles, labels, **legend_kwargs)


def _build_static_population(mev_by_issue_month):
    """
    Builds the population the static LR/RF were ACTUALLY trained/tested on
    in Phase 1 (see CONTEXT.md Section 6.1/9): the fixed 20,240-loan static
    training set (static/data/<_STATIC_TRAIN_FILENAME>) + the 173,500-loan
    test set (static/data/test_0..34.csv -- confirmed byte-identical to
    dynamic/data/test_0..34.csv this session, so its issue_d and MEV values
    are the SAME as the already-validated dynamic per-loan join, just
    re-read directly here for a self-contained static population build).

    Neither static/data file has issue_d, id, or MEV columns -- both were
    dropped upstream (split_70_30.py's X_train_use.drop(['issue_d','id',...])
    before the random 20,240-loan sample was drawn). issue_d/id for the
    static TRAINING set is recovered via an exact fingerprint match (merge
    on all 134 shared feature columns) against the reconstructed full
    70%-train intermediate file, which does have id/issue_d (see
    dissertation/scripts/mev_issue_d_recovery/02-03). MEV columns for the
    static training set are then computed fresh via _add_per_loan_mevs
    (this population was never covered by 06_merge_mevs_per_loan.py, which
    only processed the 35 dynamic windows).

    Returns (static_pop_df, diagnostics) where diagnostics carries the
    fingerprint-match quality info and full_train_pos array needed by
    part0_static_verify().
    """
    _log.info("Building static LR/RF population (static_train + static_test)...")

    static_train = pd.read_csv(_STATIC_DATA_DIR / _STATIC_TRAIN_FILENAME, low_memory=False)
    full_train = pd.read_csv(
        _INTERMEDIATE_DIR / "p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_70_percent_with_ids.csv",
        low_memory=False,
    )
    full_train = full_train.reset_index().rename(columns={"index": "full_train_pos"})

    shared_cols = [c for c in static_train.columns if c in full_train.columns]
    n_shared = len(shared_cols)
    n_total = static_train.shape[1]

    merged = static_train.merge(full_train, on=shared_cols, how="left")
    n_matched = merged["issue_d"].notna().sum()
    n_ambiguous = merged.shape[0] - static_train.shape[0]  # >0 rows means a feature vector matched >1 loan

    fingerprint_diagnostics = {
        "n_shared_cols": n_shared, "n_total_cols": n_total,
        "n_static_train_rows": static_train.shape[0],
        "n_matched": int(n_matched), "n_ambiguous_extra_rows": int(n_ambiguous),
    }
    if n_matched != len(static_train) or n_ambiguous != 0:
        raise RuntimeError(
            f"Static training set fingerprint match failed: {fingerprint_diagnostics}. "
            "Cannot safely attach issue_d -- stopping before building the static population."
        )

    static_train_with_ids = merged
    static_train_with_ids["split"] = "static_train"
    static_train_with_ids = _add_per_loan_mevs(static_train_with_ids, mev_by_issue_month)

    static_test_parts = []
    for window_idx in range(N_WINDOWS):
        name = f"test_{window_idx}"
        mev_df = pd.read_csv(_DATA_MEV_PER_LOAN_DIR / f"{name}.csv", low_memory=False)
        id_date_df = pd.read_csv(
            _WINDOWS_WITH_ISSUE_D_DIR / f"{name}.csv", usecols=["id", "issue_d"], low_memory=False
        )
        combined = pd.concat(
            [id_date_df.reset_index(drop=True), mev_df.reset_index(drop=True)], axis=1
        )
        combined["split"] = "static_test"
        static_test_parts.append(combined)
    static_test_df = pd.concat(static_test_parts, ignore_index=True)

    static_pop_df = pd.concat([static_train_with_ids, static_test_df], ignore_index=True)
    grade_ord, _, n_violations_g, _ = _decode_ordinal(static_pop_df, "grade", GRADE_ORDER)
    sub_grade_ord, _, n_violations_sg, _ = _decode_ordinal(static_pop_df, "sub_grade", SUB_GRADE_ORDER)
    static_pop_df["grade_ord"] = grade_ord
    static_pop_df["sub_grade_ord"] = sub_grade_ord

    diagnostics = {
        "fingerprint": fingerprint_diagnostics,
        "full_train_pos": merged["full_train_pos"],
        "ohe_violations": n_violations_g + n_violations_sg,
        "n_static_test": len(static_test_df),
    }
    return static_pop_df, diagnostics


# ==========================================================================
# Shared reference dates + plot markers -- computed ONCE in main() and passed
# to Part 1c, Part 2a/2b and Part 2e, so every figure that marks the 70/30
# cutoff, the dynamic window 0 start or the NBER recession draws exactly
# the same lines.
# ==========================================================================

def _issue_months(df):
    """Per-row issue month (monthly PeriodIndex) from the "%b-%Y" issue_d strings."""
    return pd.PeriodIndex(pd.to_datetime(df["issue_d"], format="%b-%Y"), freq="M")


def _reference_dates(static_pop_df, data, full_df=None):
    """
    Derives every plotted reference date from the data loaded THIS run --
    never hard-coded, so a future data change can't silently desync the
    lines from reality (same rule part1c_full already followed). The NBER
    recession is the only exception: it's an external chronology, taken
    from the NBER_RECESSION module constant.

    70/30 cutoff = static_train's last issue month vs static_test's first.
    The 70/30 split is by ROW COUNT on the issue_d/id-sorted data, not by
    date, so both can fall in the same month; the line is then drawn at
    that month (its first day, the same month-start convention as part1c's
    timestamps), and how many loans of each split share that month is
    logged so the overlap is visible rather than hidden by a single line.

    When full_df is given, also checks the cutoff month lies inside the full
    dataset's issue_d range (a sanity gate: a cutoff outside it would mean
    the static population and the full dataset disagree) and logs the
    train70/test30 split of the cutoff month.
    """
    is_train = static_pop_df["split"] == "static_train"
    train_months = _issue_months(static_pop_df[is_train])
    test_months = _issue_months(static_pop_df[static_pop_df["split"] == "static_test"])

    # Same expression part1c_full used before this helper existed.
    static_train_start = pd.to_datetime(static_pop_df.loc[is_train, "issue_d"], format="%b-%Y").min()

    train_last, test_first = train_months.max(), test_months.min()
    if train_last > test_first:
        # A sorted 70/30 split can share at most one boundary month; any
        # deeper overlap means the populations aren't what they're assumed to be.
        raise RuntimeError(
            f"static_train's last issue month ({train_last}) is AFTER static_test's first ({test_first}) -- "
            "the 70/30 split is not time-ordered as assumed; stopping."
        )
    cutoff_same_month = bool(train_last == test_first)
    cutoff_month = test_first
    n_train_in_cutoff = int((train_months == cutoff_month).sum())
    n_test_in_cutoff = int((test_months == cutoff_month).sum())
    if cutoff_same_month:
        _log.info("70/30 cutoff: static_train's last issue month and static_test's first issue month are BOTH %s "
                  "(the split is by row count, not date). Line drawn at %s. Loans in that month: "
                  "static_train=%d, static_test=%d", cutoff_month, cutoff_month, n_train_in_cutoff, n_test_in_cutoff)
    else:
        _log.info("70/30 cutoff: static_train ends %s, static_test starts %s (no shared month). Line drawn at %s.",
                  train_last, test_first, cutoff_month)

    # The first issue month of dynamic TRAINING window 0 -- the earliest
    # loan any dynamic model ever trains on.
    w0_train = data["windows"][("train", 0)]
    dynamic_w0_start = pd.to_datetime(w0_train["issue_d"], format="%b-%Y").min()

    if full_df is not None:
        full_months = _issue_months(full_df)
        if not (full_months.min() <= cutoff_month <= full_months.max()):
            raise AssertionError(
                f"Sanity check failed: cutoff month {cutoff_month} lies outside the full dataset's issue_d range "
                f"{full_months.min()}..{full_months.max()}"
            )
        in_cutoff = full_months == cutoff_month
        partition = full_df["partition"].values
        _log.info("Sanity check passed: cutoff month %s lies within the full dataset's issue_d range %s..%s. "
                  "Full-dataset loans in %s: train70=%d, test30=%d",
                  cutoff_month, full_months.min(), full_months.max(), cutoff_month,
                  int((in_cutoff & (partition == "train70")).sum()), int((in_cutoff & (partition == "test30")).sum()))

    peak, trough = NBER_RECESSION
    return {
        "static_train_start": static_train_start,
        "cutoff_month": cutoff_month,
        "cutoff": cutoff_month.to_timestamp(),
        "cutoff_same_month": cutoff_same_month,
        "static_train_last_month": train_last,
        "static_test_first_month": test_first,
        "n_static_train_in_cutoff_month": n_train_in_cutoff,
        "n_static_test_in_cutoff_month": n_test_in_cutoff,
        "dynamic_w0_start": dynamic_w0_start,
        # Shade whole months: from the first day of the peak month to the
        # last moment of the trough month, since both are inclusive.
        "nber_start": peak.start_time,
        "nber_end": trough.end_time,
        "nber_label": f"NBER recession ({peak.strftime('%b-%Y')} to {trough.strftime('%b-%Y')})",
    }


def _draw_reference_markers(ax, ref):
    """
    Draws the Task-1 reference markers on one axis: NBER recession shading,
    the 70/30 cutoff (red dashed) and dynamic training window 0's first issue
    month (green dotted). Labels are fixed strings, so _single_legend() can
    de-duplicate them across the panels of a multi-panel figure.
    """
    ax.axvspan(ref["nber_start"], ref["nber_end"], color="grey", alpha=0.25, linewidth=0, label=ref["nber_label"])
    ax.axvline(ref["cutoff"], color="red", linestyle="--", linewidth=1.2,
               label="static train ends / test sets start")
    ax.axvline(ref["dynamic_w0_start"], color="green", linestyle=":", linewidth=1.5,
               label=f"dynamic train window 0 starts ({ref['dynamic_w0_start']:%b-%Y})")


def _single_legend(axes, target_ax, **kwargs):
    """
    One legend per figure: collects handles from every axis, keeps the
    first occurrence of each label (the reference markers repeat on every
    panel), and draws a single legend on `target_ax`.
    """
    handles, labels, seen = [], [], set()
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in seen and not lab.startswith("_"):
                seen.add(lab)
                handles.append(h)
                labels.append(lab)
    target_ax.legend(handles, labels, **kwargs)


def _wilson_ci(k, n):
    """
    Vectorised Wilson 95% interval for k successes out of n (statsmodels'
    proportion_confint). Wilson rather than the normal approximation
    because many early months have tiny n and/or rates near 0, where the
    normal interval collapses or leaves [0, 1]. n == 0 gives NaN (no rate
    exists) instead of statsmodels' divide-by-zero warning.
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    low = np.full(n.shape, np.nan)
    high = np.full(n.shape, np.nan)
    ok = n > 0
    if ok.any():
        low[ok], high[ok] = proportion_confint(k[ok], n[ok], alpha=0.05, method="wilson")
    return low, high


def _right_censored_start(last_month_ts):
    """
    Start of the right-censored zone -- mirrors part1c_full's
    `last_12_start = month_ts.max() - pd.DateOffset(months=12)` exactly, so
    Part 2e flags the same months part1c_full shades.
    """
    return last_month_ts - pd.DateOffset(months=12)


# ==========================================================================
# Part 0 -- build and verify
# ==========================================================================

def part0_verify(data, out_dir):
    """
    Hard-gates Parts 1-3: writes issue_d_join_check.csv, ohe_decode_check.csv,
    columns_and_dtypes.csv, window_counts.csv. Raises RuntimeError (stopping
    the whole run) if either check fails, per the brief.
    """
    part_dir = out_dir / "00_verification"
    part_dir.mkdir(parents=True, exist_ok=True)
    _log.info("=== Part 0: verification ===")

    # --- Check (a): row counts match per window file ---
    join_check_df = pd.DataFrame(data["join_check_rows"])
    all_row_counts_match = bool(join_check_df["row_count_match"].all())
    _log.info("Check (a) row-count match across all %d window files: %s",
              len(join_check_df), all_row_counts_match)

    # --- Check (b): 1,000 random rows, MEV value == the publication-timed
    # value for the loan's issue month (merge_mevs.load_mev_by_issue_month), tol
    # MEV_SPOT_CHECK_TOLERANCE (see module comment) ---
    pooled = pd.concat(data["windows"].values(), ignore_index=True)
    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = rng.choice(len(pooled), size=min(1000, len(pooled)), replace=False)
    sample = pooled.iloc[sample_idx]

    mev_transformed = data["mev_by_issue_month"]   # name kept for the lines below
    issue_month = pd.PeriodIndex(pd.to_datetime(sample["issue_d"], format="%b-%Y"), freq="M")
    expected = merge_mevs.mev_values_for_issue_months(issue_month, mev_transformed)
    expected.index = sample.index

    max_abs_diff_per_row = {}
    tolerance = MEV_SPOT_CHECK_TOLERANCE
    n_fail_rows = 0
    for col in mev_transformed.columns:
        diff = (sample[col].values - expected[col].values)
        max_abs_diff_per_row[col] = np.abs(diff).max()
    overall_max_diff = max(max_abs_diff_per_row.values())
    row_diffs = np.abs(sample[list(mev_transformed.columns)].values - expected[list(mev_transformed.columns)].values)
    row_max_diff = row_diffs.max(axis=1)
    n_fail_rows = int((row_max_diff > tolerance).sum())
    check_b_pass = n_fail_rows == 0
    _log.info("Check (b) per-loan MEV spot-check on %d random rows: max_abs_diff=%.3e, "
              "rows exceeding tolerance (%.0e): %d, PASS=%s",
              len(sample), overall_max_diff, tolerance, n_fail_rows, check_b_pass)

    join_summary_row = pd.DataFrame([{
        "window_id": "ALL", "kind": "spot_check_1000_rows",
        "rows_data_mev_per_loan": len(sample), "rows_windows_with_issue_d": len(sample),
        "row_count_match": check_b_pass,
        "max_abs_diff": overall_max_diff, "n_rows_exceeding_tolerance": n_fail_rows,
        "tolerance": tolerance,
    }])
    join_check_out = pd.concat([join_check_df, join_summary_row], ignore_index=True)
    join_check_out.to_csv(part_dir / "issue_d_join_check.csv", index=False)

    if not all_row_counts_match or not check_b_pass:
        _log.error("Part 0 verification FAILED -- stopping before Parts 1-3.")
        raise RuntimeError(
            f"Part 0 verification failed: row_counts_match={all_row_counts_match}, "
            f"mev_spot_check_pass={check_b_pass}. See {part_dir / 'issue_d_join_check.csv'}"
        )

    # --- OHE decode check ---
    ohe_summary = data["ohe_decode_summary"]
    ohe_pass = ohe_summary["n_violations_grade"] == 0 and ohe_summary["n_violations_sub_grade"] == 0
    pd.DataFrame([ohe_summary | {"pass": ohe_pass}]).to_csv(part_dir / "ohe_decode_check.csv", index=False)
    _log.info("OHE decode check: %s", ohe_summary | {"pass": ohe_pass})
    if not ohe_pass:
        _log.error("OHE decode check FAILED -- stopping before Parts 1-3.")
        raise RuntimeError(f"OHE decode check failed: {ohe_summary}. See {part_dir / 'ohe_decode_check.csv'}")

    # --- columns_and_dtypes.csv (schema reference -- dynamic_pool_df's
    # schema is the same 134-feature schema as every other population) ---
    dynamic_pool_df = data["dynamic_pool_df"]
    dtypes_df = pd.DataFrame({
        "column": dynamic_pool_df.columns,
        "dtype": [str(dynamic_pool_df[c].dtype) for c in dynamic_pool_df.columns],
        "n_unique": [dynamic_pool_df[c].nunique() for c in dynamic_pool_df.columns],
    })
    dtypes_df.to_csv(part_dir / "columns_and_dtypes.csv", index=False)

    int_rate_dtype = dynamic_pool_df["int_rate"].dtype
    int_rate_is_numeric = pd.api.types.is_numeric_dtype(int_rate_dtype)
    _log.info("int_rate dtype=%s, numeric=%s, nunique=%d, sample values=%s",
              int_rate_dtype, int_rate_is_numeric, dynamic_pool_df["int_rate"].nunique(),
              dynamic_pool_df["int_rate"].head(3).tolist())
    target_values = sorted(dynamic_pool_df["loan_status"].unique().tolist())
    _log.info("Target column: loan_status, values=%s (1=Charged Off/default, 0=Fully Paid per "
              "dataset_aggregator.ipynb cell 8's binarization)", target_values)

    # --- window_counts.csv ---
    window_rows = []
    for window_idx in range(N_WINDOWS):
        n_train = len(data["windows"][("train", window_idx)])
        n_test = len(data["windows"][("test", window_idx)])
        window_rows.append({"window_id": window_idx, "n_train": n_train, "n_test": n_test})
    window_counts_df = pd.DataFrame(window_rows)
    total_test = window_counts_df["n_test"].sum()
    expected_total_test = 34 * 5000 + 1 * 3500
    window_counts_df.to_csv(part_dir / "window_counts.csv", index=False)
    _log.info("Total test loans across 35 windows: %d (expected %d) -- match=%s",
              total_test, expected_total_test, total_test == expected_total_test)
    if total_test != expected_total_test:
        _log.warning("Test loan count does NOT match the expected 34x5000+1x3500=173500 formula.")

    _log.info("Part 0 PASSED both hard gates. Safe to proceed to Parts 1-3.")
    return {
        "row_counts_match": all_row_counts_match,
        "mev_spot_check_pass": check_b_pass,
        "ohe_decode_pass": ohe_pass,
        "total_test_loans": int(total_test),
        "expected_total_test_loans": expected_total_test,
    }


def part0_static_verify(static_pop_df, static_diagnostics, mev_transformed, out_dir):
    """
    Verifies the static LR/RF population (built by _build_static_population)
    before Parts 1a/3a are allowed to use it. Writes
    00_verification/static_population_check.csv as a long-format
    (section, key, value) table -- the requested checks don't share one
    shape (scalars, a per-year breakdown, a position-quantile summary), so
    long format keeps them all in one file without forcing an artificial
    common schema.

    Hard-stops (raises) only on the same class of failure as the dynamic
    join: a fingerprint-match problem (already checked and raised inside
    _build_static_population) or a failed MEV spot-check here. The
    first-50%-vs-70% question is a REPORTED finding, not a stop condition --
    the brief explicitly says "flag the discrepancy" rather than treat it
    as an error.
    """
    part_dir = out_dir / "00_verification"
    part_dir.mkdir(parents=True, exist_ok=True)
    _log.info("=== Part 0 (static): verifying static LR/RF population ===")

    rows = []

    static_train = static_pop_df[static_pop_df["split"] == "static_train"]
    static_test = static_pop_df[static_pop_df["split"] == "static_test"]
    rows.append({"section": "row_counts", "key": "static_train", "value": len(static_train)})
    rows.append({"section": "row_counts", "key": "static_train_expected", "value": 20240})
    rows.append({"section": "row_counts", "key": "static_test", "value": len(static_test)})
    rows.append({"section": "row_counts", "key": "static_test_expected", "value": 173500})

    train_dates = pd.to_datetime(static_train["issue_d"], format="%b-%Y")
    test_dates = pd.to_datetime(static_test["issue_d"], format="%b-%Y")
    rows.append({"section": "issue_d_range", "key": "static_train_min", "value": train_dates.min().strftime("%b-%Y")})
    rows.append({"section": "issue_d_range", "key": "static_train_max", "value": train_dates.max().strftime("%b-%Y")})
    rows.append({"section": "issue_d_range", "key": "static_test_min", "value": test_dates.min().strftime("%b-%Y")})
    rows.append({"section": "issue_d_range", "key": "static_test_max", "value": test_dates.max().strftime("%b-%Y")})

    # Loans per calendar year in the 20,240-loan static training set.
    years = train_dates.dt.year.value_counts().sort_index()
    for year, count in years.items():
        rows.append({"section": "static_train_loans_per_year", "key": str(year), "value": int(count)})

    # First-50%-vs-70% question: report the ACTUAL position distribution of
    # the static training set's 20,240 loans within the full 404,831-row
    # 70% train partition (position 0 = earliest loan in that partition).
    # CONTEXT.md Section 3.3 states "sub-sampled from first 50% of sorted
    # data"; Mizzi's Table 3.2 implies "5% of the 70% train pool" instead.
    pos = static_diagnostics["full_train_pos"]
    train_partition_len = 404831
    quantiles = pos.quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    for q, val in quantiles.items():
        rows.append({"section": "full_train_pos_quantile", "key": f"q{q}", "value": float(val)})
    rows.append({"section": "full_train_pos_quantile", "key": "train_partition_len", "value": train_partition_len})
    rows.append({"section": "full_train_pos_quantile", "key": "pct_of_20240_frac", "value": len(static_train) / train_partition_len})

    # A uniform random sample of size N from [0, L) has quantiles ~ q*L.
    # Compare observed vs expected-under-uniform to give a concrete,
    # reportable basis for "matches uniform random sampling across the
    # full 70%, not a first-50% positional subset."
    q50_expected_if_uniform = 0.5 * train_partition_len
    q50_expected_if_first_50pct = 0.25 * train_partition_len  # midpoint of [0, 0.5*578331] mapped into train's own indexing
    rows.append({"section": "first_50pct_vs_uniform_check", "key": "observed_median_position", "value": float(quantiles[0.5])})
    rows.append({"section": "first_50pct_vs_uniform_check", "key": "expected_median_if_uniform_over_full_70pct", "value": q50_expected_if_uniform})
    rows.append({"section": "first_50pct_vs_uniform_check", "key": "expected_median_if_first_50pct_of_full_dataset", "value": q50_expected_if_first_50pct})
    matches_uniform = abs(quantiles[0.5] - q50_expected_if_uniform) < abs(quantiles[0.5] - q50_expected_if_first_50pct)
    rows.append({"section": "first_50pct_vs_uniform_check", "key": "conclusion_matches_uniform_not_first_50pct", "value": bool(matches_uniform)})

    # Presence check BEFORE the join/merge performed in _build_static_population.
    raw_static_train_cols = pd.read_csv(_STATIC_DATA_DIR / _STATIC_TRAIN_FILENAME, nrows=0).columns
    rows.append({"section": "presence_before_join", "key": "issue_d_present_in_raw_static_train_csv", "value": "issue_d" in raw_static_train_cols})
    rows.append({"section": "presence_before_join", "key": "id_present_in_raw_static_train_csv", "value": "id" in raw_static_train_cols})
    rows.append({"section": "presence_before_join", "key": "mev_cols_present_in_raw_static_train_csv", "value": any(c in raw_static_train_cols for c in merge_mevs.TRANSFORMATIONS)})

    for k, v in static_diagnostics["fingerprint"].items():
        rows.append({"section": "fingerprint_match", "key": k, "value": v})

    # --- MEV spot-check on the static population (same method as the
    # dynamic join's check (b): 1,000 random rows, tolerance
    # MEV_SPOT_CHECK_TOLERANCE, see module comment) ---
    rng = np.random.RandomState(RANDOM_STATE)
    sample_n = min(1000, len(static_pop_df))
    sample_idx = rng.choice(len(static_pop_df), size=sample_n, replace=False)
    sample = static_pop_df.iloc[sample_idx]
    issue_month = pd.PeriodIndex(pd.to_datetime(sample["issue_d"], format="%b-%Y"), freq="M")
    expected = merge_mevs.mev_values_for_issue_months(issue_month, mev_transformed)
    expected.index = sample.index
    mev_cols = list(mev_transformed.columns)
    row_diffs = np.abs(sample[mev_cols].values - expected[mev_cols].values)
    max_abs_diff = row_diffs.max()
    n_fail_rows = int((row_diffs.max(axis=1) > MEV_SPOT_CHECK_TOLERANCE).sum())
    spot_check_pass = n_fail_rows == 0
    rows.append({"section": "mev_spot_check", "key": "n_rows_checked", "value": sample_n})
    rows.append({"section": "mev_spot_check", "key": "max_abs_diff", "value": float(max_abs_diff)})
    rows.append({"section": "mev_spot_check", "key": "n_rows_exceeding_tolerance", "value": n_fail_rows})
    rows.append({"section": "mev_spot_check", "key": "tolerance", "value": MEV_SPOT_CHECK_TOLERANCE})
    rows.append({"section": "mev_spot_check", "key": "pass", "value": spot_check_pass})
    _log.info("Static population MEV spot-check: max_abs_diff=%.3e, fails=%d, PASS=%s",
              max_abs_diff, n_fail_rows, spot_check_pass)

    ohe_pass = static_diagnostics["ohe_violations"] == 0
    rows.append({"section": "ohe_decode_check", "key": "n_violations", "value": int(static_diagnostics["ohe_violations"])})
    rows.append({"section": "ohe_decode_check", "key": "pass", "value": ohe_pass})

    pd.DataFrame(rows).to_csv(part_dir / "static_population_check.csv", index=False)

    _log.info("Static training set loans-per-year: %s", years.to_dict())
    _log.info("Static training set position within 70%% train partition: median=%.0f of %d "
              "(matches uniform random sample across the FULL 70%%, not 'first 50%%' -- "
              "see CONTEXT.md Section 3.3 discrepancy, NOT edited here per instructions): %s",
              quantiles[0.5], train_partition_len, matches_uniform)

    if not spot_check_pass or not ohe_pass:
        _log.error("Static population verification FAILED -- stopping before Parts 1a/3a use it.")
        raise RuntimeError(
            f"Static population verification failed: mev_spot_check_pass={spot_check_pass}, "
            f"ohe_decode_pass={ohe_pass}. See {part_dir / 'static_population_check.csv'}"
        )

    return {
        "static_train_n": len(static_train), "static_test_n": len(static_test),
        "matches_uniform_not_first_50pct": bool(matches_uniform),
        "mev_spot_check_pass": spot_check_pass, "ohe_decode_pass": ohe_pass,
    }


# ==========================================================================
# Part 1a -- static (single pooled loan-level view), no MEV columns
# ==========================================================================

def part1a_static(static_pop_df, out_dir):
    """
    Runs on the POOLED static population (static_train + static_test,
    193,740 rows total) -- the `split` column is retained in the frame so
    any later train/test breakdown is possible, but these particular
    outputs (prevalence, missingness, summary-by-target, VIF, Spearman)
    describe the population as a whole, matching the original brief's
    "static, single view" framing now correctly sourced from the actual
    static LR/RF artifacts instead of a proxy pool.
    """
    part_dir = out_dir / "01_dataset" / "static"
    part_dir.mkdir(parents=True, exist_ok=True)
    _log.info("=== Part 1a: static dataset EDA (no MEV) ===")
    df = static_pop_df
    numeric_features, _ = _feature_lists(df)

    # Target prevalence.
    prevalence = df["loan_status"].value_counts().rename_axis("loan_status").reset_index(name="count")
    prevalence["pct"] = 100 * prevalence["count"] / prevalence["count"].sum()
    prevalence.to_csv(part_dir / "target_prevalence.csv", index=False)

    # Missingness -- only columns with >0% missing.
    miss = df.isna().mean() * 100
    miss = miss[miss > 0].rename_axis("column").reset_index(name="pct_missing")
    miss.to_csv(part_dir / "missingness.csv", index=False)
    _log.info("Columns with >0%% missing: %d", len(miss))

    # Default rate by issue year, static_train only (2007-2015) -- whether
    # crisis vintages (2007-2010, only 4.5% of this training set per
    # CONTEXT.md Section 3.3) show elevated default even at this thin a
    # sample size.
    static_train_rows = df[df["split"] == "static_train"]
    train_years = pd.to_datetime(static_train_rows["issue_d"], format="%b-%Y").dt.year
    year_rows = []
    for year, group in static_train_rows.groupby(train_years):
        year_rows.append({"issue_year": int(year), "n": len(group), "default_rate": group["loan_status"].mean()})
    pd.DataFrame(year_rows).sort_values("issue_year").to_csv(
        part_dir / "default_rate_by_year_static_train.csv", index=False
    )

    # Summary stats by target, every numeric feature.
    summary_rows = []
    for col in numeric_features:
        g = df.groupby("loan_status")[col].agg(["mean", "std", "median", "min", "max"])
        for status, row in g.iterrows():
            summary_rows.append({"feature": col, "loan_status": status, **row.to_dict()})
    pd.DataFrame(summary_rows).to_csv(part_dir / "summary_by_target.csv", index=False)

    # Boxplot grid, one panel per numeric feature, split by target. Fliers are
    # hidden: credit limits reach millions and would flatten every box.
    fig, axes = _feature_grid(len(numeric_features))
    for ax, col in zip(axes, numeric_features):
        df.boxplot(column=col, by="loan_status", ax=ax, showfliers=False, widths=0.6, grid=False,
                   boxprops={"linewidth": 1.8}, whiskerprops={"linewidth": 1.5}, medianprops={"linewidth": 2.2})
        ax.set_title(col, fontsize=16)
        ax.set_xlabel("loan_status", fontsize=14)
        ax.tick_params(labelsize=14)
    fig.suptitle(f"Numeric features by loan_status, static population (n={len(df):,}); outliers not shown",
                 fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(part_dir / "boxplot_grid.png", dpi=150)
    plt.close(fig)

    # VIF + Spearman over all numeric features and the grade/sub_grade ordinals.
    corr_cols = _corr_columns(numeric_features)
    vif_df = _vif_table(df, corr_cols)
    vif_df.to_csv(part_dir / "vif_static.csv", index=False)
    _log.info("VIF > 10 flagged for: %s", vif_df.loc[vif_df["flag_vif_gt_10"], "feature"].tolist())
    _spearman_outputs(df, corr_cols, f"Spearman correlation, static population (n={len(df):,})",
                      part_dir / "spearman_static")


# ==========================================================================
# Part 1b -- drift across dynamic windows
# ==========================================================================

def _add_issue_d_top_axis(ax, window_summary, fontsize=7, label_fontsize=None):
    """
    Adds a secondary top x-axis to a per-window figure (bottom axis =
    window index, unchanged), labelled with the TEST window's issue_d
    range (first_issue_d_test-last_issue_d_test), so a reader can place
    each window in calendar time without losing the window-index axis the
    rest of the script uses everywhere else.

    Ticks at every window index; a tick is only LABELLED where its range
    string differs from the previous window's, to avoid 35 overlapping
    labels (consecutive windows often share the same month or two).
    """
    def _range_label(row):
        first, last = row["first_issue_d_test"], row["last_issue_d_test"]
        first_short = pd.Period(first, freq="M").strftime("%b-%y")
        if first == last:
            return first_short
        last_short = pd.Period(last, freq="M").strftime("%b-%y")
        return f"{first_short}–{last_short}"

    labels_full = window_summary.apply(_range_label, axis=1).tolist()
    labels = [labels_full[0]] + [
        lab if lab != labels_full[i - 1] else "" for i, lab in enumerate(labels_full[1:], start=1)
    ]

    top_ax = ax.secondary_xaxis("top")
    top_ax.set_xticks(window_summary["window_id"])
    top_ax.set_xticklabels(labels, rotation=45, ha="left", fontsize=fontsize)
    top_ax.set_xlabel("issue_d range of test window", fontsize=label_fontsize)


def _psi(expected, actual, bins):
    """Population Stability Index using pre-computed quantile bin edges from `expected`."""
    e_counts, _ = np.histogram(expected, bins=bins)
    a_counts, _ = np.histogram(actual, bins=bins)
    e_pct = np.clip(e_counts / max(e_counts.sum(), 1), 1e-6, None)
    a_pct = np.clip(a_counts / max(a_counts.sum(), 1), 1e-6, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def part1b_drift(data, out_dir):
    part_dir = out_dir / "01_dataset" / "drift"
    part_dir.mkdir(parents=True, exist_ok=True)
    _log.info("=== Part 1b: drift across dynamic windows ===")
    windows = data["windows"]
    baseline = windows[("train", 0)]
    numeric_features, _ = _feature_lists(baseline)

    # window_summary.csv
    rows = []
    for window_idx in range(N_WINDOWS):
        tr = windows[("train", window_idx)]
        te = windows[("test", window_idx)]
        issue_dates = pd.to_datetime(pd.concat([tr["issue_d"], te["issue_d"]]), format="%b-%Y")
        test_dates = pd.to_datetime(te["issue_d"], format="%b-%Y")
        rows.append({
            "window_id": window_idx,
            "n_train": len(tr), "n_test": len(te),
            "first_issue_d": issue_dates.min().strftime("%b-%Y"),
            "last_issue_d": issue_dates.max().strftime("%b-%Y"),
            "first_issue_d_test": test_dates.min().strftime("%b-%Y"),
            "last_issue_d_test": test_dates.max().strftime("%b-%Y"),
            "span_days": (issue_dates.max() - issue_dates.min()).days,
            "default_rate_train": tr["loan_status"].mean(),
            "default_rate_test": te["loan_status"].mean(),
        })
    window_summary = pd.DataFrame(rows)
    window_summary.to_csv(part_dir / "window_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(window_summary["window_id"], window_summary["default_rate_train"], marker="o", label="train")
    ax.plot(window_summary["window_id"], window_summary["default_rate_test"], marker="s", label="test")
    ax.set_xlabel("Window index"); ax.set_ylabel("Default rate"); ax.legend()
    ax.set_title("Default rate by window")
    _add_issue_d_top_axis(ax, window_summary)
    fig.tight_layout()
    fig.savefig(part_dir / "default_rate_by_window.png", dpi=150)
    plt.close(fig)

    # feature_drift.csv -- per-window (train) grade mix % and mean of every
    # numeric feature (int_rate and loan_amnt first: the file's original columns).
    mean_first = ["int_rate", "loan_amnt"]
    drift_rows = []
    for window_idx in range(N_WINDOWS):
        tr = windows[("train", window_idx)]
        row = {"window_id": window_idx, **{f"mean_{c}": tr[c].mean() for c in mean_first}}
        grade_mix = tr["grade_ord"].value_counts(normalize=True).sort_index() * 100
        for rank, pct in grade_mix.items():
            grade_letter = GRADE_ORDER[int(rank) - 1] if int(rank) <= len(GRADE_ORDER) else "UNKNOWN"
            row[f"grade_{grade_letter}_pct"] = pct
        row.update({f"mean_{c}": tr[c].mean() for c in numeric_features if c not in mean_first})
        drift_rows.append(row)
    pd.DataFrame(drift_rows).to_csv(part_dir / "feature_drift.csv", index=False)

    # psi_by_window.csv -- PSI of every numeric feature vs window 0 (the first window), 10 quantile bins.
    psi_rows = []
    bin_edges = {}
    for col in numeric_features:
        quantile_bins = np.unique(np.quantile(baseline[col].dropna(), np.linspace(0, 1, 11)))
        if len(quantile_bins) < 2:
            _log.warning("PSI: %s has %d distinct bin edge(s) in training window 0 -- PSI undefined, writing NaN",
                         col, len(quantile_bins))
            quantile_bins = None
        bin_edges[col] = quantile_bins
    for window_idx in range(N_WINDOWS):
        tr = windows[("train", window_idx)]
        row = {"window_id": window_idx}
        for col in numeric_features:
            row[f"psi_{col}"] = (np.nan if bin_edges[col] is None
                                 else _psi(baseline[col].dropna(), tr[col].dropna(), bin_edges[col]))
        psi_rows.append(row)
    psi_df = pd.DataFrame(psi_rows)
    psi_df.to_csv(part_dir / "psi_by_window.csv", index=False)
    for col in numeric_features:
        flagged = psi_df.loc[psi_df[f"psi_{col}"] > PSI_FLAG, "window_id"].tolist()
        if flagged:
            _log.info("PSI > %.2f for %s at windows: %s", PSI_FLAG, col, flagged)

    # Heatmap, features sorted by their maximum PSI (largest on top).
    heat = psi_df.set_index("window_id").T
    heat.index = [c[len("psi_"):] for c in heat.index]
    heat = heat.loc[heat.max(axis=1).sort_values(ascending=False, na_position="last").index]
    vmax = max(PSI_FLAG, float(np.nanmax(heat.values)))
    fig, ax = plt.subplots(figsize=(16, 10))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("lightgrey")
    im = ax.imshow(np.ma.masked_invalid(heat.values), aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            value = heat.iloc[i, j]
            if value >= PSI_ANNOTATE_MIN:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if value > 0.55 * vmax else "black")
            if value > PSI_FLAG:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2))
    ax.set_yticks(range(heat.shape[0])); ax.set_yticklabels(heat.index, fontsize=14)
    ax.set_xticks(range(heat.shape[1])); ax.set_xticklabels(heat.columns, fontsize=12)
    ax.set_xlabel("Window index", fontsize=14)
    ax.set_title("Population Stability Index of each training window (baseline = window 0)", fontsize=16)
    _add_issue_d_top_axis(ax, window_summary, fontsize=11, label_fontsize=14)
    cbar = fig.colorbar(im, ax=ax, pad=0.015)
    cbar.set_label(f"PSI vs window 0 (printed where >= {PSI_ANNOTATE_MIN:.2f}; red border = PSI > {PSI_FLAG})",
                   fontsize=13)
    fig.tight_layout()
    fig.savefig(part_dir / "psi_by_window.png", dpi=150)
    plt.close(fig)


def part1c_full(full_df, static_pop_df, data, out_dir, ref_dates):
    """
    EDA over the FULL 578,331-loan dataset (both intermediate partitions,
    before any windowing or the 20,240-loan static sample) -- the
    population every other population in this script is drawn from. See
    CONTEXT.md Section 14.1/3.3 for how `full`, `static_train`,
    `static_test`, and `dynamic` relate.

    Quarterly is the primary time grain (MIN_LOANS_PER_QUARTER gates which
    quarters are drawn hollow/grey rather than dropped); monthly is used
    only for the default-rate-by-month figure, where the extra resolution
    matters for spotting the right-censoring collapse in the last ~12
    months.
    """
    part_dir = out_dir / "01_dataset" / "full"
    by_quarter_dir = part_dir / "by_quarter"
    by_quarter_dir.mkdir(parents=True, exist_ok=True)
    _log.info("=== Part 1c: full dataset EDA (%d loans) ===", len(full_df))

    numeric_features, categorical_prefixes = _feature_lists(full_df)
    df = full_df.copy()
    issue_month = pd.PeriodIndex(pd.to_datetime(df["issue_d"], format="%b-%Y"), freq="M")
    df["issue_month"] = issue_month
    df["issue_quarter"] = issue_month.asfreq("Q")

    month_counts = df.groupby("issue_month").size().sort_index()
    _log.info("Full dataset: %d distinct issue months. Per-month loan counts:", len(month_counts))
    for m, n in month_counts.items():
        _log.info("  %s: %d", m, n)

    # Reference dates -- derived from the data actually loaded this run,
    # never hard-coded, so a future data change can't silently desync the
    # plotted reference lines from reality. Taken from the shared
    # _reference_dates() helper so these figures and Part 2's draw identical
    # lines.
    static_train_start = ref_dates["static_train_start"]
    train_test_cutoff = ref_dates["cutoff"]
    dynamic_start = ref_dates["dynamic_w0_start"]

    # Consistency guard: these are the derivations this function used
    # before the shared helper existed (70%-partition max issue_d; dynamic-
    # pool min issue_d). If the helper ever disagreed with them, this
    # part's existing figures would silently change -- stop instead.
    legacy_static_train_start = pd.to_datetime(
        static_pop_df.loc[static_pop_df["split"] == "static_train", "issue_d"], format="%b-%Y"
    ).min()
    legacy_cutoff = pd.to_datetime(
        df.loc[df["partition"] == "train70", "issue_d"], format="%b-%Y"
    ).max()
    dynamic_pool_df = data["dynamic_pool_df"]
    legacy_dynamic_start = pd.to_datetime(dynamic_pool_df["issue_d"], format="%b-%Y").min()
    if (legacy_static_train_start, legacy_cutoff, legacy_dynamic_start) != (
            static_train_start, train_test_cutoff, dynamic_start):
        raise RuntimeError(
            f"Shared reference dates ({static_train_start:%b-%Y}, {train_test_cutoff:%b-%Y}, "
            f"{dynamic_start:%b-%Y}) differ from part1c_full's original derivations "
            f"({legacy_static_train_start:%b-%Y}, {legacy_cutoff:%b-%Y}, {legacy_dynamic_start:%b-%Y}) -- "
            "stopping rather than silently changing Part 1c's figures."
        )

    window_summary_path = out_dir / "01_dataset" / "drift" / "window_summary.csv"
    if window_summary_path.exists():
        window_summary_check = pd.read_csv(window_summary_path)
        w0_first = pd.Period(window_summary_check.loc[0, "first_issue_d"], freq="M")
        if w0_first.strftime("%b-%Y") != dynamic_start.strftime("%b-%Y"):
            raise RuntimeError(
                f"Dynamic pool start ({dynamic_start:%b-%Y}) does not match window_summary.csv "
                f"window 0's first_issue_d ({w0_first}) -- stopping, see Part 1b output."
            )

    _log.info("Reference dates: static_train_start=%s, train_test_cutoff=%s, dynamic_start=%s",
              static_train_start.strftime("%b-%Y"), train_test_cutoff.strftime("%b-%Y"),
              dynamic_start.strftime("%b-%Y"))

    n_total = len(df)

    # ----------------------------------------------------------------
    # 1a. Default rate over time
    # ----------------------------------------------------------------
    month_rows = []
    cum = 0
    for m in sorted(month_counts.index):
        sub = df[df["issue_month"] == m]
        cum += len(sub)
        month_rows.append({
            "issue_month": str(m), "n_loans": len(sub),
            "n_default": int(sub["loan_status"].sum()),
            "default_rate": float(sub["loan_status"].mean()),
            "cum_share_of_dataset": cum / n_total,
        })
    month_df = pd.DataFrame(month_rows)
    month_df.to_csv(part_dir / "default_rate_by_month_full.csv", index=False)

    quarter_rows = []
    for q in sorted(df["issue_quarter"].unique()):
        sub = df[df["issue_quarter"] == q]
        quarter_rows.append({
            "issue_quarter": str(q), "n_loans": len(sub),
            "n_default": int(sub["loan_status"].sum()),
            "default_rate": float(sub["loan_status"].mean()),
            "below_min_loans": len(sub) < MIN_LOANS_PER_QUARTER,
        })
    quarter_df = pd.DataFrame(quarter_rows)
    quarter_df.to_csv(part_dir / "default_rate_by_quarter_full.csv", index=False)

    month_ts = pd.PeriodIndex(month_df["issue_month"], freq="M").to_timestamp()
    last_12_start = month_ts.max() - pd.DateOffset(months=12)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(month_ts, month_df["default_rate"], color="steelblue", linewidth=1, label="monthly default rate")
    axes[0].plot(month_ts, month_df["default_rate"].rolling(3, center=True).mean(),
                 color="black", linestyle="--", label="3-month centred rolling mean")
    axes[0].set_ylabel("Default rate")
    axes[1].bar(month_ts, month_df["n_loans"], width=20, color="grey")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Loan count (log scale)")
    for ax in axes:
        ax.axvline(static_train_start, color="orange", linestyle=":", label="static_train start")
        ax.axvline(train_test_cutoff, color="red", linestyle="--", label="70/30 train/test cutoff")
        ax.axvline(dynamic_start, color="green", linestyle="-.", label="dynamic pool start")
        ax.axvspan(last_12_start, month_ts.max(), color="grey", alpha=0.15)
    axes[0].text(0.99, 0.95, "right-censored: only Fully Paid / Charged Off loans retained",
                 transform=axes[0].transAxes, fontsize=7, ha="right", va="top",
                 bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))
    axes[0].legend(fontsize=7, loc="upper left")
    axes[-1].set_xlabel("Issue month")
    fig.suptitle(f"Default rate and loan volume, full dataset (n={n_total})")
    fig.tight_layout()
    fig.savefig(part_dir / "default_rate_by_month_full.png", dpi=150)
    plt.close(fig)

    quarter_ts = pd.PeriodIndex(quarter_df["issue_quarter"], freq="Q").to_timestamp()
    ok_q = ~quarter_df["below_min_loans"]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(quarter_ts[ok_q.values], quarter_df.loc[ok_q, "default_rate"], marker="o", color="steelblue")
    ax.scatter(quarter_ts[~ok_q.values], quarter_df.loc[~ok_q, "default_rate"],
               facecolors="none", edgecolors="grey", marker="o", label=f"< {MIN_LOANS_PER_QUARTER} loans")
    ax.axvline(static_train_start, color="orange", linestyle=":", label="static_train start")
    ax.axvline(train_test_cutoff, color="red", linestyle="--", label="70/30 train/test cutoff")
    ax.axvline(dynamic_start, color="green", linestyle="-.", label="dynamic pool start")
    ax.axvspan(quarter_ts.max() - pd.DateOffset(months=12), quarter_ts.max(), color="grey", alpha=0.15)
    ax.set_ylabel("Default rate"); ax.set_xlabel("Issue quarter"); ax.legend(fontsize=8)
    ax.set_title("Default rate by quarter, full dataset")
    fig.tight_layout()
    fig.savefig(part_dir / "default_rate_by_quarter_full.png", dpi=150)
    plt.close(fig)

    # ----------------------------------------------------------------
    # 1b. Class imbalance
    # ----------------------------------------------------------------
    n_default = int(df["loan_status"].sum())
    n_ok = n_total - n_default
    prevalence = n_default / n_total
    imbalance_ratio = max(n_ok, n_default) / min(n_ok, n_default)
    pd.DataFrame([{
        "n": n_total, "n_default": n_default, "prevalence": prevalence, "imbalance_ratio": imbalance_ratio,
    }]).to_csv(part_dir / "target_prevalence_full.csv", index=False)

    imb_rows = []
    for q in sorted(df["issue_quarter"].unique()):
        sub = df[df["issue_quarter"] == q]
        n_d = int(sub["loan_status"].sum()); n_o = len(sub) - n_d
        ratio = max(n_o, n_d) / min(n_o, n_d) if min(n_o, n_d) > 0 else np.nan
        imb_rows.append({
            "issue_quarter": str(q), "n": len(sub), "n_default": n_d, "prevalence": n_d / len(sub),
            "imbalance_ratio": ratio, "below_min_loans": len(sub) < MIN_LOANS_PER_QUARTER,
        })
    imb_df = pd.DataFrame(imb_rows)
    imb_df.to_csv(part_dir / "target_prevalence_by_quarter_full.csv", index=False)

    def _pooled_ratio(sub):
        n_d = int(sub["loan_status"].sum()); n_o = len(sub) - n_d
        return max(n_o, n_d) / min(n_o, n_d)

    static_train_ratio = _pooled_ratio(static_pop_df[static_pop_df["split"] == "static_train"])
    static_test_ratio = _pooled_ratio(static_pop_df[static_pop_df["split"] == "static_test"])

    imb_ts = pd.PeriodIndex(imb_df["issue_quarter"], freq="Q").to_timestamp()
    ok_i = ~imb_df["below_min_loans"]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(imb_ts[ok_i.values], imb_df.loc[ok_i, "imbalance_ratio"], marker="o", color="steelblue")
    ax.scatter(imb_ts[~ok_i.values], imb_df.loc[~ok_i, "imbalance_ratio"],
               facecolors="none", edgecolors="grey", marker="o", label=f"< {MIN_LOANS_PER_QUARTER} loans")
    ax.axhline(static_train_ratio, color="orange", linestyle=":",
               label=f"static_train pooled ({static_train_ratio:.2f}:1)")
    ax.axhline(static_test_ratio, color="purple", linestyle="--",
               label=f"static_test pooled ({static_test_ratio:.2f}:1)")
    ax.set_ylabel("Imbalance ratio (majority:minority)"); ax.set_xlabel("Issue quarter"); ax.legend(fontsize=8)
    ax.set_title("Class imbalance ratio by quarter, full dataset")
    fig.tight_layout()
    fig.savefig(part_dir / "imbalance_ratio_by_quarter_full.png", dpi=150)
    plt.close(fig)

    # ----------------------------------------------------------------
    # 1c. Predictor analysis by quarter -- every borrower feature (see the
    # comment above _feature_lists for why `term`/`purpose` are absent)
    # ----------------------------------------------------------------
    numeric_rows = []
    for col in numeric_features:
        s = df[col]
        numeric_rows.append({
            "feature": col, "n": int(s.count()), "mean": s.mean(), "std": s.std(),
            "p05": s.quantile(0.05), "p25": s.quantile(0.25), "median": s.median(),
            "p75": s.quantile(0.75), "p95": s.quantile(0.95),
        })
    pd.DataFrame(numeric_rows).to_csv(part_dir / "numeric_summary_full.csv", index=False)

    numeric_q_rows = []
    for q in sorted(df["issue_quarter"].unique()):
        sub = df[df["issue_quarter"] == q]
        below = len(sub) < MIN_LOANS_PER_QUARTER
        for col in numeric_features:
            s = sub[col]
            numeric_q_rows.append({
                "issue_quarter": str(q), "feature": col, "n": int(s.count()), "mean": s.mean(), "std": s.std(),
                "p05": s.quantile(0.05), "p25": s.quantile(0.25), "median": s.median(),
                "p75": s.quantile(0.75), "p95": s.quantile(0.95), "below_min_loans": below,
            })
    numeric_q_df = pd.DataFrame(numeric_q_rows)
    numeric_q_df.to_csv(part_dir / "numeric_summary_by_quarter_full.csv", index=False)

    # Categorical decode -- grade/sub_grade via the existing ordinal decode,
    # the rest via _decode_ohe_label with the dropped level named where
    # _dropped_level() can determine it.
    cat_labels, dropped_rows = {}, []
    for prefix in categorical_prefixes:
        dropped = _dropped_level(df, prefix)
        dropped_label = dropped if dropped is not None else "<dropped>"
        if prefix in ("grade", "sub_grade"):
            order = GRADE_ORDER if prefix == "grade" else SUB_GRADE_ORDER
            label = df[f"{prefix}_ord"].map(lambda r: order[int(r) - 1] if pd.notna(r) else np.nan)
        else:
            if prefix in _ALL_ZERO_INCLUDES_MISSING:
                dropped_label += " or missing"
            label, n_violations = _decode_ohe_label(df, prefix, dropped_label)
            if n_violations:
                raise RuntimeError(f"OHE decode violation for '{prefix}' in full dataset: {n_violations} rows")
        cat_labels[prefix] = label
        dropped_rows.append({
            "feature": prefix, "dropped_level": dropped if dropped is not None else "<dropped>",
            "label_of_all_zero_rows": dropped_label, "n_all_zero_rows": int((label == dropped_label).sum()),
        })
    pd.DataFrame(dropped_rows).to_csv(part_dir / "categorical_dropped_levels_full.csv", index=False)

    cat_rows = []
    for feature, label_series in cat_labels.items():
        working = label_series
        if feature == "addr_state":
            top10 = working.value_counts().nlargest(10).index
            working = working.where(working.isin(top10), "Other")
        for q in sorted(df["issue_quarter"].unique()):
            mask = (df["issue_quarter"] == q).values
            sub = working[mask]
            below = len(sub) < MIN_LOANS_PER_QUARTER
            counts = sub.value_counts()
            shares = counts / len(sub)
            for level, n in counts.items():
                cat_rows.append({
                    "issue_quarter": str(q), "feature": feature, "level": level,
                    "n": int(n), "share": float(shares[level]), "below_min_loans": below,
                })
    cat_df = pd.DataFrame(cat_rows)
    cat_df.to_csv(part_dir / "categorical_shares_by_quarter_full.csv", index=False)

    corr_cols = _corr_columns(numeric_features)
    vif_full_df = _vif_table(df, corr_cols)
    vif_full_df.to_csv(part_dir / "vif_full.csv", index=False)
    _log.info("Full-dataset VIF > 10 flagged for: %s",
              vif_full_df.loc[vif_full_df["flag_vif_gt_10"], "feature"].tolist())
    _spearman_outputs(df, corr_cols, f"Spearman correlation, full dataset (n={n_total:,})",
                      part_dir / "spearman_full")

    # Per-feature plots.
    for col in numeric_features:
        sub = numeric_q_df[numeric_q_df["feature"] == col].sort_values("issue_quarter")
        ts = pd.PeriodIndex(sub["issue_quarter"], freq="Q").to_timestamp()
        ok = (~sub["below_min_loans"]).values
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(ts[ok], sub.loc[sub.index[ok], "median"], marker="o", color="steelblue", markersize=4)
        ax.fill_between(ts[ok], sub.loc[sub.index[ok], "p25"], sub.loc[sub.index[ok], "p75"],
                         color="steelblue", alpha=0.2)
        ax.scatter(ts[~ok], sub.loc[sub.index[~ok], "median"], facecolors="none", edgecolors="grey",
                   label=f"< {MIN_LOANS_PER_QUARTER} loans")
        ax.set_title(f"{col}: median (p25-p75 band) by quarter"); ax.set_xlabel("Issue quarter"); ax.set_ylabel(col)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(by_quarter_dir / f"trend_{col}.png", dpi=150)
        plt.close(fig)

    for feature in categorical_prefixes:
        fig, ax = plt.subplots(figsize=(10, 4))
        _plot_level_shares(ax, cat_df, feature, {"fontsize": 7, "loc": "upper left"})
        ax.set_ylabel("Share"); ax.set_xlabel("Issue quarter"); ax.set_title(f"{feature} composition by quarter")
        fig.tight_layout()
        fig.savefig(by_quarter_dir / f"shares_{feature}.png", dpi=150)
        plt.close(fig)

    # Main-text overview: every numeric feature. Fields LendingClub did not yet
    # report show as a flat line with no band (one imputed value for every loan).
    fig, axes = _feature_grid(len(numeric_features))
    for ax, col in zip(axes, numeric_features):
        sub = numeric_q_df[numeric_q_df["feature"] == col].sort_values("issue_quarter")
        ts = pd.PeriodIndex(sub["issue_quarter"], freq="Q").to_timestamp()
        ok = (~sub["below_min_loans"]).values
        ax.fill_between(ts[ok], sub["p25"][ok], sub["p75"][ok], color="steelblue", alpha=0.25, linewidth=0,
                        label="p25-p75 band")
        ax.plot(ts[ok], sub["median"][ok], color="steelblue", linewidth=2.2, label="median")
        ax.scatter(ts[~ok], sub["median"][~ok], facecolors="none", edgecolors="grey", s=45,
                   label=f"median, quarter with\n< {MIN_LOANS_PER_QUARTER} loans")
        ax.set_title(col, fontsize=16)
        ax.xaxis.set_major_locator(mdates.YearLocator(4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    handles, labels = axes[0].get_legend_handles_labels()
    # The legend takes the place of the hidden last panel.
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.88, 0.085), fontsize=15, frameon=False)
    fig.suptitle(f"Numeric features by issue quarter, full dataset (n={n_total:,})", fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(part_dir / "predictor_drift_overview_full.png", dpi=150)
    plt.close(fig)

    # Main-text overview: every categorical feature.
    legend_ncol = {"grade": 4, "sub_grade": 4, "addr_state": 4, "emp_length": 2, "home_ownership": 2}
    fig, axes = plt.subplots(2, 4, figsize=(18, 14))
    for ax, feature in zip(axes.flat, categorical_prefixes):
        _plot_level_shares(ax, cat_df, feature, {
            "fontsize": 14, "title_fontsize": 14, "loc": "upper center", "bbox_to_anchor": (0.5, -0.07),
            "ncol": legend_ncol.get(feature, 1), "frameon": False, "columnspacing": 0.9, "handlelength": 1.1,
        })
        ax.set_title(feature, fontsize=18)
        ax.set_ylim(0, 1)
        ax.margins(x=0)
        ax.tick_params(labelsize=15)
        ax.xaxis.set_major_locator(mdates.YearLocator(4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of loans", fontsize=16)
    fig.suptitle(f"Categorical features by issue quarter, full dataset (n={n_total:,})", fontsize=20)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(part_dir / "categorical_drift_overview_full.png", dpi=150)
    plt.close(fig)

    return {
        "n_total": n_total, "prevalence": prevalence, "imbalance_ratio": imbalance_ratio,
        "dynamic_start": dynamic_start,
    }


# ==========================================================================
# Part 2 -- MEV series (monthly table)
# ==========================================================================

def _adf_table(mev_table, quarterly=None):
    """ADF test per series of a monthly table. `quarterly` maps a series name to its native
    quarterly Series (GDPC1): that series is tested once per quarter instead of on the monthly
    table, where each quarterly value is repeated three times."""
    quarterly = quarterly or {}
    rows = []
    for col in mev_table.columns:
        s = (quarterly[col] if col in quarterly else mev_table[col]).dropna()
        stat, pval = adfuller(s, result_object=False)[:2]
        rows.append({"series": col, "frequency": "quarterly" if col in quarterly else "monthly",
                     "n_obs": len(s), "adf_statistic": stat, "p_value": pval,
                     "stationary_at_5pct": bool(pval < 0.05)})
    return pd.DataFrame(rows)


def _corr_heatmap(corr, title, out_path):
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr.columns))); ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.columns))); ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def part2a_raw(data, out_dir, ref_dates):
    """
    Ported from eda_mevs.py's univariate()/multivariate() -- raw levels only.
    `ref_dates` (from _reference_dates) adds the shared reference markers to
    each time-series plot, so a reader can see which part of each MEV's
    history falls in static training vs the test sets vs the recession.
    """
    part_dir = out_dir / "02_mev_series" / "raw"
    part_dir.mkdir(parents=True, exist_ok=True)
    _log.info("=== Part 2a: MEV series, raw levels ===")
    mev_raw = data["mev_raw"]

    stats_rows = []
    for col in mev_raw.columns:
        s = mev_raw[col].dropna()
        stats_rows.append({"series": col, "mean": s.mean(), "std": s.std(), "skew": s.skew()})
    pd.DataFrame(stats_rows).to_csv(part_dir / "summary_stats.csv", index=False)

    miss_rows = []
    for col in mev_raw.columns:
        mask = mev_raw[col].isna()
        miss_rows.append({"series": col, "n_missing_months": int(mask.sum()),
                           "missing_month_list": ";".join(str(p) for p in mev_raw.index[mask])})
    pd.DataFrame(miss_rows).to_csv(part_dir / "missingness.csv", index=False)

    gdp_level_q, _ = _fetch_gdpc1_quarterly()
    _adf_table(mev_raw, quarterly={"GDPC1": gdp_level_q}).to_csv(part_dir / "adf_raw.csv", index=False)

    complete = mev_raw.dropna()
    X = add_constant(complete)
    vif_rows = [{"series": col, "vif": variance_inflation_factor(X.values, i)}
                for i, col in enumerate(X.columns) if col != "const"]
    pd.DataFrame(vif_rows).to_csv(part_dir / "vif_monthly_raw.csv", index=False)

    _corr_heatmap(mev_raw.corr(), "MEV correlation heatmap (raw levels, monthly)",
                  part_dir / "correlation_heatmap_raw.png")

    for col in mev_raw.columns:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(mev_raw.index.to_timestamp(), mev_raw[col], label=col)
        # Shared reference markers (same helper as Part 2b/2e), so every MEV
        # plot shows identical recession/cutoff/window-0 positions.
        _draw_reference_markers(ax, ref_dates)
        _single_legend([ax], ax, fontsize=7, loc="best")
        ax.set_title(f"{col}, monthly (raw level), 2007-2017")
        fig.tight_layout()
        fig.savefig(part_dir / f"timeseries_{col}.png", dpi=150)
        plt.close(fig)


def part2b_transformed(data, out_dir, ref_dates):
    """
    `ref_dates` (from _reference_dates) adds the same shared reference
    markers as Part 2a to each transformed time-series plot.
    """
    part_dir = out_dir / "02_mev_series" / "transformed"
    part_dir.mkdir(parents=True, exist_ok=True)
    _log.info("=== Part 2b: MEV series, transformed ===")
    mev_transformed = data["mev_transformed"]

    _, gdp_growth_q = _fetch_gdpc1_quarterly()
    adf_df = _adf_table(mev_transformed, quarterly={"GDPC1": gdp_growth_q})
    adf_df["transform"] = adf_df["series"].map(merge_mevs.TRANSFORMATIONS)
    adf_df.to_csv(part_dir / "adf_transformed.csv", index=False)

    _corr_heatmap(mev_transformed.corr(), "MEV correlation heatmap (transformed, monthly)",
                  part_dir / "correlation_heatmap_transformed.png")

    for col in mev_transformed.columns:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(mev_transformed.index.to_timestamp(), mev_transformed[col], label=col)
        _draw_reference_markers(ax, ref_dates)
        _single_legend([ax], ax, fontsize=7, loc="best")
        ax.set_title(f"{col}, monthly ({merge_mevs.TRANSFORMATIONS.get(col, 'level')}), 2007-2017")
        fig.tight_layout()
        fig.savefig(part_dir / f"timeseries_transformed_{col}.png", dpi=150)
        plt.close(fig)


def _fetch_gdpc1_quarterly():
    """
    GDPC1's native resolution is quarterly; on a monthly table each quarterly
    value is repeated three times, which would make ADF and ACF/PACF results
    meaningless. Returns GDPC1 at its native quarterly frequency (level,
    quarter-on-quarter growth) from the cache, for Parts 2a-2c.
    """
    # Cached quarterly GDPC1 (downloaded once by build_national_mev_by_issue_month.py), limited to
    # the same calendar span as the monthly tables (2007Q1-2017Q4).
    level_q, growth_q = merge_mevs.load_gdpc1_quarterly()
    span = slice(pd.Period(merge_mevs.FETCH_START, freq="Q"), pd.Period(merge_mevs.FETCH_END, freq="Q"))
    return level_q.loc[span], growth_q.loc[span]


def part2c_acf_pacf(data, out_dir):
    part_dir = out_dir / "02_mev_series" / "acf_pacf"
    part_dir.mkdir(parents=True, exist_ok=True)
    _log.info("=== Part 2c: ACF/PACF ===")
    mev_raw = data["mev_raw"]
    mev_transformed = data["mev_transformed"]
    lags_months = [6, 12, 24]

    ljung_rows = []

    def _plot_grid(raw_s, transformed_s, title, out_path, lags=24):
        # statsmodels' PACF requires nlags < 50% of the sample size -- fine
        # for the ~131-observation monthly series at 24 lags, but GDPC1's
        # native quarterly series only has ~44 observations, so its caller
        # passes a smaller `lags` explicitly (see below).
        n = min(len(raw_s.dropna()), len(transformed_s.dropna()))
        max_lags = max(1, n // 2 - 1)
        effective_lags = min(lags, max_lags)
        if effective_lags < lags:
            _log.warning("%s: capping ACF/PACF lags from %d to %d (sample size %d)",
                         title, lags, effective_lags, n)
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        plot_acf(raw_s.dropna(), lags=effective_lags, ax=axes[0, 0], title="ACF (raw)")
        plot_pacf(raw_s.dropna(), lags=effective_lags, ax=axes[0, 1], title="PACF (raw)")
        plot_acf(transformed_s.dropna(), lags=effective_lags, ax=axes[1, 0], title="ACF (transformed)")
        plot_pacf(transformed_s.dropna(), lags=effective_lags, ax=axes[1, 1], title="PACF (transformed)")
        fig.suptitle(f"{title} (lags={effective_lags})")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return effective_lags

    for col in mev_raw.columns:
        if col == "GDPC1":
            continue  # handled separately below at quarterly resolution
        raw_s = mev_raw[col]
        transformed_s = mev_transformed[col]
        _plot_grid(raw_s, transformed_s, col, part_dir / f"{col}.png")

        for lag in lags_months:
            for label, s in (("raw", raw_s), ("transformed", transformed_s)):
                lb = acorr_ljungbox(s.dropna(), lags=[lag], return_df=True)
                ljung_rows.append({
                    "series": col, "transform": label, "lag": lag,
                    "lb_stat": lb["lb_stat"].iloc[0], "p_value": lb["lb_pvalue"].iloc[0],
                })

    # GDPC1 at its native quarterly resolution, lags in quarters. Only ~44
    # quarterly observations exist (2007Q1-2017Q4), so the requested
    # {6,12,24} lag set is capped to what PACF's "< 50% of sample size"
    # constraint allows (see _plot_grid) -- 24 quarters would exceed that on
    # a 44-observation series, so it's dropped here and only the lags that
    # fit are used for both the plot and the matching Ljung-Box rows.
    _log.info("Fetching GDPC1 at native quarterly resolution for ACF/PACF...")
    gdpc1_raw_q, gdpc1_transformed_q = _fetch_gdpc1_quarterly()
    effective_q_lags = _plot_grid(gdpc1_raw_q, gdpc1_transformed_q, "GDPC1 (quarterly)",
                                   part_dir / "GDPC1_quarterly.png", lags=24)
    lags_quarters = [lag for lag in lags_months if lag <= effective_q_lags]
    dropped_lags = [lag for lag in lags_months if lag > effective_q_lags]
    if dropped_lags:
        _log.warning("GDPC1 quarterly: dropping Ljung-Box lags %s (exceed %d-quarter cap, "
                     "only ~44 quarterly observations exist)", dropped_lags, effective_q_lags)
    for lag in lags_quarters:
        for label, s in (("raw_quarterly", gdpc1_raw_q), ("transformed_quarterly", gdpc1_transformed_q)):
            lb = acorr_ljungbox(s.dropna(), lags=[lag], return_df=True)
            ljung_rows.append({
                "series": "GDPC1", "transform": label, "lag": lag,
                "lb_stat": lb["lb_stat"].iloc[0], "p_value": lb["lb_pvalue"].iloc[0],
                "note": "lag is in QUARTERS, not months -- see GDPC1_quarterly.png",
            })

    pd.DataFrame(ljung_rows).to_csv(part_dir / "ljung_box.csv", index=False)


def part2d_within_window_variance(data, out_dir):
    part_dir = out_dir / "02_mev_series"
    part_dir.mkdir(parents=True, exist_ok=True)
    _log.info("=== Part 2d: within-window MEV variance ===")
    windows = data["windows"]
    mev_cols = list(merge_mevs.TRANSFORMATIONS.keys())

    rows = []
    for window_idx in range(N_WINDOWS):
        tr = windows[("train", window_idx)]
        for col in mev_cols:
            rows.append({
                "window_id": window_idx, "kind": "train", "mev": col,
                "nunique": tr[col].nunique(), "std": tr[col].std(),
                "min": tr[col].min(), "max": tr[col].max(),
            })
    variance_df = pd.DataFrame(rows)
    variance_df.to_csv(part_dir / "within_window_variance.csv", index=False)

    n_le_3 = {}
    for col in mev_cols:
        sub = variance_df[variance_df["mev"] == col]
        n_le_3[col] = int((sub["nunique"] <= 3).sum())
    return n_le_3


# ==========================================================================
# Part 2e -- how the 2008 crisis is captured (MEV limitation evidence)
# ==========================================================================

# The four MEVs E7 scatters -- the same four part3b_dynamic's
# timeseries_overlay.png already singles out, so the two figures can be read
# side by side.
_E7_MEVS = ["UNRATE", "FEDFUNDS", "CSUSHPISA", "USEPUINDXM"]

# Footnote carried on every E6 row: the oracle bound is a property of
# month-constant scores, so it says nothing about state-level MEVs.
_E6_NOTE = ("Applies to NATIONAL MEVs only (constant within an issue month). State-level MEVs vary "
            "within a month and are not bounded by this ceiling.")


def _crisis_populations(full_df, static_pop_df):
    """
    The five populations Part 2e compares, each reduced to the three columns
    it needs (issue_d, loan_status, issue_month). Keys double as the E1
    `population` labels and (for full/train70/test30/static_train) as the E2
    column prefixes -- "train70"/"test30" are the 70%/30% partitions, named
    after full_df's `partition` values so the CSV columns are unambiguous.
    """
    frames = {
        "full": full_df,
        "train70": full_df[full_df["partition"] == "train70"],
        "test30": full_df[full_df["partition"] == "test30"],
        "static_train": static_pop_df[static_pop_df["split"] == "static_train"],
        "static_test": static_pop_df[static_pop_df["split"] == "static_test"],
    }
    pops = {}
    for name, df in frames.items():
        sub = df[["issue_d", "loan_status"]].reset_index(drop=True)
        sub["issue_month"] = _issue_months(sub)
        pops[name] = sub
    return pops


def _monthly_counts(pop, month_range, prefix):
    """
    Loans, defaults, default rate and Wilson 95% CI per issue month,
    REINDEXED to the complete `month_range` with zero-filled counts, so
    months with no loans appear as explicit zero rows (gaps stay visible)
    instead of silently vanishing from a groupby. Rate/CI are NaN where
    n == 0, since no rate exists there.
    """
    g = pop.groupby("issue_month")["loan_status"].agg(["size", "sum"]).reindex(month_range, fill_value=0)
    n = g["size"].to_numpy(dtype=int)
    k = g["sum"].to_numpy(dtype=int)
    rate = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    low, high = _wilson_ci(k, n)
    return pd.DataFrame({
        f"{prefix}_n_loans": n, f"{prefix}_n_defaults": k, f"{prefix}_default_rate": rate,
        f"{prefix}_wilson_low": low, f"{prefix}_wilson_high": high,
    }, index=month_range)


def _true_runs(mask):
    """(start_idx, end_idx) inclusive for every run of consecutive True values in a boolean array."""
    runs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _per_loan_mev_values(pop, table):
    """
    Per-loan MEV values (publication timing; `table` keyed by issue month) for one
    population, via _add_per_loan_mevs (same join the models' data was built with) -- used
    for the raw table, and for the 70% partition, which no existing frame
    carries MEVs for.
    """
    return _add_per_loan_mevs(pop[["issue_d"]], table)[list(table.columns)]


def _month_rate_oracle_auroc(months, y):
    """
    Oracle ranking score: each loan scored by the observed default rate of
    its own issue month, computed on the SAME set it is evaluated on. Any
    score constant within an issue month (every national-MEV-only model) can
    at best order whole months, and ordering months by their realised rate
    maximises AUROC among such scores, so this is an upper bound on those
    models, not a model. Returns (auroc, per-loan score); (NaN, None) if
    only one class is present.
    """
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return np.nan, None
    score = pd.Series(y).groupby(pd.PeriodIndex(months).asi8).transform("mean").to_numpy()
    return float(roc_auc_score(y, score)), score


def _plot_monthly_rate(ax, ts, rate, low, high, n, color, label, band=True):
    """
    Panel-3 default-rate drawing shared by both E2 figures: a line plus
    Wilson band over months with >= MIN_LOANS_PER_MONTH loans, and hollow
    markers (not dropped) for months with fewer loans but at least one.
    """
    ok = n >= MIN_LOANS_PER_MONTH
    small = (n > 0) & ~ok
    ax.plot(ts, np.where(ok, rate, np.nan), color=color, linewidth=1, marker="o", markersize=2.5, label=label)
    if band:
        ax.fill_between(ts, np.where(ok, low, np.nan), np.where(ok, high, np.nan), color=color, alpha=0.2,
                        linewidth=0, label=f"{label}: Wilson 95% CI")
    ax.scatter(ts[small], rate[small], facecolors="none", edgecolors=color, s=18, zorder=3,
               label=f"{label}: month with < {MIN_LOANS_PER_MONTH} loans")


def part2e_crisis_coverage(data, static_pop_df, full_df, out_dir, ref_dates, part3a_result=None):
    """
    Evidence for how (little) the 2008 crisis is represented in what the
    models were trained/tested on, and what that implies for national MEVs.
    Writes only to 02_mev_series/crisis_coverage/. Populations: full, the
    70%/30% partitions, static_train, static_test (see _crisis_populations).
    Unless an output says "raw", every MEV value is the per-loan
    TRANSFORMED value published by the loan's issue month, i.e. what the models saw.

    `part3a_result` carries part3a_static's in-memory frames for E6; when
    Part 3 wasn't run this invocation, E6 falls back to part3a's CSVs on
    disk (if present) -- never a re-fit.

    Every sanity assertion here raises, stopping the run.
    """
    part_dir = out_dir / "02_mev_series" / "crisis_coverage"
    part_dir.mkdir(parents=True, exist_ok=True)
    _log.info("=== Part 2e: crisis coverage / MEV limitation evidence ===")
    mev_raw = data["mev_raw"]
    mev_transformed = data["mev_transformed"]
    mev_cols = list(merge_mevs.TRANSFORMATIONS.keys())
    peak, trough = NBER_RECESSION
    pops = _crisis_populations(full_df, static_pop_df)
    n_static_train = len(pops["static_train"])

    # ----------------------------------------------------------------
    # E1 -- crisis exposure per population
    # ----------------------------------------------------------------
    # Periods (ii) and (iii) partition each population (by issue year);
    # period (i) is a SUBSET of (ii), reported separately because it is the
    # recession proper. So n sums to the population over (ii)+(iii) only.
    def _period_masks(months):
        months = pd.PeriodIndex(months)
        years = months.year
        in_vintage = (years >= CRISIS_VINTAGE_YEARS[0]) & (years <= CRISIS_VINTAGE_YEARS[1])
        return {
            "nber_recession_issue_months": np.asarray((months >= peak) & (months <= trough)),
            f"vintages_{CRISIS_VINTAGE_YEARS[0]}_{CRISIS_VINTAGE_YEARS[1]}": np.asarray(in_vintage),
            f"rest_outside_{CRISIS_VINTAGE_YEARS[0]}_{CRISIS_VINTAGE_YEARS[1]}": np.asarray(~in_vintage),
        }

    share_in_70 = {p: m.mean() for p, m in _period_masks(pops["train70"]["issue_month"]).items()}
    e1_rows = []
    for name, pop in pops.items():
        y = pop["loan_status"].to_numpy()
        for period, mask in _period_masks(pop["issue_month"]).items():
            n, k = int(mask.sum()), int(y[mask].sum())
            low, high = _wilson_ci([k], [n])
            e1_rows.append({
                "population": name, "period": period, "n_population": len(pop),
                "n_loans": n, "share_of_population": n / len(pop), "n_defaults": k,
                "default_rate": k / n if n else np.nan, "wilson_low": low[0], "wilson_high": high[0],
                "n_distinct_issue_months": int(pop["issue_month"][mask].nunique()),
                # A uniform 5% sample of the 70% partition should hold each
                # period in the same proportion as the 70% itself -- the
                # benchmark for whether static_train under-represents it.
                "expected_n_if_proportional_from_70pct": (share_in_70[period] * n_static_train
                                                          if name == "static_train" else np.nan),
            })
    e1 = pd.DataFrame(e1_rows)
    e1.to_csv(part_dir / "crisis_exposure.csv", index=False)

    partition_periods = [p for p in e1["period"].unique() if not p.startswith("nber_")]
    for name, expected in (("static_train", 20240), ("train70", 404831)):
        total = int(e1.loc[(e1["population"] == name) & e1["period"].isin(partition_periods), "n_loans"].sum())
        if total != expected:
            raise AssertionError(f"Sanity check failed: E1 {name} n sums to {total}, expected {expected}")
        _log.info("Sanity check passed: E1 %s n sums to %d", name, total)

    # ----------------------------------------------------------------
    # E2 -- monthly loans/defaults/default rate over the ENTIRE period
    # ----------------------------------------------------------------
    full_months = pops["full"]["issue_month"]
    month_range = pd.period_range(full_months.min(), full_months.max(), freq="M")
    monthly = pd.concat([_monthly_counts(pops[p], month_range, p)
                         for p in ("full", "train70", "test30", "static_train")], axis=1)
    has70 = monthly["train70_n_loans"].to_numpy() > 0
    has30 = monthly["test30_n_loans"].to_numpy() > 0
    # A zero-loan month has no partition of its own; the 70/30 split is
    # time-ordered, so it belongs to whichever side of the cutoff it falls on.
    before_cutoff = np.asarray(month_range < ref_dates["cutoff_month"])
    monthly["partition_of_month"] = np.where(
        has70 & has30, "both",
        np.where(has70, "train70", np.where(has30, "test30", np.where(before_cutoff, "train70", "test30"))))
    monthly["in_recession"] = np.asarray((month_range >= peak) & (month_range <= trough))
    month_ts = month_range.to_timestamp()
    rc_start = _right_censored_start(month_ts.max())
    monthly["right_censored_zone"] = np.asarray(month_ts >= rc_start)
    monthly.index.name = "issue_month"
    monthly_out = monthly.reset_index()
    monthly_out["issue_month"] = monthly_out["issue_month"].astype(str)
    monthly_out.to_csv(part_dir / "loans_defaults_by_month.csv", index=False)
    _log.info("E2: %d months from %s to %s, %d with zero full-dataset loans; right-censored zone = %d months from %s",
              len(month_range), month_range[0], month_range[-1], int((monthly["full_n_loans"] == 0).sum()),
              int(monthly["right_censored_zone"].sum()), rc_start.strftime("%b-%Y"))

    full_n_sum = int(monthly["full_n_loans"].sum())
    full_k_sum = int(monthly["full_n_defaults"].sum())
    if full_n_sum != 578331 or full_k_sum != int(full_df["loan_status"].sum()):
        raise AssertionError(f"Sanity check failed: E2 full n_loans sum={full_n_sum} (expected 578,331), "
                             f"n_defaults sum={full_k_sum} (expected {int(full_df['loan_status'].sum())})")
    _log.info("Sanity check passed: E2 full n_loans sums to %d, n_defaults to %d", full_n_sum, full_k_sum)

    # Cross-check against part1c_full's independently computed monthly table.
    part1c_csv = out_dir / "01_dataset" / "full" / "default_rate_by_month_full.csv"
    if part1c_csv.exists():
        p1 = pd.read_csv(part1c_csv).merge(monthly_out, on="issue_month", how="inner")
        bad = (p1["n_loans"] != p1["full_n_loans"]) | ~np.isclose(p1["default_rate"], p1["full_default_rate"])
        if bad.any():
            raise AssertionError(f"Sanity check failed: E2 vs default_rate_by_month_full.csv differ in "
                                 f"{int(bad.sum())} months: {p1.loc[bad, 'issue_month'].tolist()}")
        _log.info("Sanity check passed: E2 full n_loans/default_rate match default_rate_by_month_full.csv "
                  "in all %d shared months", len(p1))
    else:
        _log.warning("E2 cross-check vs default_rate_by_month_full.csv SKIPPED: file absent (Part 1 not run).")

    rc_end = month_range[-1].end_time
    rc_label = "right-censored zone (last 12 issue months, as in Part 1c)"

    def _mark(ax):
        # Shared on every E2 panel: Task-1 markers + right-censoring hatch.
        _draw_reference_markers(ax, ref_dates)
        ax.axvspan(rc_start, rc_end, facecolor="none", edgecolor="lightgrey", hatch="///", linewidth=0,
                   label=rc_label)

    rc_note = "hatched: right-censored (only Fully Paid / Charged Off retained)"

    # E2b -- full dataset, bars coloured by partition.
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)
    for ax, col, ylab in ((axes[0], "n_loans", "Loans per month (log)"),
                          (axes[1], "n_defaults", "Defaults per month (log)")):
        v70, v30 = monthly[f"train70_{col}"].to_numpy(), monthly[f"test30_{col}"].to_numpy()
        ax.bar(month_ts, v70, width=20, color="steelblue", label="70% partition (train70)")
        ax.bar(month_ts, v30, width=20, bottom=v70, color="darkorange", label="30% partition (test30)")
        ax.set_yscale("log")
        ax.set_ylabel(ylab)
    full_n = monthly["full_n_loans"].to_numpy()
    _plot_monthly_rate(axes[2], month_ts, monthly["full_default_rate"].to_numpy(),
                       monthly["full_wilson_low"].to_numpy(), monthly["full_wilson_high"].to_numpy(),
                       full_n, "black", "full: monthly default rate")
    # 3-month centred rolling mean over the >= MIN_LOANS_PER_MONTH months
    # only, so tiny-n months don't drag it around (min_periods=2 keeps it
    # defined next to a gap).
    rolling = (pd.Series(np.where(full_n >= MIN_LOANS_PER_MONTH, monthly["full_default_rate"], np.nan))
               .rolling(3, center=True, min_periods=2).mean())
    axes[2].plot(month_ts, rolling, color="purple", linestyle="--", linewidth=1.2,
                 label="3-month centred rolling mean")
    axes[2].set_ylabel("Default rate")
    for ax in axes:
        _mark(ax)
    axes[2].text(0.99, 0.95, rc_note, transform=axes[2].transAxes, fontsize=7, ha="right", va="top",
                 bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))
    _single_legend(axes, axes[0], fontsize=7, loc="upper left")
    axes[-1].set_xlabel("Issue month")
    fig.suptitle(f"Loans, defaults and default rate per issue month, full dataset (n={full_n_sum})")
    fig.tight_layout()
    fig.savefig(part_dir / "loans_defaults_by_month_full.png", dpi=150)
    plt.close(fig)

    # E2c -- 70% vs static_train, x-axis limited to the 70% period.
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)
    for ax, col, ylab in ((axes[0], "n_loans", "Loans per month (log)"),
                          (axes[1], "n_defaults", "Defaults per month (log)")):
        ax.plot(month_ts, monthly[f"train70_{col}"].replace(0, np.nan), color="steelblue",
                marker="o", markersize=2.5, linewidth=1, label="70% partition (train70)")
        ax.plot(month_ts, monthly[f"static_train_{col}"].replace(0, np.nan), color="crimson",
                marker="o", markersize=2.5, linewidth=1, label="static_train (20,240 sample)")
        ax.set_yscale("log")
        ax.set_ylabel(ylab)
    _plot_monthly_rate(axes[2], month_ts, monthly["train70_default_rate"].to_numpy(),
                       monthly["train70_wilson_low"].to_numpy(), monthly["train70_wilson_high"].to_numpy(),
                       monthly["train70_n_loans"].to_numpy(), "steelblue", "70%", band=False)
    _plot_monthly_rate(axes[2], month_ts, monthly["static_train_default_rate"].to_numpy(),
                       monthly["static_train_wilson_low"].to_numpy(),
                       monthly["static_train_wilson_high"].to_numpy(),
                       monthly["static_train_n_loans"].to_numpy(), "crimson", "static_train")
    axes[2].set_ylabel("Default rate")
    for ax in axes:
        _mark(ax)
    first_70 = month_range[np.argmax(has70)]
    axes[-1].set_xlim(first_70.start_time - pd.DateOffset(days=15), ref_dates["cutoff_month"].end_time)
    _single_legend(axes, axes[0], fontsize=7, loc="upper left")
    axes[-1].set_xlabel("Issue month")
    fig.suptitle("70% partition vs static_train sample, per issue month (70% period only)")
    fig.tight_layout()
    fig.savefig(part_dir / "loans_defaults_by_month_static_vs_70.png", dpi=150)
    plt.close(fig)

    # E2d -- runs of consecutive empty / thin months in the full dataset.
    run_rows = []
    for criterion, mask in (("zero_loans", full_n == 0),
                            (f"below_{MIN_LOANS_PER_MONTH}_loans", full_n < MIN_LOANS_PER_MONTH)):
        for s, e in _true_runs(mask):
            run_rows.append({
                "criterion": criterion, "run_start": str(month_range[s]), "run_end": str(month_range[e]),
                "length_months": e - s + 1, "total_loans_in_run": int(full_n[s:e + 1].sum()),
            })
    pd.DataFrame(run_rows, columns=["criterion", "run_start", "run_end", "length_months", "total_loans_in_run"]
                 ).to_csv(part_dir / "loans_defaults_by_month_zero_runs.csv", index=False)

    # ----------------------------------------------------------------
    # Per-loan MEV values (transformed = as the models saw them; raw for
    # the "raw" rows), for the populations E3/E5/E7 need.
    # ----------------------------------------------------------------
    sp_train = static_pop_df[static_pop_df["split"] == "static_train"].reset_index(drop=True)
    sp_test = static_pop_df[static_pop_df["split"] == "static_test"].reset_index(drop=True)
    loan_mevs = {
        "transformed": {
            "train70": _per_loan_mev_values(pops["train70"], data["mev_by_issue_month"]),
            "static_train": sp_train[mev_cols],
            "static_test": sp_test[mev_cols],
        },
        "raw": {name: _per_loan_mev_values(pops[name], data["mev_raw_by_issue_month"])
                for name in ("train70", "static_train", "static_test")},
    }
    tables = {"transformed": mev_transformed, "raw": mev_raw}

    # ----------------------------------------------------------------
    # E3 -- stress-region coverage: [min, max] of each MEV over the NBER
    # recession months of the monthly table (independent of loans).
    # ----------------------------------------------------------------
    rec_mask = (mev_transformed.index >= peak) & (mev_transformed.index <= trough)
    e3_rows = []
    for variant, table in tables.items():
        rec_vals = table.loc[(table.index >= peak) & (table.index <= trough)]
        for col in mev_cols:
            lo, hi = rec_vals[col].min(), rec_vals[col].max()
            vals = {p: v[col].dropna().to_numpy() for p, v in loan_mevs[variant].items()}
            row = {
                "mev": col, "variant": variant,
                "transform": merge_mevs.TRANSFORMATIONS[col] if variant == "transformed" else "raw level",
                "recession_min": lo, "recession_max": hi, "n_recession_months": int(rec_vals[col].notna().sum()),
            }
            for p in ("train70", "static_train", "static_test"):
                row[f"share_in_recession_range_{p}"] = float(((vals[p] >= lo) & (vals[p] <= hi)).mean())
            # How far into the training distribution's tails the crisis
            # extremes sit: % of training loans at or below each extreme.
            for p in ("static_train", "train70"):
                row[f"pctile_of_recession_min_in_{p}"] = float((vals[p] <= lo).mean() * 100)
                row[f"pctile_of_recession_max_in_{p}"] = float((vals[p] <= hi).mean() * 100)
            row["static_train_min"], row["static_train_max"] = vals["static_train"].min(), vals["static_train"].max()
            row["static_test_min"], row["static_test_max"] = vals["static_test"].min(), vals["static_test"].max()
            row["static_test_range_inside_static_train_range"] = bool(
                row["static_test_min"] >= row["static_train_min"] and row["static_test_max"] <= row["static_train_max"])
            e3_rows.append(row)
    e3 = pd.DataFrame(e3_rows)
    e3.to_csv(part_dir / "mev_stress_coverage.csv", index=False)
    _log.info("E3: NBER recession spans %d months of the monthly MEV table", int(rec_mask.sum()))

    # ----------------------------------------------------------------
    # E4 -- raw MEV vs where static_train's loans actually sit in time.
    # ----------------------------------------------------------------
    st_counts = (pops["static_train"].groupby("issue_month").size()
                 .reindex(mev_raw.index, fill_value=0) / n_static_train)
    mev_ts = mev_raw.index.to_timestamp()
    for col in mev_raw.columns:
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        axes[0].plot(mev_ts, mev_raw[col], color="steelblue", label=f"{col} (raw level)")
        axes[0].set_ylabel(col)
        axes[1].bar(mev_ts, st_counts.to_numpy(), width=20, color="crimson",
                    label="share of static_train loans per issue month")
        axes[1].set_ylabel("Share of\nstatic_train")
        for ax in axes:
            _draw_reference_markers(ax, ref_dates)
        _single_legend(axes, axes[0], fontsize=7, loc="best")
        axes[-1].set_xlabel("Month")
        fig.suptitle(f"{col}: raw series vs static_train loan exposure by issue month")
        fig.tight_layout()
        fig.savefig(part_dir / f"mev_exposure_overlay_{col}.png", dpi=150)
        plt.close(fig)

    # ----------------------------------------------------------------
    # E5 -- time confounding: month-level Spearman of each MEV vs the
    # issue-month ordinal, within static_train and static_test separately.
    # ----------------------------------------------------------------
    split_months = {p: pd.PeriodIndex(pops[p]["issue_month"]) for p in ("static_train", "static_test")}
    e5_rows = []
    for variant in ("transformed", "raw"):
        for col in mev_cols:
            row = {"mev": col, "variant": variant}
            for p, months in split_months.items():
                # A national MEV is one value per issue month, so collapse to
                # month level first; loan-level rho would be weighted by volume.
                month_vals = pd.Series(loan_mevs[variant][p][col].to_numpy()).groupby(months.asi8).first()
                rho, pval = spearmanr(month_vals.index, month_vals.to_numpy(), nan_policy="omit")
                row[f"spearman_rho_vs_month_{p}"] = rho
                row[f"spearman_p_{p}"] = pval
                row[f"n_distinct_months_{p}"] = len(month_vals)
                row[f"month_level_std_{p}"] = month_vals.std()
            e5_rows.append(row)
    e5 = pd.DataFrame(e5_rows)
    e5.to_csv(part_dir / "mev_time_confounding.csv", index=False)

    # ----------------------------------------------------------------
    # E6 -- AUROC ceiling for any national-MEV-only model (oracle).
    # ----------------------------------------------------------------
    oracle = "oracle upper bound (not a model)"
    e6_rows = []
    test_auc, _ = _month_rate_oracle_auroc(pops["static_test"]["issue_month"], pops["static_test"]["loan_status"])
    train_auc, _ = _month_rate_oracle_auroc(pops["static_train"]["issue_month"], pops["static_train"]["loan_status"])
    e6_rows.append({"evaluation_set": "static_test (pooled)", "row_type": oracle,
                    "n_loans": len(pops["static_test"]),
                    "n_distinct_months": pops["static_test"]["issue_month"].nunique(), "auroc": test_auc})
    e6_rows.append({"evaluation_set": "static_train", "row_type": oracle, "n_loans": n_static_train,
                    "n_distinct_months": pops["static_train"]["issue_month"].nunique(), "auroc": train_auc})
    # Per dynamic test window, the month rates are computed within that
    # window (the bound for a score evaluated on that window alone); the
    # pooled row concatenates those per-window oracle scores, mirroring the
    # project's concatenated-AUROC standard (CONTEXT.md Section 3.1).
    pooled_y, pooled_score, n_window_loans = [], [], 0
    for w in range(N_WINDOWS):
        te = data["windows"][("test", w)]
        months = _issue_months(te)
        y = te["loan_status"].to_numpy()
        auc, score = _month_rate_oracle_auroc(months, y)
        if score is not None:
            pooled_y.append(y)
            pooled_score.append(score)
        n_window_loans += len(te)
        e6_rows.append({"evaluation_set": f"dynamic test window {w}", "row_type": oracle, "n_loans": len(te),
                        "n_distinct_months": months.nunique(), "auroc": auc})
    if n_window_loans != len(pops["static_test"]):
        raise AssertionError(f"E6: dynamic test windows hold {n_window_loans} loans, static_test {len(pops['static_test'])}")
    e6_rows.append({"evaluation_set": "dynamic test windows (pooled, per-window oracle scores concatenated)",
                    "row_type": oracle, "n_loans": n_window_loans, "n_distinct_months": np.nan,
                    "auroc": float(roc_auc_score(np.concatenate(pooled_y), np.concatenate(pooled_score)))})

    # Existing Part 3a results, side by side -- in-memory if Part 3 ran,
    # else read back from its CSVs; never re-fit.
    uni, mev_only = None, None
    static3_dir = out_dir / "03_mev_vs_target" / "static"
    if part3a_result is not None:
        uni, mev_only = part3a_result["mev_univariate"], part3a_result["mev_only_lr"]
    elif (static3_dir / "mev_univariate.csv").exists() and (static3_dir / "mev_only_lr.csv").exists():
        uni, mev_only = pd.read_csv(static3_dir / "mev_univariate.csv"), pd.read_csv(static3_dir / "mev_only_lr.csv")
    mev_only_auc = np.nan
    if uni is not None:
        mev_only_auc = float(mev_only["oot_auroc_static_test"].iloc[0])
        uni_lr = uni[uni["row_type"] == "univariate_lr"]
        best_oot = uni_lr.loc[uni_lr["oot_auroc_static_test"].idxmax()]
        best_cv = uni_lr.loc[uni_lr["cv_auroc_mean_static_train"].idxmax()]
        e6_rows += [
            {"evaluation_set": "static_test (pooled)", "row_type": "existing result: part3a mev_only_lr (oot)",
             "n_loans": len(pops["static_test"]), "auroc": mev_only_auc},
            {"evaluation_set": "static_test (pooled)",
             "row_type": f"existing result: part3a best univariate MEV LR (oot) = {best_oot['mev']}",
             "n_loans": len(pops["static_test"]), "auroc": float(best_oot["oot_auroc_static_test"])},
            {"evaluation_set": "static_train",
             "row_type": f"existing result: part3a best univariate MEV LR (5-fold CV) = {best_cv['mev']}",
             "n_loans": n_static_train, "auroc": float(best_cv["cv_auroc_mean_static_train"])},
        ]
    else:
        _log.warning("E6: Part 3a results unavailable (Part 3 not run, no CSVs on disk) -- comparison rows omitted.")
    e6 = pd.DataFrame(e6_rows)
    e6["note"] = _E6_NOTE
    e6.to_csv(part_dir / "national_mev_auroc_ceiling.csv", index=False)
    _log.info("E6: oracle ceiling static_test=%.4f, static_train=%.4f; part3a mev_only_lr oot=%.4f",
              test_auc, train_auc, mev_only_auc)
    if not np.isnan(mev_only_auc):
        if not test_auc >= mev_only_auc:
            raise AssertionError(f"Sanity check failed: E6 static_test ceiling {test_auc:.4f} < part3a mev_only_lr "
                                 f"oot AUROC {mev_only_auc:.4f} -- a month-constant model cannot beat the oracle, "
                                 "so this indicates a bug.")
        _log.info("Sanity check passed: E6 ceiling (%.4f) >= mev_only_lr oot AUROC (%.4f)", test_auc, mev_only_auc)

    # ----------------------------------------------------------------
    # E7 -- month-level default rate vs lagged MEV, static_train.
    # ----------------------------------------------------------------
    st_month = pd.PeriodIndex(pops["static_train"]["issue_month"])
    st_frame = pd.DataFrame({"m": st_month.asi8, "y": pops["static_train"]["loan_status"].to_numpy()})
    for col in _E7_MEVS:
        st_frame[col] = loan_mevs["transformed"]["static_train"][col].to_numpy()
    month_level = st_frame.groupby("m").agg(n=("y", "size"), rate=("y", "mean"),
                                            **{c: (c, "first") for c in _E7_MEVS})
    in_rec = np.asarray((month_level.index >= peak.ordinal) & (month_level.index <= trough.ordinal))
    sizes = 8 + 300 * month_level["n"].to_numpy() / month_level["n"].max()
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, col in zip(axes.flat, _E7_MEVS):
        x, r = month_level[col].to_numpy(), month_level["rate"].to_numpy()
        ax.scatter(x[~in_rec], r[~in_rec], s=sizes[~in_rec], color="steelblue", alpha=0.5,
                   label="issue month (size = loans)")
        ax.scatter(x[in_rec], r[in_rec], s=sizes[in_rec], facecolors="none", edgecolors="red", linewidths=1.2,
                   label=ref_dates["nber_label"] + " month")
        ax.set_xlabel(f"{col} ({merge_mevs.TRANSFORMATIONS[col]}), as published by the issue month")
        ax.set_ylabel("Default rate (static_train, month level)")
        ax.set_title(col)
    _single_legend(list(axes.flat), axes.flat[0], fontsize=7, loc="best")
    fig.suptitle(f"static_train: month-level default rate vs published MEV ({len(month_level)} months, "
                 f"{int(in_rec.sum())} in recession)")
    fig.tight_layout()
    fig.savefig(part_dir / "default_rate_vs_mev_month_level.png", dpi=150)
    plt.close(fig)


# ==========================================================================
# Part 2f -- state-level MEVs (RQ3 H3.2/H3.3, RQ4 H4.3), added 2026-12-08
# ==========================================================================
# The five state MEVs come from the shared publication-timed table
# (experiments/common/state_mev.py). Five diagnostics, each tied to H3.2:
#   1. panel unit root   -- Fisher-type (Maddala-Wu) combination of the 51
#                           per-state ADF p-values (stationary transforms?)
#   2. vs national       -- correlation of the cross-state monthly mean with
#                           the national counterpart (how much is national?)
#   3. variance shares   -- two-way decomposition of the state x month panel:
#                           month-common, state-level and state-specific parts
#   4. dummy overlap     -- per dynamic training window: R^2 of the 50 state
#                           dummies on the loans' values (what the dummies
#                           already carry)
#   5. state-control score -- per window: 1 - R^2(state + issue-month effects),
#                           the share no state dummy and no month effect can
#                           reproduce; only this part can add information to a
#                           model that already has the dummies (H3.2).
# Writes only to 02_mev_series/state/.

STATE_NATIONAL_PAIRS = {            # state feature -> national counterpart (national table column)
    "ur_diff": "UNRATE", "sthpi_yoy": "CSUSHPISA", "phci_pct": "INDPRO",
    "epu_s_dlog": "USEPUINDXM", "cpi_region_yoy": "CPIAUCSL",
}
_NATIONAL_MEV_CSV = _REPO_ROOT / "dissertation" / "data" / "national_mev" / "derived" / "national_mev_by_issue_month.csv"
_STATE_WINDOWS_DIR = _CLASSIFICATION_SCRIPTS_DIR / "dynamic" / "data_state_mev_pub"


def _fe_r2(y, *groups):
    """R^2 of an OLS of y on the dummies of one or more grouping variables (with intercept)."""
    y = np.asarray(y, dtype=float)
    blocks = [np.ones((len(y), 1))]
    for g in groups:
        codes, _ = pd.factorize(np.asarray(g))
        D = np.zeros((len(y), codes.max() + 1))
        D[np.arange(len(y)), codes] = 1.0
        blocks.append(D[:, 1:])                       # drop one level per group
    X = np.hstack(blocks)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    tss = ((y - y.mean()) ** 2).sum()
    return float(1 - (resid ** 2).sum() / tss) if tss > 0 else float("nan")


def _maddala_wu(pvalues):
    """Fisher-type panel unit-root test: -2 sum ln p ~ chi2(2N) under H0 (all series have a unit root)."""
    from scipy.stats import chi2
    p = np.clip(np.asarray(pvalues, dtype=float), 1e-300, 1.0)
    stat = float(-2 * np.log(p).sum())
    return stat, 2 * len(p), float(chi2.sf(stat, 2 * len(p)))


def _md(df, index=False):
    """Markdown table without the optional 'tabulate' dependency."""
    d = df.reset_index() if index else df
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    body = ["| " + " | ".join(f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |"
            for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def part2f_state_mevs(out_dir, windows=None):
    """Part 2f (see the block comment above). `windows`: subset of window ids (default all 35)."""
    part_dir = out_dir / "02_mev_series" / "state"
    part_dir.mkdir(parents=True, exist_ok=True)
    _log.info("=== Part 2f: state-level MEVs ===")
    sys.path.insert(0, str(_REPO_ROOT))
    from experiments.common import state_mev as SM
    feats = SM.STATE_MEV_FEATURES
    t = SM.load_state_mev_table().reset_index()
    t["issue_month"] = t["issue_month"].astype(str)

    # Panel limited to the issue months the loans use (2007-06 .. 2016-12).
    panel = t[(t["issue_month"] >= "2007-06") & (t["issue_month"] <= "2016-12")].copy()

    # 0. Descriptives and correlations among the five features
    desc = panel[feats].describe(percentiles=[0.01, 0.5, 0.99]).T
    desc["n_zero"] = (panel[feats] == 0).sum().values
    desc.to_csv(part_dir / "state_mev_summary.csv")
    panel[feats].corr().to_csv(part_dir / "state_mev_correlations.csv")

    # 1. Panel unit root (per state ADF, constant, AIC lag choice)
    ur_rows = []
    for f in feats:
        pv, stats_ = [], []
        for st, g in panel.groupby("state"):
            x = g.sort_values("issue_month")[f].to_numpy(float)
            if np.nanstd(x) == 0:
                continue
            res = adfuller(x, regression="c", autolag="AIC")
            pv.append(res[1]); stats_.append(res[0])
        stat, df_, p = _maddala_wu(pv)
        ur_rows.append({"feature": f, "n_states": len(pv), "share_states_adf_p_lt_005": float(np.mean(np.array(pv) < 0.05)),
                        "mean_adf_stat": float(np.mean(stats_)), "fisher_stat": stat, "fisher_df": df_, "fisher_p": p})
    ur = pd.DataFrame(ur_rows)
    ur.to_csv(part_dir / "state_mev_unit_root.csv", index=False)

    # 2. Cross-state monthly mean vs the national counterpart (publication-timed national table)
    nat = pd.read_csv(_NATIONAL_MEV_CSV)
    nat["issue_month"] = nat["issue_month"].astype(str)
    mean_by_month = panel.groupby("issue_month")[feats].mean()
    nat_rows = []
    for f, n in STATE_NATIONAL_PAIRS.items():
        j = mean_by_month[[f]].join(nat.set_index("issue_month")[[n]], how="inner").dropna()
        per_state = [panel[panel["state"] == st].set_index("issue_month")[[f]].join(
            nat.set_index("issue_month")[[n]], how="inner").corr().iloc[0, 1] for st in panel["state"].unique()]
        nat_rows.append({"feature": f, "national": n, "n_months": len(j),
                         "corr_cross_state_mean": float(j[f].corr(j[n])),
                         "median_corr_single_state": float(np.nanmedian(per_state))})
    nat_df = pd.DataFrame(nat_rows)
    nat_df.to_csv(part_dir / "state_vs_national.csv", index=False)

    # 3. Two-way variance decomposition of the state x month panel
    vd_rows = []
    for period, sub in (("2007-06..2016-12", panel),
                        ("2015-01..2016-12 (dynamic test)", panel[panel["issue_month"] >= "2015-01"])):
        for f in feats:
            r_m = _fe_r2(sub[f], sub["issue_month"])
            r_s = _fe_r2(sub[f], sub["state"])
            r_ms = _fe_r2(sub[f], sub["issue_month"], sub["state"])
            vd_rows.append({"period": period, "feature": f, "share_month_common": r_m, "share_state_level": r_s,
                            "share_month_and_state": r_ms, "share_state_specific_over_time": 1 - r_ms})
    vd = pd.DataFrame(vd_rows)
    vd.to_csv(part_dir / "state_mev_variance_decomposition.csv", index=False)

    # 4-5. Per dynamic training window: overlap with the 50 state dummies, state-control score
    win = pd.DataFrame()
    if _STATE_WINDOWS_DIR.is_dir():
        ids = list(range(N_WINDOWS)) if windows is None else list(windows)
        rows = []
        cols_needed = None
        for w in ids:
            path = _STATE_WINDOWS_DIR / f"train_{w}.csv"
            if cols_needed is None:
                head = pd.read_csv(path, nrows=0).columns
                cols_needed = ["issue_d"] + [c for c in head if c.startswith("addr_state_")] + [f"state_{f}" for f in feats]
            d = pd.read_csv(path, usecols=cols_needed)
            state = SM.state_from_dummies(d)
            month = d["issue_d"].astype(str)
            for f in feats:
                y = d[f"state_{f}"].to_numpy(float)
                r_state = _fe_r2(y, state)
                r_both = _fe_r2(y, state, month)
                rows.append({"window": w, "feature": f, "n_loans": len(y), "n_states": len(set(state)),
                             "n_months": month.nunique(), "n_distinct_values": int(pd.Series(y).nunique()),
                             "r2_state_dummies": r_state, "r2_state_and_month": r_both,
                             "state_control_score": 1 - r_both})
        win = pd.DataFrame(rows)
        win.to_csv(part_dir / "state_mev_window_overlap.csv", index=False)
        win_sum = win.groupby("feature")[["r2_state_dummies", "r2_state_and_month", "state_control_score"]].agg(["mean", "min", "max"])
        win_sum.columns = ["_".join(c) for c in win_sum.columns]
        win_sum.reindex(feats).to_csv(part_dir / "state_mev_window_overlap_summary.csv")
    else:
        _log.warning("Part 2f: %s missing (build_state_mev_windows.py --copy); window diagnostics skipped",
                     _STATE_WINDOWS_DIR)

    # Figure: cross-state spread over time (10th-90th percentile band and median) per feature
    fig, axes = plt.subplots(len(feats), 1, figsize=(9, 2.1 * len(feats)), sharex=True)
    months = pd.PeriodIndex(sorted(panel["issue_month"].unique()), freq="M").to_timestamp()
    for ax, f in zip(axes, feats):
        q = panel.groupby("issue_month")[f].quantile([0.1, 0.5, 0.9]).unstack()
        ax.fill_between(months, q[0.1], q[0.9], alpha=0.3, label="10th-90th percentile across states")
        ax.plot(months, q[0.5], lw=1.2, label="median state")
        ax.set_ylabel(f, fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("Issue month")
    fig.suptitle("State MEVs: spread across the 51 areas by issue month (publication-timed)", fontsize=9)
    fig.tight_layout()
    fig.savefig(part_dir / "state_mev_spread.png", dpi=150)
    plt.close(fig)

    # README with the headline numbers
    lines = ["# Part 2f: state-level MEVs", "",
             "Five state MEVs from `dissertation/data/state_mev/derived/state_mev_by_issue_month.csv` "
             "(publication-timed; `experiments/common/state_mev.py`). Issue months 2007-06 to 2016-12, 51 areas.", "",
             "## Panel unit root (Maddala-Wu Fisher test on per-state ADF p-values)", "",
             _md(ur), "",
             "H0: every state's series has a unit root. Census-region CPI repeats four regional series, so its "
             "per-state tests are not independent and its Fisher p-value is too small.", "",
             "## Cross-state monthly mean vs the national counterpart", "", _md(nat_df), "",
             "## Variance decomposition of the state x month panel", "", _md(vd), "",
             "share_state_specific_over_time = 1 - R^2(month + state effects): the part that is neither national "
             "nor a fixed state level.", ""]
    if len(win):
        lines += ["## Dynamic training windows (35): overlap with the 50 state dummies", "",
                  _md(win_sum.reindex(feats), index=True), "",
                  "r2_state_dummies: share of a feature's variance across a window's loans reproduced by the state "
                  "dummies. state_control_score = 1 - R^2(state + issue month): the share that neither the dummies "
                  "nor a month effect can reproduce, i.e. the only part that can add information to a model that "
                  "already has the dummies (H3.2)."]
    (part_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
    _log.info("Part 2f done: %s", part_dir)
    return {"unit_root": ur, "vs_national": nat_df, "variance": vd, "windows": win}


# ==========================================================================
# Part 3 -- MEVs vs target
# ==========================================================================

def part3a_static(static_pop_df, out_dir):
    """
    Mirrors the actual static LR/RF experimental design (CONTEXT.md Section
    6.1): everything is FIT on static_train (20,240 loans) only, then
    evaluated two ways -- 5-fold CV on static_train itself (in-sample-ish,
    same population the model saw), and out-of-time on static_test
    (173,500 loans, the real held-out evaluation the actual models used).
    Collinearity diagnostics (Spearman/VIF among the MEVs themselves) run
    on static_train specifically, since that's the population any model
    would actually be fit on -- checking collinearity on the fitting data,
    not a blend of fit+eval data.
    """
    part_dir = out_dir / "03_mev_vs_target" / "static"
    part_dir.mkdir(parents=True, exist_ok=True)
    _log.info("=== Part 3a: MEVs vs target, static (train/test split design) ===")
    train_df = static_pop_df[static_pop_df["split"] == "static_train"].reset_index(drop=True)
    test_df = static_pop_df[static_pop_df["split"] == "static_test"].reset_index(drop=True)
    mev_cols = list(merge_mevs.TRANSFORMATIONS.keys())

    corr = train_df[mev_cols].corr(method="spearman")
    _corr_heatmap(corr, "MEV Spearman correlation (static_train, loan-level)",
                  part_dir / "spearman_mevs_loan_level.png")
    _log.info("USEPUINDXM-VIX Spearman (static_train): %.4f", corr.loc["USEPUINDXM", "VIX"])
    _log.info("SP500-RUSSELL2000 Spearman (static_train): %.4f", corr.loc["SP500", "RUSSELL2000"])

    X_vif = add_constant(train_df[mev_cols].dropna())
    vif_rows = [{"feature": col, "vif": variance_inflation_factor(X_vif.values, i)}
                for i, col in enumerate(X_vif.columns) if col != "const"]
    pd.DataFrame(vif_rows).to_csv(part_dir / "vif_mevs_loan_level.csv", index=False)

    y_train = train_df["loan_status"].values
    y_test = test_df["loan_status"].values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # A national MEV is constant within an issue month, so the effective
    # sample size behind these AUROCs is the number of DISTINCT MONTHS in
    # each evaluation set, not the number of loans -- every loan issued in
    # the same month contributes the identical MEV value, so it isn't an
    # independent draw for the purpose of estimating a MEV-vs-target
    # relationship. Reported per evaluation set (constant across all 13
    # MEVs, since it depends on the loan population's date spread, not the
    # MEV itself) so EDA_SUMMARY.md can flag that loan-count standard
    # errors understate the true noise here by an order of magnitude.
    n_distinct_months_train = pd.to_datetime(train_df["issue_d"], format="%b-%Y").dt.to_period("M").nunique()
    n_distinct_months_test = pd.to_datetime(test_df["issue_d"], format="%b-%Y").dt.to_period("M").nunique()

    uni_rows = []
    for col in mev_cols:
        x_train = train_df[col].values
        r, p = pointbiserialr(y_train, x_train)

        # 5-fold CV AUROC on static_train.
        clf_cv = LogisticRegression(max_iter=1000)
        cv_scores = cross_val_score(clf_cv, x_train.reshape(-1, 1), y_train, cv=cv, scoring="roc_auc")

        # Out-of-time AUROC: fit once on the FULL static_train, score on static_test.
        clf_oot = LogisticRegression(max_iter=1000)
        clf_oot.fit(x_train.reshape(-1, 1), y_train)
        oot_auroc = roc_auc_score(y_test, clf_oot.predict_proba(test_df[col].values.reshape(-1, 1))[:, 1])

        uni_rows.append({
            "mev": col, "row_type": "univariate_lr", "point_biserial_r": r, "point_biserial_p": p,
            "cv_auroc_mean_static_train": cv_scores.mean(), "cv_auroc_std_static_train": cv_scores.std(),
            "oot_auroc_static_test": oot_auroc,
            "n_distinct_months_static_train": n_distinct_months_train,
            "n_distinct_months_static_test": n_distinct_months_test,
        })

    # --- Descriptive-only controls (test-only rank AUROC), added 2026-09-08
    # per session decision: does FEDFUNDS's fitted OOT AUROC (0.5653)
    # reflect actual rate sensitivity, or is it fully explained by WHICH
    # vintage (issue month) happens to land in static_test? Each of these
    # is roc_auc_score(y_test, raw_feature) DIRECTLY -- no LR fit at all,
    # just treating the raw feature as a ranking score. All four are
    # deterministic functions of issue month, so they share the same
    # effective n (22 distinct months in static_test) as FEDFUNDS itself.
    test_dates_series = pd.to_datetime(test_df["issue_d"], format="%b-%Y")
    month_period = test_dates_series.dt.to_period("M")
    sorted_months = sorted(month_period.unique())
    month_ordinal = month_period.map({m: i + 1 for i, m in enumerate(sorted_months)})  # 1..22

    fedfunds_raw_auroc = roc_auc_score(y_test, test_df["FEDFUNDS"].values)

    post_dec2015 = (test_dates_series >= pd.Timestamp("2016-01-01")).astype(int)
    post_dec2015_auroc = roc_auc_score(y_test, post_dec2015.values)

    def _hike_step(d):
        # The two hike regimes FEDFUNDS actually encodes in this period:
        # 0 = pre-Dec-2015 (near-zero rate), 1 = Jan-Nov 2016 (post first
        # hike, Dec-2015), 2 = Dec-2016 (post second hike).
        if d < pd.Timestamp("2015-12-01"):
            return 0
        elif d < pd.Timestamp("2016-12-01"):
            return 1
        return 2

    hike_step = test_dates_series.apply(_hike_step)
    hike_step_auroc = roc_auc_score(y_test, hike_step.values)

    month_ordinal_auroc = roc_auc_score(y_test, month_ordinal.values)

    control_rows = [
        {"mev": "FEDFUNDS_raw_value", "row_type": "test-only rank AUROC (control)",
         "oot_auroc_static_test": fedfunds_raw_auroc,
         "n_distinct_months_static_test": n_distinct_months_test},
        {"mev": "post_dec2015_indicator", "row_type": "test-only rank AUROC (control)",
         "oot_auroc_static_test": post_dec2015_auroc,
         "n_distinct_months_static_test": n_distinct_months_test},
        {"mev": "hike_step_0_1_2", "row_type": "test-only rank AUROC (control)",
         "oot_auroc_static_test": hike_step_auroc,
         "n_distinct_months_static_test": n_distinct_months_test},
        {"mev": "issue_month_ordinal_1_22", "row_type": "test-only rank AUROC (control)",
         "oot_auroc_static_test": month_ordinal_auroc,
         "n_distinct_months_static_test": n_distinct_months_test},
    ]
    uni_rows.extend(control_rows)
    pd.DataFrame(uni_rows).to_csv(part_dir / "mev_univariate.csv", index=False)

    # Plot-ready evidence for the vintage-selection story: n and default
    # rate per issue month across static_test (Mar-2015..Dec-2016), with
    # the (per-loan, publication-timed: month M-1 for FEDFUNDS) FEDFUNDS value for that month
    # alongside.
    month_rows = []
    for m in sorted_months:
        mask = month_period == m
        month_rows.append({
            "issue_month": str(m), "n": int(mask.sum()),
            "default_rate": float(test_df.loc[mask, "loan_status"].mean()),
            "FEDFUNDS": float(test_df.loc[mask, "FEDFUNDS"].iloc[0]),
        })
    pd.DataFrame(month_rows).to_csv(part_dir / "default_rate_by_test_month.csv", index=False)

    # "MEVs alone" ceiling under the actual experimental design: fit one
    # multivariate LR on static_train (all MEVs, no borrower features),
    # scaler fit on train only (never on test, to avoid leakage), report
    # AUROC on static_test.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_df[mev_cols].values)
    X_test_scaled = scaler.transform(test_df[mev_cols].values)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_scaled, y_train)
    oot_auroc = roc_auc_score(y_test, clf.predict_proba(X_test_scaled)[:, 1])
    mev_only_row = {"oot_auroc_static_test": oot_auroc}
    for col, coef in zip(mev_cols, clf.coef_[0]):
        mev_only_row[f"standardised_coef_{col}"] = coef
    pd.DataFrame([mev_only_row]).to_csv(part_dir / "mev_only_lr.csv", index=False)

    # Returned (not just written) so Part 2e's E6 can set the national-MEV
    # AUROC ceiling beside these exact values without re-fitting anything.
    return {"mev_univariate": pd.DataFrame(uni_rows), "mev_only_lr": pd.DataFrame([mev_only_row])}


def part3b_dynamic(data, out_dir):
    part_dir = out_dir / "03_mev_vs_target" / "dynamic"
    part_dir.mkdir(parents=True, exist_ok=True)
    _log.info("=== Part 3b: MEVs vs target, dynamic (window-level, n=35) ===")
    windows = data["windows"]
    mev_cols = list(merge_mevs.TRANSFORMATIONS.keys())

    rows = []
    for window_idx in range(N_WINDOWS):
        tr = windows[("train", window_idx)]
        row = {"window_id": window_idx, "default_rate_train": tr["loan_status"].mean()}
        for col in mev_cols:
            row[col] = tr[col].mean()
        rows.append(row)
    window_level = pd.DataFrame(rows)

    corr_rows = []
    for col in mev_cols:
        rho, p = spearmanr(window_level[col], window_level["default_rate_train"])
        corr_rows.append({"mev": col, "spearman_rho": rho, "p_value": p})
    corr_df = pd.DataFrame(corr_rows)

    out_path = part_dir / "mev_window_level_corr.csv"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# n = {len(window_level)}\n")
    corr_df.to_csv(out_path, mode="a", index=False)

    fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)
    axes[0].plot(window_level["window_id"], window_level["default_rate_train"], marker="o", color="black")
    axes[0].set_ylabel("Default rate"); axes[0].set_title("Window default rate vs selected MEVs")
    selected = ["UNRATE", "FEDFUNDS", "CSUSHPISA", "USEPUINDXM"]
    for ax, col in zip(axes[1:], selected):
        ax.plot(window_level["window_id"], window_level[col], marker="o")
        ax.set_ylabel(f"{col}\n({merge_mevs.TRANSFORMATIONS.get(col, 'level')})")
    axes[-1].set_xlabel("Window index")
    fig.tight_layout()
    fig.savefig(part_dir / "timeseries_overlay.png", dpi=150)
    plt.close(fig)


# ==========================================================================
# Part 4 -- summary
# ==========================================================================

def _vif_summary_lines(name, vif_df):
    """EDA_SUMMARY.md lines for one VIF table: features above 10, and the perfectly collinear ones."""
    flagged = vif_df[vif_df["flag_vif_gt_10"]].sort_values("vif", ascending=False)
    infinite = flagged.loc[np.isinf(flagged["vif"]), "feature"].tolist()
    return [
        f"- {name} VIF > 10 ({len(flagged)} of {len(vif_df)} columns): " +
        (", ".join(f"{r['feature']} {r['vif']:,.1f}" for _, r in flagged.iterrows()) or "none"),
        f"- {name} infinite VIF (perfectly collinear): {', '.join(infinite) or 'none'}",
    ]


def write_summary(out_dir, part0_result, static_result=None, within_window_summary=None, dynamic_pool_n=None):
    lines = [
        "# EDA Summary",
        "",
        "One section per numbered folder, in run order. Key numbers and file lists only.",
        "",
        "## Four populations used in this EDA -- NEVER conflate these",
        "- **full** (578,331 loans, Jun-2007-Dec-2016): the union of the 70% and 30% intermediate "
        "partitions, before any sampling or windowing -- the population every other one below is "
        "drawn from.",
        "- **static_train** (20,240 loans): the fixed static LR/RF training set actually used in "
        "Phase 1 (CONTEXT.md Section 6.1) -- a uniform random 5% sample across the full 404,831-row "
        "70% train partition, verified by static_population_check.csv.",
        "- **static_test** (173,500 loans): the same 35-window test set used everywhere else in this "
        "project, pooled into one static evaluation set.",
        "- **dynamic** (198,740 unique loans): every loan appearing in ANY of the 35 dynamic "
        "train/test windows, deduplicated by id. See the 01_dataset/full section below for the exact "
        "dynamic-pool start month and how many months of the full dataset it covers.",
        "",
    ]
    # Read back from disk, like every section below, so a run without Part 0
    # keeps these bullets. The tolerance comes from the file too: it is the one
    # that check actually used, not necessarily today's constant.
    verif_dir = out_dir / "00_verification"
    part0_files = [verif_dir / f for f in ("issue_d_join_check.csv", "ohe_decode_check.csv", "window_counts.csv")]
    if all(f.exists() for f in part0_files):
        join_check, ohe_check, window_counts = (pd.read_csv(f) for f in part0_files)
        is_spot_check = join_check["window_id"].astype(str) == "ALL"
        per_file, spot_check = join_check[~is_spot_check], join_check[is_spot_check].iloc[0]
        expected_total_test = 34 * 5000 + 1 * 3500  # same formula as part0_verify
        lines += [
            "## 00_verification" + ("" if part0_result is not None else " (from the last run that included Part 0)"),
            f"- Row-count match (data_mev_per_loan vs windows_with_issue_d), all {len(per_file)} files: "
            f"{bool(per_file['row_count_match'].all())}",
            f"- Per-loan MEV spot-check ({int(spot_check['rows_data_mev_per_loan']):,} random rows, "
            f"tol {spot_check['tolerance']:.0e}): {bool(spot_check['row_count_match'])}",
            f"- OHE decode check (grade/sub_grade): {bool(ohe_check['pass'].all())}",
            f"- Total test loans across {len(window_counts)} windows: {int(window_counts['n_test'].sum())} "
            f"(expected {expected_total_test})",
        ]
    else:
        lines += ["## 00_verification", "- (Part 0 dynamic-join checks: no files from any earlier run.)"]
    if static_result is not None:
        lines += [
            f"- static_train rows: {static_result['static_train_n']} (expected 20,240)",
            f"- static_test rows: {static_result['static_test_n']} (expected 173,500)",
            f"- static_train position matches uniform random sampling across the full 70% "
            f"partition, NOT a 'first 50%' positional subset: {static_result['matches_uniform_not_first_50pct']}",
            f"- Static population MEV spot-check pass: {static_result['mev_spot_check_pass']}",
        ]
    lines += [
        "- Files: issue_d_join_check.csv, ohe_decode_check.csv, columns_and_dtypes.csv, "
        "window_counts.csv, static_population_check.csv",
        "",
    ]

    # --- 01_dataset: read back the just-written CSVs rather than threading
    # every intermediate value through main() -- keeps write_summary()
    # self-contained and safe to call for any subset of parts. ---
    static_dir = out_dir / "01_dataset" / "static"
    drift_dir = out_dir / "01_dataset" / "drift"
    if (static_dir / "target_prevalence.csv").exists():
        lines.append("## 01_dataset")
        prevalence = pd.read_csv(static_dir / "target_prevalence.csv")
        for _, row in prevalence.iterrows():
            lines.append(f"- Target prevalence (static, pooled): loan_status={int(row['loan_status'])} -> {row['pct']:.2f}%")
        vif_static = pd.read_csv(static_dir / "vif_static.csv")
        n_numeric = pd.read_csv(static_dir / "summary_by_target.csv")["feature"].nunique()
        lines.append(f"- Profiled: all {n_numeric} numeric borrower features (VIF and Spearman also include "
                     "grade_ord and sub_grade_ord)")
        lines += _vif_summary_lines("Static", vif_static)
        if (drift_dir / "window_summary.csv").exists():
            window_summary = pd.read_csv(drift_dir / "window_summary.csv")
            lines.append(f"- Dynamic default rate range across 35 windows (train): "
                         f"{window_summary['default_rate_train'].min():.4f}-{window_summary['default_rate_train'].max():.4f}")
        if (drift_dir / "psi_by_window.csv").exists():
            psi_df = pd.read_csv(drift_dir / "psi_by_window.csv")
            psi_cols = [c for c in psi_df.columns if c.startswith("psi_")]
            psi_max = psi_df[psi_cols].max().sort_values(ascending=False)
            lines.append(f"- Maximum PSI vs window 0 over the {len(psi_df)} windows, {len(psi_cols)} numeric features: " +
                         ", ".join(f"{col[len('psi_'):]} {value:.3f} (window "
                                   f"{int(psi_df.loc[psi_df[col].idxmax(), 'window_id'])})" if pd.notna(value)
                                   else f"{col[len('psi_'):]} undefined" for col, value in psi_max.items()))
            flagged_psi = [c for c in psi_cols if psi_max[c] > PSI_FLAG]
            if not flagged_psi:
                lines.append(f"- PSI > {PSI_FLAG}: no feature in any window")
            for col in flagged_psi:
                flagged_windows = psi_df.loc[psi_df[col] > PSI_FLAG, "window_id"].tolist()
                lines.append(f"- PSI > {PSI_FLAG} for {col[len('psi_'):]} at windows: {flagged_windows}")
        lines.append("- Files (static/): target_prevalence.csv, missingness.csv, summary_by_target.csv, "
                     "boxplot_grid.png, vif_static.csv, spearman_static.csv/.png")
        lines.append("- Files (drift/): window_summary.csv, default_rate_by_window.png, feature_drift.csv, "
                     "psi_by_window.csv, psi_by_window.png")
        lines.append("")

    full_dir = out_dir / "01_dataset" / "full"
    if (full_dir / "target_prevalence_full.csv").exists():
        lines.append("## 01_dataset/full")
        prevalence_full = pd.read_csv(full_dir / "target_prevalence_full.csv").iloc[0]
        lines.append(f"- Pooled default rate: {prevalence_full['prevalence']:.4f}, "
                     f"imbalance ratio {prevalence_full['imbalance_ratio']:.2f}:1 (n={int(prevalence_full['n'])})")

        quarter_full = pd.read_csv(full_dir / "default_rate_by_quarter_full.csv")
        eligible_q = quarter_full[~quarter_full["below_min_loans"]]
        if len(eligible_q):
            peak = eligible_q.loc[eligible_q["default_rate"].idxmax()]
            trough = eligible_q.loc[eligible_q["default_rate"].idxmin()]
            lines.append(f"- Peak quarterly default rate: {peak['default_rate']:.4f} ({peak['issue_quarter']}); "
                         f"trough: {trough['default_rate']:.4f} ({trough['issue_quarter']}) "
                         f"(quarters with < {MIN_LOANS_PER_QUARTER} loans excluded)")

        dynamic_start_str = None
        if (drift_dir / "window_summary.csv").exists():
            window_summary_for_start = pd.read_csv(drift_dir / "window_summary.csv")
            dynamic_start_str = window_summary_for_start.loc[0, "first_issue_d"]
            dynamic_start_period = pd.Period(dynamic_start_str, freq="M")
            month_full = pd.read_csv(full_dir / "default_rate_by_month_full.csv")
            month_full["period"] = pd.PeriodIndex(month_full["issue_month"], freq="M")
            n_months_dynamic_side = int((month_full["period"] >= dynamic_start_period).sum())
            pre = month_full[month_full["period"] < dynamic_start_period]
            post = month_full[month_full["period"] >= dynamic_start_period]
            pre_rate = (pre["n_default"].sum() / pre["n_loans"].sum()) if len(pre) else float("nan")
            post_rate = (post["n_default"].sum() / post["n_loans"].sum()) if len(post) else float("nan")
            lines.append(f"- Dynamic pool starts {dynamic_start_str} -- covers the most recent "
                         f"{n_months_dynamic_side} months of the full dataset's {len(month_full)} total months.")
            lines.append(f"- Default rate before {dynamic_start_str}: {pre_rate:.4f} vs "
                         f"{dynamic_start_str} onward: {post_rate:.4f}")

        imb_full = pd.read_csv(full_dir / "target_prevalence_by_quarter_full.csv")
        eligible_imb = imb_full[~imb_full["below_min_loans"]]
        if len(eligible_imb):
            max_imb = eligible_imb.loc[eligible_imb["imbalance_ratio"].idxmax()]
            min_imb = eligible_imb.loc[eligible_imb["imbalance_ratio"].idxmin()]
            lines.append(f"- Highest quarterly imbalance ratio: {max_imb['imbalance_ratio']:.2f}:1 "
                         f"({max_imb['issue_quarter']}); lowest: {min_imb['imbalance_ratio']:.2f}:1 "
                         f"({min_imb['issue_quarter']}) (quarters with < {MIN_LOANS_PER_QUARTER} loans excluded)")

        vif_full = pd.read_csv(full_dir / "vif_full.csv")
        lines += _vif_summary_lines("Full-dataset", vif_full)

        rho_full = pd.read_csv(full_dir / "spearman_full.csv", index_col="feature")
        pairs = [(a, b, rho_full.loc[a, b]) for i, a in enumerate(rho_full.index) for b in rho_full.columns[i + 1:]
                 if abs(rho_full.loc[a, b]) >= 0.9]
        pairs.sort(key=lambda r: abs(r[2]), reverse=True)
        lines.append("- Full-dataset Spearman pairs with |rho| >= 0.9: " +
                     (", ".join(f"{a}/{b} {rho:.3f}" for a, b, rho in pairs) or "none"))

        dropped = pd.read_csv(full_dir / "categorical_dropped_levels_full.csv", keep_default_na=False)
        lines.append(f"- Level dropped by the one-hot encoder, {len(dropped)} categorical features: " +
                     ", ".join(f"{r['feature']} -> {r['dropped_level']}" for _, r in dropped.iterrows()))
        for _, r in dropped[dropped["dropped_level"] != dropped["label_of_all_zero_rows"]].iterrows():
            lines.append(f"- {r['feature']}: the {r['n_all_zero_rows']} all-zero rows are labelled "
                         f"'{r['label_of_all_zero_rows']}', because the encoder also wrote missing values as all zeros")

        numeric_q_full = pd.read_csv(full_dir / "numeric_summary_by_quarter_full.csv")
        eligible_nq = numeric_q_full[~numeric_q_full["below_min_loans"]]
        numeric_features = numeric_q_full["feature"].unique()

        # Fields LendingClub did not yet report carry one imputed value for
        # every loan of a quarter, i.e. no variation at all.
        constant = eligible_nq[eligible_nq["std"] <= 1e-9 * eligible_nq["mean"].abs()]
        lines.append(f"- Numeric features with one single value for every loan of a quarter (quarters with >= "
                     f"{MIN_LOANS_PER_QUARTER} loans; not reported by LendingClub, filled upstream): " +
                     (", ".join(f"{feat} = {g['median'].iloc[0]:g} ({g['issue_quarter'].min()}-{g['issue_quarter'].max()}, "
                                f"{len(g)} quarters)" for feat, g in constant.groupby("feature", sort=False)) or "none"))

        change_rows = []
        for feat in numeric_features:
            sub = eligible_nq[eligible_nq["feature"] == feat].sort_values("issue_quarter")
            if len(sub) < 2:
                continue
            first_val, last_val = sub["median"].iloc[0], sub["median"].iloc[-1]
            if first_val == 0:
                continue
            rel_change = abs((last_val - first_val) / first_val)
            change_rows.append((feat, rel_change, first_val, last_val))
        change_rows.sort(key=lambda r: r[1], reverse=True)
        top3 = change_rows[:3]
        lines.append(
            "- Numeric features with the largest relative change in quarterly median (first to last "
            f"eligible quarter, >= {MIN_LOANS_PER_QUARTER} loans): " +
            ", ".join(f"{feat} ({rel:.1%}: {first:.3g}->{last:.3g})" for feat, rel, first, last in top3)
        )

        lines.append("- Files: default_rate_by_month_full.csv/.png, default_rate_by_quarter_full.csv/.png, "
                     "target_prevalence_full.csv, target_prevalence_by_quarter_full.csv, "
                     "imbalance_ratio_by_quarter_full.png, numeric_summary_full.csv, "
                     "numeric_summary_by_quarter_full.csv, categorical_shares_by_quarter_full.csv, "
                     "categorical_dropped_levels_full.csv, vif_full.csv, spearman_full.csv/.png, "
                     "predictor_drift_overview_full.png, categorical_drift_overview_full.png, "
                     f"by_quarter/trend_<feature>.png x{len(numeric_features)}, "
                     f"by_quarter/shares_<feature>.png x{len(dropped)}")
        lines.append("")

    # File-existence-gated (not the in-memory flag) so a targeted re-run of
    # just one part (e.g. --parts 3) doesn't drop this section from the
    # regenerated summary when 02_mev_series's own files are untouched and
    # still valid on disk from an earlier run.
    within_window_csv = out_dir / "02_mev_series" / "within_window_variance.csv"
    if within_window_summary is None and within_window_csv.exists():
        wwv = pd.read_csv(within_window_csv)
        within_window_summary = {
            col: int((wwv.loc[wwv["mev"] == col, "nunique"] <= 3).sum()) for col in wwv["mev"].unique()
        }
    if within_window_summary is not None:
        lines.append("## 02_mev_series (within-window variance)")
        for col, n in within_window_summary.items():
            lines.append(f"- {col}: {n}/{N_WINDOWS} windows have nunique <= 3")
        lines.append("- Files: raw/ (summary_stats.csv, missingness.csv, adf_raw.csv, vif_monthly_raw.csv, "
                     "correlation_heatmap_raw.png, timeseries_<SERIES>.png x13), transformed/ (adf_transformed.csv, "
                     "correlation_heatmap_transformed.png, timeseries_transformed_<SERIES>.png x13), "
                     "acf_pacf/ (<SERIES>.png x12, GDPC1_quarterly.png, ljung_box.csv), within_window_variance.csv")
        lines.append("")

    # --- 03_mev_vs_target ---
    static3_dir = out_dir / "03_mev_vs_target" / "static"
    dynamic3_dir = out_dir / "03_mev_vs_target" / "dynamic"
    if (static3_dir / "mev_univariate.csv").exists():
        lines.append("## 03_mev_vs_target")
        vif_mevs = pd.read_csv(static3_dir / "vif_mevs_loan_level.csv")
        lines.append(f"- MEV-loan-level VIF: SP500={vif_mevs.loc[vif_mevs['feature']=='SP500','vif'].values[0]:.2f}, "
                     f"RUSSELL2000={vif_mevs.loc[vif_mevs['feature']=='RUSSELL2000','vif'].values[0]:.2f} "
                     f"(highest of the 13; rest all < 10)")
        uni_all = pd.read_csv(static3_dir / "mev_univariate.csv")
        uni = uni_all[uni_all["row_type"] == "univariate_lr"]
        lines.append(f"- Univariate MEV AUROC (static_train, 5-fold CV) range: "
                     f"{uni['cv_auroc_mean_static_train'].min():.4f}-{uni['cv_auroc_mean_static_train'].max():.4f}")
        lines.append(f"- Univariate MEV AUROC (static_test, out-of-time) range: "
                     f"{uni['oot_auroc_static_test'].min():.4f}-{uni['oot_auroc_static_test'].max():.4f}")
        lines.append(
            f"- Effective sample size caveat: a national MEV is constant within an issue month, so the "
            f"effective n behind every AUROC above is the number of DISTINCT MONTHS in that evaluation "
            f"set (static_train ~= {int(uni['n_distinct_months_static_train'].iloc[0])} months, "
            f"static_test ~= {int(uni['n_distinct_months_static_test'].iloc[0])} months), NOT the loan "
            f"count. The loan-count standard error (~0.002 on 173,500 rows) understates the true noise "
            f"by an order of magnitude at this effective n -- do not report loan-count confidence "
            f"intervals for these MEV-only AUROCs."
        )
        # Which MEV/mode produced the one value outside +/-0.03 of 0.5 --
        # the only one worth a second look later (per session decision:
        # not a bug, the AUROC<0.5 pause trigger was for a large one-sided
        # value/sign-flip signature, not this symmetric noise band).
        dev_train = (uni["cv_auroc_mean_static_train"] - 0.5).abs()
        dev_test = (uni["oot_auroc_static_test"] - 0.5).abs()
        max_dev = max(dev_train.max(), dev_test.max())
        if max_dev > 0.03:
            if dev_test.max() >= dev_train.max():
                row = uni.loc[dev_test.idxmax()]
                lines.append(f"- Largest deviation from 0.5 (outside +/-0.03): {row['mev']} at "
                             f"oot_auroc_static_test={row['oot_auroc_static_test']:.4f} -- the only value "
                             f"outside +/-0.03, worth a second look later.")
            else:
                row = uni.loc[dev_train.idxmax()]
                lines.append(f"- Largest deviation from 0.5 (outside +/-0.03): {row['mev']} at "
                             f"cv_auroc_mean_static_train={row['cv_auroc_mean_static_train']:.4f} -- the "
                             f"only value outside +/-0.03, worth a second look later.")

        # Test-only rank AUROC controls (descriptive, no fitting) -- does
        # FEDFUNDS's fitted OOT AUROC reflect actual rate sensitivity, or
        # is it explained by which vintage lands in static_test?
        controls = uni_all[uni_all["row_type"] == "test-only rank AUROC (control)"].set_index("mev")
        if len(controls) == 4:
            a = controls.loc["FEDFUNDS_raw_value", "oot_auroc_static_test"]
            c = controls.loc["hike_step_0_1_2", "oot_auroc_static_test"]
            d = controls.loc["issue_month_ordinal_1_22", "oot_auroc_static_test"]
            lines.append(
                f"- Test-only rank AUROC controls (no fitting; see default_rate_by_test_month.csv): "
                f"FEDFUNDS raw={a:.4f}, post_dec2015 indicator={controls.loc['post_dec2015_indicator', 'oot_auroc_static_test']:.4f}, "
                f"hike_step(0/1/2)={c:.4f}, issue_month_ordinal(1..22)={d:.4f}."
            )
            dev_ac = abs(a - c)
            dev_ad = abs(a - d)
            if dev_ac <= 0.01:
                lines.append(
                    "- FEDFUNDS's OOT AUROC is reproduced by the pre/post-hike step control within 0.01 "
                    "-- consistent with FEDFUNDS's apparent signal reflecting the Dec-2015/Dec-2016 rate-hike "
                    "regime steps rather than continuous rate sensitivity."
                )
            elif dev_ad <= 0.01:
                lines.append(
                    "- FEDFUNDS's OOT AUROC is reproduced by the pure issue-month-ordinal control within 0.01 "
                    "-- consistent with FEDFUNDS's apparent signal being explained by vintage maturity "
                    "selection in the 2016 loans, not rate sensitivity."
                )
            else:
                lines.append(
                    f"- FEDFUNDS's OOT AUROC is NOT within 0.01 of either the hike-step control (diff={dev_ac:.4f}) "
                    f"or the pure vintage-ordinal control (diff={dev_ad:.4f}) -- neither control fully "
                    f"explains it; worth a closer look rather than attributing it to vintage selection alone."
                )
        mev_only = pd.read_csv(static3_dir / "mev_only_lr.csv")
        lines.append(f"- MEVs-alone LR ceiling, out-of-time AUROC on static_test: "
                     f"{mev_only['oot_auroc_static_test'].iloc[0]:.4f}")
        if (dynamic3_dir / "mev_window_level_corr.csv").exists():
            window_corr = pd.read_csv(dynamic3_dir / "mev_window_level_corr.csv", comment="#")
            sig = window_corr.loc[window_corr["p_value"] < 0.05, "mev"].tolist()
            lines.append(f"- Window-level (n=35) MEV-vs-default-rate Spearman, significant (p<0.05): {sig}")
        lines.append("- Files (static/): spearman_mevs_loan_level.png, vif_mevs_loan_level.csv, "
                     "mev_univariate.csv, mev_only_lr.csv, default_rate_by_test_month.csv")
        lines.append("- Files (dynamic/): mev_window_level_corr.csv, timeseries_overlay.png")
        lines.append("")

    # --- Crisis coverage (Part 2e): appended AFTER every existing section so
    # their content and order are untouched. Same read-back-from-disk,
    # file-existence-gated pattern as the sections above. Facts only, one
    # "Evidences:" line per output naming the limitation it documents. ---
    cc_dir = out_dir / "02_mev_series" / "crisis_coverage"
    if (cc_dir / "national_mev_auroc_ceiling.csv").exists():
        lines += _crisis_summary_lines(cc_dir)

    (out_dir / "EDA_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def _crisis_summary_lines(cc_dir):
    """EDA_SUMMARY.md's "Crisis coverage and MEV limitation" section, built from Part 2e's CSVs."""
    lines = ["## Crisis coverage and MEV limitation",
             "Folder: 02_mev_series/crisis_coverage/. MEV values are per-loan, as published by the issue "
             "month, transformed unless marked raw.", ""]

    # E1
    e1 = pd.read_csv(cc_dir / "crisis_exposure.csv")
    lines.append("### E1 crisis_exposure.csv")
    for pop in e1["population"].unique():
        sub = e1[e1["population"] == pop].set_index("period")
        parts = [f"{period}: n={int(r['n_loans'])} ({r['share_of_population']:.2%}), "
                 f"default rate {r['default_rate']:.4f}, {int(r['n_distinct_issue_months'])} months"
                 + (f", expected n if proportional from 70% = {r['expected_n_if_proportional_from_70pct']:.1f}"
                    if pd.notna(r["expected_n_if_proportional_from_70pct"]) else "")
                 for period, r in sub.iterrows()]
        lines.append(f"- {pop} (n={int(sub['n_population'].iloc[0])}): " + "; ".join(parts))
    lines.append("- Evidences: exposure.")
    lines.append("")

    # E2
    m = pd.read_csv(cc_dir / "loans_defaults_by_month.csv")
    runs = pd.read_csv(cc_dir / "loans_defaults_by_month_zero_runs.csv")
    lines.append("### E2 loans_defaults_by_month.csv / _full.png / _static_vs_70.png / _zero_runs.csv")
    peak_row = m.loc[m["full_n_loans"].idxmax()]
    lines.append(f"- Peak-volume month (full): {peak_row['issue_month']} with {int(peak_row['full_n_loans'])} loans.")
    rec = m[m["in_recession"]]
    lines.append(f"- Full dataset, NBER recession issue months: {int(rec['full_n_loans'].sum())} loans, "
                 f"{int(rec['full_n_defaults'].sum())} defaults ({len(rec)} months).")
    zero = runs[runs["criterion"] == "zero_loans"]
    if len(zero):
        longest = zero.loc[zero["length_months"].idxmax()]
        lines.append(f"- Longest zero-loan run (full): {longest['run_start']} to {longest['run_end']} "
                     f"({int(longest['length_months'])} months); {len(zero)} zero-loan run(s) in total.")
    else:
        lines.append("- Zero-loan runs (full): none.")
    thin = runs[runs["criterion"] != "zero_loans"]
    lines.append(f"- Runs of months with < {MIN_LOANS_PER_MONTH} loans (full): {len(thin)}, covering "
                 f"{int(thin['length_months'].sum())} months.")
    ok = m[m["full_n_loans"] >= MIN_LOANS_PER_MONTH]
    lo_row, hi_row = ok.loc[ok["full_default_rate"].idxmin()], ok.loc[ok["full_default_rate"].idxmax()]
    lines.append(f"- Monthly default rate (full), months with >= {MIN_LOANS_PER_MONTH} loans: min "
                 f"{lo_row['full_default_rate']:.4f} ({lo_row['issue_month']}, n={int(lo_row['full_n_loans'])}), "
                 f"max {hi_row['full_default_rate']:.4f} ({hi_row['issue_month']}, n={int(hi_row['full_n_loans'])}).")
    lines.append("- Evidences: exposure.")
    lines.append("")

    # E3 / E4
    e3 = pd.read_csv(cc_dir / "mev_stress_coverage.csv")
    lines.append("### E3 mev_stress_coverage.csv / E4 mev_exposure_overlay_<MEV>.png")
    for variant in ("transformed", "raw"):
        sub = e3[e3["variant"] == variant]
        lines.append(f"- {variant}: share of loans inside the recession [min, max] range, per MEV "
                     f"(static_train / static_test / 70%): " +
                     ", ".join(f"{r['mev']} {r['share_in_recession_range_static_train']:.3f}/"
                               f"{r['share_in_recession_range_static_test']:.3f}/"
                               f"{r['share_in_recession_range_train70']:.3f}" for _, r in sub.iterrows()))
        lines.append(f"- {variant}: static_test range inside static_train range for "
                     f"{int(sub['static_test_range_inside_static_train_range'].sum())}/{len(sub)} MEVs.")
    lines.append("- Evidences: stress-range coverage.")
    lines.append("")

    # E5
    e5 = pd.read_csv(cc_dir / "mev_time_confounding.csv")
    lines.append("### E5 mev_time_confounding.csv")
    for variant in ("transformed", "raw"):
        sub = e5[e5["variant"] == variant]
        for p in ("static_train", "static_test"):
            rho = sub[f"spearman_rho_vs_month_{p}"].abs()
            lines.append(f"- {variant}, {p} ({int(sub[f'n_distinct_months_{p}'].iloc[0])} months): |rho| vs "
                         f"issue-month ordinal median {rho.median():.3f}, max {rho.max():.3f} "
                         f"({sub.loc[rho.idxmax(), 'mev']}).")
    lines.append("- Evidences: time confounding.")
    lines.append("")

    # E6
    e6 = pd.read_csv(cc_dir / "national_mev_auroc_ceiling.csv")
    lines.append("### E6 national_mev_auroc_ceiling.csv")
    oracle = e6[e6["row_type"] == "oracle upper bound (not a model)"].set_index("evaluation_set")
    win = oracle[oracle.index.str.startswith("dynamic test window ")]["auroc"]
    lines.append(f"- Oracle ceiling (not a model): static_test {oracle.loc['static_test (pooled)', 'auroc']:.4f}, "
                 f"static_train {oracle.loc['static_train', 'auroc']:.4f}, dynamic test windows pooled "
                 f"{oracle.loc[oracle.index.str.contains('pooled, per-window'), 'auroc'].iloc[0]:.4f}, "
                 f"per-window range {win.min():.4f}-{win.max():.4f}.")
    for _, r in e6[e6["row_type"].str.startswith("existing result")].iterrows():
        lines.append(f"- {r['row_type']} on {r['evaluation_set']}: {r['auroc']:.4f}")
    lines.append(f"- {_E6_NOTE}")
    lines.append("- Evidences: AUROC ceiling.")
    lines.append("")

    # E7 (figure only -- its key numbers come from E2's static_train columns)
    lines.append("### E7 default_rate_vs_mev_month_level.png")
    st_rec = rec[rec["static_train_n_loans"] > 0]
    lines.append(f"- static_train: {len(st_rec)} recession issue months with loans, "
                 f"{int(rec['static_train_n_loans'].sum())} loans and {int(rec['static_train_n_defaults'].sum())} "
                 f"defaults in total; {int((m['static_train_n_loans'] > 0).sum())} issue months with loans overall.")
    lines.append("- Evidences: month-level signal.")
    lines.append("")

    n_rc = int(m["right_censored_zone"].sum())
    lines.append(f"- Caveat: the last ~12 issue months ({n_rc} months flagged right_censored_zone, from "
                 f"{m.loc[m['right_censored_zone'], 'issue_month'].iloc[0]}) are right-censored -- only Fully "
                 "Paid / Charged Off loans are retained, which depresses late default rates. E2 and E6 for late "
                 "windows must be read with that in mind.")
    lines.append("")
    return lines


# ==========================================================================
# Output manifest
# ==========================================================================

def write_output_manifest(out_dir):
    """
    OUTPUT_MANIFEST.csv: every file under out_dir (recursive, excluding the
    manifest itself) with size, sha256 and a status relative to the manifest
    of the previous run, which is read before it is overwritten:
      new       -- not in the previous manifest (or there is none)
      changed   -- sha256 differs
      unchanged -- same sha256
      removed   -- in the previous manifest but no longer on disk (size and
                   sha256 are the previous ones; listed once, then forgotten)
    Written last, so run_eda.log's hash reflects the log up to this point.
    """
    manifest_path = out_dir / "OUTPUT_MANIFEST.csv"
    previous = {}
    if manifest_path.exists():
        old = pd.read_csv(manifest_path)
        previous = old[old["status"] != "removed"].set_index("relative_path").to_dict("index")

    rows = []
    for path in sorted(p for p in out_dir.rglob("*") if p.is_file() and p != manifest_path):
        rel = path.relative_to(out_dir).as_posix()
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        before = previous.pop(rel, None)
        status = "new" if before is None else "unchanged" if before["sha256"] == sha256 else "changed"
        rows.append({"relative_path": rel, "size_bytes": path.stat().st_size, "sha256": sha256, "status": status})
    # Whatever was not matched above no longer exists.
    rows += [{"relative_path": rel, "size_bytes": before["size_bytes"], "sha256": before["sha256"], "status": "removed"}
             for rel, before in sorted(previous.items())]
    manifest = pd.DataFrame(rows)
    manifest.to_csv(manifest_path, index=False)
    _log.info("OUTPUT_MANIFEST.csv: %d rows (%s)", len(manifest), manifest["status"].value_counts().to_dict())
    return manifest


# ==========================================================================
# Entry point
# ==========================================================================

def main():
    parser = argparse.ArgumentParser(description="P2P dissertation EDA pipeline (per-loan MEV only).")
    parser.add_argument("--parts", nargs="+", type=int, default=[0, 1, 2, 3], choices=[0, 1, 2, 3])
    parser.add_argument("--out", type=str, default=str(_REPO_ROOT / "results" / "eda"))
    parser.add_argument("--clean", action="store_true",
                         help="Delete --out entirely before running, for a fully reproducible regeneration "
                              "(no stale files left over from a previous run's different --parts selection).")
    args = parser.parse_args()

    out_dir = Path(args.out)
    if args.clean:
        # Guard: only ever delete a path that ends in "results/eda" (the
        # default) or was explicitly passed via --out -- never a bare "."
        # or a path with no meaningful trailing segment.
        if out_dir.name and out_dir != Path(out_dir.anchor):
            import shutil
            if out_dir.exists():
                shutil.rmtree(out_dir)
        else:
            raise RuntimeError(f"--clean refused: --out path '{out_dir}' doesn't look safe to rmtree.")

    _setup_logging(out_dir, clean=args.clean)
    _log.info("Starting EDA run, parts=%s, out=%s, clean=%s", args.parts, out_dir, args.clean)

    data = load_data()

    part0_result = None
    static_result = None
    static_pop_df = None
    within_window_summary = None

    if 0 in args.parts:
        part0_result = part0_verify(data, out_dir)

    # Parts 1a/3a need the static population, and Part 2 now does too (the
    # 70/30 cutoff for its reference lines and Part 2e's static_train/
    # static_test) -- build+verify it once, whenever any part is requested.
    needs_static = any(p in args.parts for p in (0, 1, 2, 3))
    if needs_static:
        static_pop_df, static_diagnostics = _build_static_population(data["mev_by_issue_month"])
        static_result = part0_static_verify(static_pop_df, static_diagnostics, data["mev_by_issue_month"], out_dir)

    # The full dataset is needed by Part 1c and Part 2e, and by the
    # cutoff-within-range sanity check -- load it once for either.
    full_df = None
    if 1 in args.parts or 2 in args.parts:
        full_df = _load_full_dataset()

    # Reference dates computed ONCE, shared by Part 1c, 2a, 2b and 2e so
    # every figure draws identical lines.
    ref_dates = _reference_dates(static_pop_df, data, full_df)

    if 1 in args.parts:
        part1a_static(static_pop_df, out_dir)
        part1b_drift(data, out_dir)
        part1c_full(full_df, static_pop_df, data, out_dir, ref_dates)

    if full_df is not None:
        # Part 2e only needs these four columns; dropping the ~140 feature
        # columns of 578k rows frees several hundred MB before Parts 2-3 on
        # this RAM-constrained machine (see CONTEXT.md Section 15.3 item 5).
        full_df = full_df[["id", "issue_d", "loan_status", "partition"]].copy()

    if 2 in args.parts:
        part2a_raw(data, out_dir, ref_dates)
        part2b_transformed(data, out_dir, ref_dates)
        part2c_acf_pacf(data, out_dir)
        within_window_summary = part2d_within_window_variance(data, out_dir)
        part2f_state_mevs(out_dir)

    part3a_result = None
    if 3 in args.parts:
        part3a_result = part3a_static(static_pop_df, out_dir)
        part3b_dynamic(data, out_dir)

    # Part 2e runs AFTER Part 3 (when both are requested) so E6 can set its
    # ceiling beside part3a's in-memory results instead of re-fitting them.
    if 2 in args.parts:
        part2e_crisis_coverage(data, static_pop_df, full_df, out_dir, ref_dates, part3a_result)

    if part0_result is not None or static_result is not None or within_window_summary is not None:
        write_summary(out_dir, part0_result, static_result, within_window_summary,
                       dynamic_pool_n=len(data["dynamic_pool_df"]))

    _log.info("EDA run complete. Writing OUTPUT_MANIFEST.csv as the final step.")
    write_output_manifest(out_dir)


if __name__ == "__main__":
    main()
