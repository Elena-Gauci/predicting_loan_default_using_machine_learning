"""
Run-configuration schema for the MLP extension experiments.

Why this file exists
--------------------
The original train_mlp.py is driven by hyperparameters.csv: one row per
(configuration, window), and the script loops over rows with run=True.
We keep that exact idea -- one CSV row = one window fit -- so every
experiment remains auditable as a plain table. This module:

  1. Defines the ORIGINAL columns (unchanged names/meaning) plus the NEW
     columns the extension needs (sampling_method, sampling_params, ...).
  2. Holds Bernard's confirmed baseline architecture (block 7 of the
     original hyperparameters.csv) as a single source of truth.
  3. Holds the Step 1 locked sampling parameters (see STEP1_SAMPLING_PARAMS
     for their provenance).
  4. Provides RunConfig, a dataclass that turns one CSV row into typed
     Python values, and build_run_table(), which writes a 35-row CSV for
     one (step, arm).
"""

import json
from dataclasses import dataclass, field, asdict
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Constants shared by every step
# ---------------------------------------------------------------------------

N_WINDOWS = 35          # 34 test windows of 5,000 loans + 1 of 3,500
TARGET_COL = "loan_status"

# The seven arms, in the order the summary table reports them.
ARMS = ["baseline", "RU", "RO", "SM", "SM_BL_1", "SM_BL_2", "class_weight"]

# Map "arm name" -> value stored in the sampling_method column. The baseline
# arm is stored as "none" (per the spec) so it reads naturally in the CSV.
ARM_TO_SAMPLING_METHOD = {arm: ("none" if arm == "baseline" else arm) for arm in ARMS}

# RQ3 steps (3pub, 4apub, 4aplacebo) run the six samplers LR and RF use, so the
# three models are compared on the same configurations (decided 2026-12-08).
# class_weight has no LR/RF equivalent and is reported separately.
ARMS_RQ3 = ["baseline", "RU", "RO", "SM", "SM_BL_1", "SM_BL_2"]

# ---------------------------------------------------------------------------
# Step registry
#
# Keys are what the drivers and summary script call a step. They are mixed
# int/str on purpose ("4a"/"4b" are two sibling arms of one step, not steps
# 4 and 5), so code must never do "step%d" formatting or sort the keys
# directly -- use STEP_ORDER for ordering and f-strings for names.
#
#   1  -- Bernard's fixed MLP + imbalance handling
#   2  -- Step 1 + Optuna-tuned architecture/sampling
#   3  -- Step 2 + NATIONAL MEV analogues (UNRATE, CSUSHPISA)
#   4a -- Step 2 + state MEVs ADDED ALONGSIDE the 50 addr_state dummies
#   4b -- Step 2 with the 50 addr_state dummies REPLACED by six continuous
#         state covariates (2 state MEVs + 4 demographic/political/religious)
#
# 3, 4a and 4b all build on Step 2, never on each other, so each one's
# AUROC delta against Step 2 has a single cause.
# ---------------------------------------------------------------------------

#   RQ3 steps (2026-12-08), same design as the dynamic LR/RF runs; all three build
#   on Step 2 and read the shared publication-timed tables of the repo:
#   3pub      -- Step 2 + the 13 national MEVs (H3.1)
#   4apub     -- Step 2 + the five state MEVs, dummies kept (H3.2)
#   4aplacebo -- as 4apub with the five values of another state (H3.2 placebo)
#   Steps 3, 4a (two variables, older timing) and 4b are kept for reproduction
#   only; the thesis reports 3pub, 4apub and 4aplacebo (4b dropped).

STEP_DIRS = {1: "step1_sampling", 2: "step2_optuna", 3: "step3_national_mev",
             "4a": "step4a_state_mev", "4b": "step4b_state_covariates",
             "3pub": "step3_national_mev_pub", "4apub": "step4a_state_mev_pub",
             "4aplacebo": "step4a_state_mev_placebo_pub"}
RQ3_STEPS = ["3pub", "4apub", "4aplacebo"]
STEP_ORDER = list(STEP_DIRS)          # dict order = the order the story is told

# ---------------------------------------------------------------------------
# Rerun tags (added 2026-12-09, CONTEXT.md Section 21).
#
# A tag is a NAMED rerun that must never touch the October results. Without
# --tag a driver behaves exactly as before (out-root mlp_experiments/, study
# names step<k>_<arm>, batch sizes [1, 32, 64, 128]) so the October steps
# still reproduce. With --tag <name> the driver:
#   * writes everything (results, Optuna SQLite DBs, logs, summary) under
#     mlp_experiments_<name>/ -- a different out-root, never mlp_experiments/;
#   * names each Optuna study step<k>_<name>_<arm>;
#   * uses the tag's Optuna batch-size list (Step 1 has no search: it keeps
#     Bernard's fixed batch size 32, so for Step 1 the tag changes only the
#     folders and the manifest).
# Architectures, ranges, samplers, windows, seeds and early stopping are NOT
# part of a tag and stay identical to October.
#
# OCTOBER_BATCH_SIZES is a frozen copy of what the October studies searched
# (every *_optuna_best_params.json under mlp_experiments/ records
# batch_size_choices [1, 32, 64, 128]); model.SEARCH_SPACE must keep it, and
# experiments/tests/test_mlp_rerun_config.py checks that it does.
# ---------------------------------------------------------------------------
OCTOBER_OUT_ROOT_NAME = "mlp_experiments"
OCTOBER_BATCH_SIZES = [1, 32, 64, 128]

RERUN_TAGS = {
    # gpu2026: Step 1, Step 2 and the three RQ3 steps rerun on one GCP VM
    # (VM_RUN_MLP.md). The name is historical: planned for a T4 GPU, run on the
    # CPU VM mlp-cpu (c2d-standard-16) because GPUs were out of stock. Batch size 1 is dropped for
    # computational cost only (~32x the weight updates per epoch of batch
    # 32); the rest of the October list is kept unchanged.
    "gpu2026": {
        "batch_sizes": [b for b in OCTOBER_BATCH_SIZES if b != 1],   # [32, 64, 128]
        "description": "GCP c2d-standard-16 CPU rerun (planned for a T4; GPUs out of stock), TF 2.21.0, batch size 1 excluded",
    },
}

# The steps a tag may be applied to (decided 2026-12-09). The old steps
# 3 / 4a / 4b are kept for reproduction only and are never rerun under a tag.
TAG_STEPS = [1, 2, "3pub", "4apub", "4aplacebo"]


def tag_out_root_name(tag):
    """Folder name of a tag's out-root, e.g. 'mlp_experiments_gpu2026'."""
    if tag not in RERUN_TAGS:
        raise ValueError(f"Unknown rerun tag {tag!r}; expected one of {sorted(RERUN_TAGS)}")
    return f"{OCTOBER_OUT_ROOT_NAME}_{tag}"


def study_name_for(step, arm, tag=None, smoke=False):
    """
    Optuna study name. Untagged = the October names (step<k>_<arm>, with
    '_smoke' after the step for smoke tests); tagged = step<k>_<tag>_<arm>.
    f-strings, not '%d': step may be '4a' / '3pub'.
    """
    prefix = f"step{step}" + (f"_{tag}" if tag else "") + ("_smoke" if smoke else "")
    return f"{prefix}_{arm}"


# Which feature set each step trains on (see MEV_MERGE_REGISTRY below).
STEP_FEATURE_SET = {1: "base", 2: "base", 3: "national_mev",
                    "4a": "state_mev", "4b": "state_covariates",
                    "3pub": "national_mev_pub", "4apub": "state_mev_pub",
                    "4aplacebo": "state_mev_placebo_pub"}

# Steps that run an Optuna study (everything except Step 1).
OPTUNA_STEPS = [s for s in STEP_ORDER if s != 1]

# ---------------------------------------------------------------------------
# Feature-set registry: the ORDERED list of transformations data.py applies
# to each unscaled split before scaling. Stored as function NAMES (resolved
# in data.apply_feature_set) so this module stays import-free of data.py
# and cannot create a circular import.
#
# ORDER MATTERS for "state_covariates": both state merges rebuild each
# loan's state from the addr_state_XX dummies (all-zero row = WY), so the
# dummies must still be present when they run. drop_state_dummies is
# therefore applied LAST, after the six covariates have been attached --
# the end result is exactly "dummies replaced by covariates".
# ---------------------------------------------------------------------------

MEV_MERGE_REGISTRY = {
    "base": [],
    "national_mev": ["merge_national_mevs"],
    "state_mev": ["merge_state_mevs"],
    "state_covariates": ["merge_state_mevs", "merge_demographic_covariates",
                         "drop_state_dummies"],
    # RQ3 (2026-12-08): shared publication-timed tables (see data.py)
    "national_mev_pub": ["merge_national_mevs_pub"],
    "state_mev_pub": ["merge_state_mevs_pub"],
    "state_mev_placebo_pub": ["merge_state_mevs_placebo_pub"],
}
FEATURE_SETS = list(MEV_MERGE_REGISTRY)

# Precomputed input tables each feature set needs under --mev-inputs-dir
# (all built offline by the prepare_*_inputs.py scripts, so the GPU machine
# never needs network access). Every non-base set also needs issue_d/.
FEATURE_SET_INPUT_FILES = {
    "base": [],
    "national_mev": ["national_mev_by_issue_month.csv"],
    "state_mev": ["state_mev_by_issue_month.csv"],
    "state_covariates": ["state_mev_by_issue_month.csv",
                         "state_covariates_by_issue_month.csv"],
    # copies of the repo's shared tables, made by prepare_shared_mev_inputs.py
    "national_mev_pub": ["national_mev_pub_by_issue_month.csv"],
    "state_mev_pub": ["state_mev_pub_by_issue_month.csv"],
    "state_mev_placebo_pub": ["state_mev_pub_by_issue_month.csv"],
}


def uses_state_mevs(feature_set):
    """True if this feature set includes the two state-level MEV columns."""
    return any(n.startswith("merge_state_mevs") for n in MEV_MERGE_REGISTRY[feature_set])


# Seed used for imbalanced-learn samplers. Bernard's original LR/RF sampling
# scripts all use random_state=1 for the sampler (e.g.
# RandomUnderSampler(random_state=1)); we keep that value.
SAMPLER_RANDOM_STATE = 1

# ---------------------------------------------------------------------------
# Bernard's confirmed baseline architecture (block 7, model_no 245-279 of
# the original hyperparameters.csv). Concatenated AUROC of that block,
# recomputed from its saved predictions: 0.7374 (Bernard Table 4.12: 0.74).
# ---------------------------------------------------------------------------

BERNARD_BASELINE = {
    "scaled": True,
    "val_random": False,
    "remove_features": False,
    "epochs": 300,
    "batch_size": 32,
    "dropout_1": 0.5,
    "dropout_2": 0.5,
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "loss": "binary_crossentropy",
    "layer_1": 120,
    "layer_2": 60,
    "activation_function_1": "leaky relu 0.1",
    "activation_function_2": "leaky relu 0.1",
    "output_activation_function": "sigmoid",
    # "AUC accuracy" = the else-branch of the original create_model(): compile
    # with both an AUC metric and keras' Accuracy metric. Kept verbatim.
    "model_metric": "AUC accuracy",
}

# EarlyStopping settings from the original script -- deliberately NOT a CSV
# column, because they are fixed across every step (changing them would
# break comparability with Bernard's Table 4.12).
EARLY_STOPPING_PATIENCE = 20
EARLY_STOPPING_MONITOR = "val_loss"

# Decision threshold used by the original script for every label-based
# metric. The extended metrics also report a tuned threshold alongside it.
PRED_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Step 1 locked sampling parameters -- decision A(i), agreed after Part 0.
#
# Provenance: Bernard never fixed these. His dynamic LR/RF scripts
# (sampling_p2p_*_way_forward.py) grid-searched them per window inside
# GridSearchCV over sampling_strategy in {0.8, 0.9, 1.0} (and
# k_neighbors in {1, 3, 5, 7} for the SMOTE family). We take the MODAL
# winning value across all 70 (35 windows x {LR, RF}) grid-search winners
# recorded in LR_RF_classification_scripts/classification_scripts/dynamic/
# results/{baseline,ensemble}_*.csv. Pooled counts (out of 70):
#
#   RU      sampling_strategy 0.8: 49, 0.9: 11, 1.0: 10
#   RO      sampling_strategy 0.8: 29, 0.9: 14, 1.0: 27   (narrow mode)
#   SM      sampling_strategy 0.8: 43, 0.9:  6, 1.0: 21 ; k 7: 24, 5: 17, 1: 16, 3: 13
#   SM_BL_1 sampling_strategy 0.8: 42, 0.9:  6, 1.0: 22 ; k 3: 23, 7: 17, 5: 16, 1: 14
#   SM_BL_2 sampling_strategy 0.8: 34, 0.9: 10, 1.0: 26 ; k 7: 22, 3: 18, 5: 16, 1: 14
#
# For the class_weight arm, Step 1 uses the plain sklearn 'balanced' weights
# recomputed per window (multiplier 1.0 = no extra scaling).
#
# sampling_strategy semantics (imbalanced-learn): desired ratio
# N_minority / N_majority AFTER resampling. 0.8 therefore means "resample
# until defaults are 80% as numerous as non-defaults".
# ---------------------------------------------------------------------------

STEP1_SAMPLING_PARAMS = {
    "baseline": {},
    "RU": {"sampling_strategy": 0.8},
    "RO": {"sampling_strategy": 0.8},
    "SM": {"sampling_strategy": 0.8, "k_neighbors": 7},
    "SM_BL_1": {"sampling_strategy": 0.8, "k_neighbors": 3},
    "SM_BL_2": {"sampling_strategy": 0.8, "k_neighbors": 7},
    "class_weight": {"positive_class_multiplier": 1.0},
}

# Base seed for TensorFlow/NumPy/Python RNGs. DEVIATION from train_mlp.py,
# which set no seed at all: we seed each window fit (seed + window index) so
# a rerun is as reproducible as the hardware allows (GPU kernels can still
# be non-deterministic). 935 is the value this repo already uses for the
# dynamic RF runs (config.py in LR_RF_classification_scripts).
DEFAULT_SEED = 935

# ---------------------------------------------------------------------------
# CSV schema
# ---------------------------------------------------------------------------

# Columns copied verbatim from the original hyperparameters.csv (inputs only;
# the original result columns are appended by train.py after each fit).
ORIGINAL_INPUT_COLUMNS = [
    "model_no", "run", "train_data", "validation_data", "test_data",
    "remove_features", "scaled", "val_random", "epochs", "batch_size",
    "dropout_1", "dropout_2", "optimizer", "learning_rate", "loss",
    "layer_1", "layer_2", "activation_function_1", "activation_function_2",
    "output_activation_function", "model_metric",
]

# NEW columns introduced by this extension.
NEW_INPUT_COLUMNS = [
    "window",              # 0..34 -- explicit, rather than parsed from file names
    "arm",                 # baseline / RU / ... / class_weight
    "sampling_method",     # none / RU / RO / SM / SM_BL_1 / SM_BL_2 / class_weight
    "sampling_params",     # JSON string, e.g. {"sampling_strategy": 0.8, "k_neighbors": 7}
    "include_state_mev",   # bool -- True in Steps 4a and 4b (the two state-MEV columns)
    "feature_set",         # base / national_mev / state_mev / state_covariates
    "tuned_by_optuna",     # bool -- True in every step except Step 1
    "optuna_study_name",   # "" in Step 1
    "seed",                # per-window seed (see DEFAULT_SEED)
]

INPUT_COLUMNS = ORIGINAL_INPUT_COLUMNS + NEW_INPUT_COLUMNS


def _to_bool(value) -> bool:
    """
    CSV round-trips turn booleans into strings ('True'/'FALSE') or numpy
    bools. The original script had a bug from exactly this (`is True` on a
    numpy bool) -- so we normalise explicitly instead of trusting bool().
    """
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


@dataclass
class RunConfig:
    """One row of the run table = one window fit, with typed fields."""

    model_no: int
    window: int
    arm: str
    train_data: str
    validation_data: str
    test_data: str
    remove_features: bool
    scaled: bool
    val_random: bool
    epochs: int
    batch_size: int
    dropout_1: float
    dropout_2: float
    optimizer: str
    learning_rate: float
    loss: str
    layer_1: int
    layer_2: int
    activation_function_1: str
    activation_function_2: str
    output_activation_function: str
    model_metric: str
    sampling_method: str
    sampling_params: dict = field(default_factory=dict)
    include_state_mev: bool = False
    feature_set: str = "base"
    tuned_by_optuna: bool = False
    optuna_study_name: str = ""
    seed: Optional[int] = None
    run: bool = True

    @classmethod
    def from_row(cls, row) -> "RunConfig":
        """Build a RunConfig from a pandas Series (one CSV row)."""
        params = row.get("sampling_params", "{}")
        # Empty cells come back from pandas as NaN (a float), not "".
        if not isinstance(params, str) or params.strip() == "":
            params = "{}"
        study = row.get("optuna_study_name", "")
        seed = row.get("seed", None)
        include_state_mev = _to_bool(row.get("include_state_mev", False))
        # feature_set is new; a table written before it existed can only
        # have been base (Steps 1/2) or the old state-MEV Step 3.
        feature_set = row.get("feature_set", None)
        if not isinstance(feature_set, str) or not feature_set.strip():
            feature_set = "state_mev" if include_state_mev else "base"
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature_set {feature_set!r}; expected one of {FEATURE_SETS}")
        return cls(
            model_no=int(row["model_no"]),
            window=int(row["window"]),
            arm=str(row["arm"]),
            train_data=str(row["train_data"]),
            validation_data=str(row["validation_data"]),
            test_data=str(row["test_data"]),
            remove_features=_to_bool(row["remove_features"]),
            scaled=_to_bool(row["scaled"]),
            val_random=_to_bool(row["val_random"]),
            epochs=int(row["epochs"]),
            batch_size=int(row["batch_size"]),
            dropout_1=float(row["dropout_1"]),
            dropout_2=float(row["dropout_2"]),
            optimizer=str(row["optimizer"]),
            learning_rate=float(row["learning_rate"]),
            loss=str(row["loss"]),
            layer_1=int(row["layer_1"]),
            layer_2=int(row["layer_2"]),
            activation_function_1=str(row["activation_function_1"]),
            activation_function_2=str(row["activation_function_2"]),
            output_activation_function=str(row["output_activation_function"]),
            model_metric=str(row["model_metric"]),
            sampling_method=str(row["sampling_method"]),
            sampling_params=json.loads(params),
            include_state_mev=include_state_mev,
            feature_set=feature_set,
            tuned_by_optuna=_to_bool(row.get("tuned_by_optuna", False)),
            optuna_study_name="" if not isinstance(study, str) else study,
            seed=None if seed is None or pd.isna(seed) else int(seed),
            run=_to_bool(row.get("run", True)),
        )

    def architecture(self) -> dict:
        """The subset of fields build_model() needs, as a plain dict."""
        return {
            "layer_1": self.layer_1,
            "layer_2": self.layer_2,
            "dropout_1": self.dropout_1,
            "dropout_2": self.dropout_2,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "activation_function_1": self.activation_function_1,
            "activation_function_2": self.activation_function_2,
            "output_activation_function": self.output_activation_function,
            "optimizer": self.optimizer,
            "loss": self.loss,
            "model_metric": self.model_metric,
        }


def build_run_table(arm, architecture=None, sampling_params=None,
                    feature_set="base", tuned_by_optuna=False,
                    optuna_study_name="", windows=None, seed=DEFAULT_SEED):
    """
    Build the run table (one row per window) for a single (step, arm).

    architecture    -- dict overriding BERNARD_BASELINE keys (Steps 2-4b
                       pass Optuna's winning layer/dropout/lr/batch values;
                       Step 1 passes None = Bernard's values unchanged).
    sampling_params -- dict stored as JSON in the sampling_params column.
                       Defaults to the Step 1 locked values for that arm.
    feature_set     -- key of MEV_MERGE_REGISTRY (see STEP_FEATURE_SET).
                       include_state_mev is DERIVED from it rather than
                       passed separately, so the two can never disagree.
    windows         -- iterable of window indices (default: all 35).

    Same hyperparameters for every window by design: Optuna is run ONCE
    (on window 0) and its winner is applied unchanged to all 35 windows.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set {feature_set!r}; expected one of {FEATURE_SETS}")
    include_state_mev = uses_state_mevs(feature_set)
    hp = dict(BERNARD_BASELINE)
    if architecture:
        unknown = set(architecture) - set(hp)
        if unknown:
            raise ValueError(f"Unknown architecture keys: {sorted(unknown)}")
        hp.update(architecture)
    if sampling_params is None:
        sampling_params = STEP1_SAMPLING_PARAMS[arm]
    windows = range(N_WINDOWS) if windows is None else windows

    rows = []
    for w in windows:
        row = {
            "model_no": w,
            "run": True,
            "train_data": f"train_{w}",
            "validation_data": f"validation_{w}",
            "test_data": f"test_{w}",
            **hp,
            "window": w,
            "arm": arm,
            "sampling_method": ARM_TO_SAMPLING_METHOD[arm],
            "sampling_params": json.dumps(sampling_params, sort_keys=True),
            "include_state_mev": include_state_mev,
            "feature_set": feature_set,
            "tuned_by_optuna": tuned_by_optuna,
            "optuna_study_name": optuna_study_name,
            "seed": None if seed is None else seed + w,
        }
        rows.append(row)
    return pd.DataFrame(rows, columns=INPUT_COLUMNS)


def load_run_table(path):
    """Read a run table CSV and return (DataFrame, list[RunConfig])."""
    df = pd.read_csv(path)
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return df, [RunConfig.from_row(r) for _, r in df.iterrows()]


def run_config_as_dict(cfg: RunConfig) -> dict:
    """Serialisable view of a RunConfig (sampling_params kept as JSON)."""
    d = asdict(cfg)
    d["sampling_params"] = json.dumps(cfg.sampling_params, sort_keys=True)
    return d
