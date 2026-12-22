"""
Single entry point replacing the ~22 near-duplicate lr_*.py / rf_*.py /
sampling_p2p_*_way_forward.py scripts under static/ and dynamic/.

run_experiment(classifier_name, sampler_name, mode, use_mev) reproduces
exactly what the corresponding original script did:
  - static:  ONE GridSearchCV fit on the single static training set,
             evaluated on all 35 test windows (matches lr_*.py / rf_*.py).
  - dynamic: 35 independent GridSearchCV fits, one per window, each
             evaluated only on its own paired test window (matches
             sampling_p2p_*_way_forward.py / *_all_way_forward.py).

Grids, random_state seeding, .fit(X.values) vs .fit(X) -- all copied
verbatim per mode from config.py (see config.py docstring for the one
deliberate fix: static RF max_features="auto" removed).

use_mev=True reads from {mode}/data_mev/ (written by merge_mevs.py)
instead of {mode}/data/, and appends "_mev" to model/prediction filenames
so a with/without-MEV comparison never collides on disk. No modelling
code differs between the two -- only the input directory.

--mizzi-smote (optional, off by default; 2026-12-18) is for the dynamic SMOTE-family runs only. It
  - passes plain arrays to the sampler. With a pandas DataFrame, imbalanced-learn 0.11 casts the
    synthetic values of integer columns back to integers (0.6 -> 0); Mizzi's older version did not;
  - for plain SMOTE, also searches k_neighbors 1, 3, 5, 7 (Mizzi's Table 4.10).
Outputs get the tag "_mzsmote" (e.g. "SM_mzsmote_mev_per_loan_pub"), so they never overwrite the
runs reported in the thesis, which were made WITHOUT this option. See experiments/smote_input_check/.
"""

import argparse
import importlib.util
import os
import pickle
from pathlib import Path

import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from config import CLASSIFIERS, SAMPLERS
from non_feature_cols import drop_non_feature_cols as _drop_non_feature_cols

_SCRIPT_DIR = Path(__file__).resolve().parent
_MODE_DIRS = {"static": _SCRIPT_DIR / "static", "dynamic": _SCRIPT_DIR / "dynamic"}
_IMBALANCE_CACHE = {}

# issue_d/id are non-feature columns kept on some data variants for EDA
# (see dissertation/scripts/mev_issue_d_recovery/06_merge_mevs_per_loan.py's
# 2026-09-06 change) -- LoadData.splitDataFromClass() only drops the class
# column, so these must be stripped from X explicitly before fitting.
# Shared with classifyCrossValidation.py's test-side X via non_feature_cols.py
# so the exclusion list and drop logic aren't duplicated.


# classifyCrossValidation.py hardcodes its output paths (predictions/,
# confusion_matrix/, and the plot PNGs it writes into results/). Bernard's
# original scripts and this refactor use the exact same clf_label/technique
# naming, so writing there directly would silently overwrite the raw
# per-window CSVs underlying the logged Table 3.7 / 4.11 numbers (this
# already happened once this session, before this redirect existed --
# affected files were moved to the *_refactar folders and need
# re-generating from the untouched original scripts). Redirect every write
# this module makes to a parallel "<folder>_refactar" tree instead, by
# patching the loaded source text -- NOT the file on disk -- before exec.
_REFACTAR_PATH_PATCHES = [
    ("'./predictions/'", "'./predictions_refactar/'"),
    ("'./confusion_matrix/'", "'./confusion_matrix_refactar/'"),
    ("'./results/'", "'./results_refactar/'"),
]


def _load_imbalance(mode):
    """Import that mode's own imbalance.CsvUtils / classifyCrossValidation.

    classifyCrossValidation.py opens a log file under ./results/ relative
    to the cwd *at import time*, so we chdir into the mode's folder before
    importing it -- exactly as running the original scripts from inside
    static/ or dynamic/ would. Each mode is imported under a unique module
    name so static's and dynamic's same-named classes never collide in
    sys.modules within one process.
    """
    if mode in _IMBALANCE_CACHE:
        return _IMBALANCE_CACHE[mode]

    mode_dir = _MODE_DIRS[mode]
    for sub in ("predictions_refactar", "confusion_matrix_refactar", "results_refactar", "models_refactar"):
        (mode_dir / sub).mkdir(exist_ok=True)

    prev_cwd = os.getcwd()
    os.chdir(mode_dir)
    try:
        csvutils_spec = importlib.util.spec_from_file_location(
            f"_imbalance_{mode}_CsvUtils", mode_dir / "imbalance" / "CsvUtils.py"
        )
        csvutils = importlib.util.module_from_spec(csvutils_spec)
        csvutils_spec.loader.exec_module(csvutils)

        ccv_path = mode_dir / "imbalance" / "classifyCrossValidation.py"
        source = ccv_path.read_text()
        for old, new in _REFACTAR_PATH_PATCHES:
            source = source.replace(old, new)

        ccv_spec = importlib.util.spec_from_file_location(
            f"_imbalance_{mode}_classifyCrossValidation", ccv_path
        )
        ccv = importlib.util.module_from_spec(ccv_spec)
        exec(compile(source, str(ccv_path), "exec"), ccv.__dict__)
    finally:
        os.chdir(prev_cwd)

    _IMBALANCE_CACHE[mode] = (csvutils.LoadData, ccv.ClassifyCV)
    return _IMBALANCE_CACHE[mode]


# Samplers that create new values; the only ones --mizzi-smote applies to.
SMOTE_FAMILY = ("SM", "SM_BL_1", "SM_BL_2")
MIZZI_SMOTE_TAG = "_mzsmote"


def _build_pipeline_and_grid(classifier_name, sampler_name, mode, mizzi_smote=False):
    clf_cfg = CLASSIFIERS[classifier_name]
    sampler_cfg = SAMPLERS[sampler_name]

    technique = sampler_cfg["technique"]() if sampler_cfg["technique"] else None
    clf = clf_cfg["estimator"]()
    pipeline = (
        Pipeline([("clf", clf)])
        if technique is None
        else Pipeline([("smt", technique), ("clf", clf)])
    )
    param_grid = {**sampler_cfg["param_grid"], **clf_cfg["param_grid"][mode]}
    if mizzi_smote and sampler_name == "SM":
        param_grid["smt__k_neighbors"] = [1, 3, 5, 7]   # already in the grids of SM_BL_1 and SM_BL_2
    return pipeline, param_grid


def _run_static(LoadData, ClassifyCV, classifier_name, sampler_name, mode, data_rel, n_jobs, suffix):
    info = pd.read_csv(f"./{data_rel}/train_sets.csv")
    test_sets = pd.read_csv(f"./{data_rel}/test_sets.csv")["test_names"].tolist()
    classe = "loan_status"

    all_results = []
    for _, row in info.iterrows():
        train_set = f"./{data_rel}/" + row["train_names"] + ".csv"

        a = LoadData(train_set, classe)
        X_train, y_train = a.splitDataFromClass()
        X_train = _drop_non_feature_cols(X_train)

        pipeline, param_grid = _build_pipeline_and_grid(classifier_name, sampler_name, mode)
        grid_search = GridSearchCV(pipeline, param_grid=[param_grid], n_jobs=n_jobs, scoring="roc_auc")
        print(f"\n\nGrid search of {classifier_name} {sampler_name} using {train_set}\n\n")
        grid_search.fit(X_train, y_train)
        print(grid_search.best_params_)

        classifier = pipeline.set_params(**grid_search.best_params_)

        model_stub = f"./models_refactar/best_{row['train_names']}_{classifier_name}_{sampler_name}{suffix}"
        with open(model_stub + "_non_trained.pkl", "wb") as fid:
            pickle.dump(classifier, fid)

        classifier.fit(X_train.values, y_train.values)
        with open(model_stub + "_trained.pkl", "wb") as fid:
            pickle.dump(classifier, fid)

        for test_set_name in test_sets:
            print(f"\n\nWill classify using {classifier_name} {sampler_name} on {test_set_name}\n\n")
            m = ClassifyCV(
                foldslist=None,
                dataset=f"./{data_rel}/{test_set_name}.csv",
                clf=classifier,
                clf_label=classifier_name,
                trainingSet=train_set.split("/")[-1].split(".")[0] + " " + f"./{data_rel}/{test_set_name}.csv",
                classe=classe,
                resamplingtechnique=None,
                techiqueLabel=sampler_name + suffix,
                tosql=False,
                verbose=True,
            )
            m.classify()
            stats = m.showStats()
            stats["train_set"] = [train_set] * len(stats.index)
            stats["params"] = [grid_search.best_params_]
            all_results.append(stats)

    df_final = pd.concat(all_results, ignore_index=True)
    df_final.to_csv(f"./results_refactar/{classifier_name}_{sampler_name}{suffix}_static.csv", index=False)
    return df_final


def _run_dynamic(LoadData, ClassifyCV, classifier_name, sampler_name, mode, data_rel, n_jobs, suffix, start_window=0,
                 mizzi_smote=False):
    index_file = "info.csv" if sampler_name == "baseline" else "sampling_info.csv"
    info = pd.read_csv(f"./{data_rel}/{index_file}")
    classe = "loan_status"

    if start_window:
        info = info.iloc[start_window:]

    all_results = []
    for index, row in info.iterrows():
        train_set = f"./{data_rel}/" + row["train_names"] + ".csv"
        test_set = f"./{data_rel}/" + row["test_names"] + ".csv"

        print(f"[RUN] {classifier_name} {sampler_name}{suffix} window {index}")

        a = LoadData(train_set, classe)
        X_train, y_train = a.splitDataFromClass()
        X_train = _drop_non_feature_cols(X_train)
        if mizzi_smote:
            X_train = X_train.to_numpy()   # plain array: SMOTE values keep their decimals

        pipeline, param_grid = _build_pipeline_and_grid(classifier_name, sampler_name, mode, mizzi_smote)
        grid_search = GridSearchCV(pipeline, param_grid=[param_grid], n_jobs=n_jobs, scoring="roc_auc")
        print(f"\n\nGrid search of {classifier_name} {sampler_name} using {train_set}\n\n")
        grid_search.fit(X_train, y_train)
        print(grid_search.best_estimator_)

        classifier = pipeline.set_params(**grid_search.best_params_)

        print(f"\n\nFitting {classifier_name} {sampler_name} on {train_set}\n\n")
        classifier.fit(X_train, y_train)

        model_name = f"./models_refactar/best_{row['train_names']}_{classifier_name}_{sampler_name}{suffix}_trained.pkl"
        with open(model_name, "wb") as fid:
            pickle.dump(classifier, fid)

        print(f"\n\nWill classify using {classifier_name} {sampler_name} on {test_set}\n\n")
        m = ClassifyCV(
            foldslist=None,
            dataset=test_set,
            clf=classifier,
            clf_label=classifier_name,
            trainingSet=train_set.split("/")[-1].split(".")[0] + " " + test_set,
            classe=classe,
            resamplingtechnique=None,
            techiqueLabel=sampler_name + suffix,
            tosql=False,
            verbose=True,
        )
        m.classify()
        stats = m.showStats()
        stats["train_set"] = [train_set] * len(stats.index)
        stats["params"] = [grid_search.best_params_]
        all_results.append(stats)

    resume_tag = f"_from_window{start_window}" if start_window else ""
    df_final = pd.concat(all_results, ignore_index=True)
    df_final.to_csv(f"./results_refactar/{classifier_name}_{sampler_name}{suffix}_dynamic{resume_tag}.csv", index=False)
    return df_final


_MEV_VARIANTS = {
    # folder name (under mode_dir) -> filename suffix, so a with/without and
    # a per-loan-vs-window-blend comparison never collide on disk.
    "data_mev": "_mev",
    # Per-loan MEV merge (dissertation/scripts/mev_issue_d_recovery/06_merge_mevs_per_loan.py),
    # using recovered per-loan issue_d instead of merge_mevs.py's window-level
    # loan-count-weighted blend. Copied into dynamic/data_mev_per_loan/ --
    # source of truth is dissertation/data/mev_issue_d_recovery/data_mev_per_loan/.
    "data_mev_per_loan": "_mev_per_loan",
    # Publication-timed per-loan national MEVs (2026-12-08): each national MEV is taken from
    # the latest period published by the issue month (CSUSHPISA M-2, GDPC1 latest published
    # quarter, the others M-1). Written by 06_merge_mevs_per_loan.py. Replaces the two variants
    # above in the thesis (H3.1). The window-blended merge is superseded (2026-12-08) and has no
    # publication-timed variant.
    "data_mev_per_loan_pub": "_mev_per_loan_pub",
    # State MEVs (H3.2/H3.3, 2026-12-08): Mizzi's features + the five state MEVs, no national MEVs;
    # and the placebo (the five values of another state, one permutation per issue month, seed 935).
    # Written by dissertation/scripts/state_mev/build_state_mev_windows.py --copy.
    "data_state_mev_pub": "_state_mev_pub",
    "data_state_mev_placebo_pub": "_state_mev_placebo_pub",
}


def run_experiment(classifier_name, sampler_name, mode="static", use_mev=False, mev_variant="data_mev", n_jobs=4, start_window=0,
                   mizzi_smote=False):
    if mode not in _MODE_DIRS:
        raise ValueError(f"mode must be 'static' or 'dynamic', got {mode!r}")
    if classifier_name not in CLASSIFIERS:
        raise ValueError(f"Unknown classifier: {classifier_name!r}. Choices: {list(CLASSIFIERS)}")
    if sampler_name not in SAMPLERS:
        raise ValueError(f"Unknown sampler: {sampler_name!r}. Choices: {list(SAMPLERS)}")
    if use_mev and mev_variant not in _MEV_VARIANTS:
        raise ValueError(f"Unknown mev_variant: {mev_variant!r}. Choices: {list(_MEV_VARIANTS)}")

    if mizzi_smote and (mode != "dynamic" or sampler_name not in SMOTE_FAMILY):
        raise ValueError("--mizzi-smote is for --mode dynamic with SM, SM_BL_1 or SM_BL_2 only")

    mode_dir = _MODE_DIRS[mode]
    data_rel = mev_variant if use_mev else "data"
    suffix = _MEV_VARIANTS[mev_variant] if use_mev else ""
    if mizzi_smote:
        suffix = MIZZI_SMOTE_TAG + suffix   # separate output files

    if use_mev and not (mode_dir / data_rel).exists():
        raise FileNotFoundError(
            f"{mode_dir / data_rel} does not exist -- build it first (06_merge_mevs_per_loan.py for "
            f"data_mev_per_loan_pub, build_state_mev_windows.py --copy for the state variants)"
        )

    LoadData, ClassifyCV = _load_imbalance(mode)

    prev_cwd = os.getcwd()
    os.chdir(mode_dir)
    try:
        if mode == "static":
            return _run_static(LoadData, ClassifyCV, classifier_name, sampler_name, mode, data_rel, n_jobs, suffix)
        else:
            return _run_dynamic(LoadData, ClassifyCV, classifier_name, sampler_name, mode, data_rel, n_jobs, suffix,
                                start_window=start_window, mizzi_smote=mizzi_smote)
    finally:
        os.chdir(prev_cwd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one LR/RF replication config.")
    parser.add_argument("classifier", choices=list(CLASSIFIERS))
    parser.add_argument("sampler", choices=list(SAMPLERS))
    parser.add_argument("--mode", choices=["static", "dynamic"], default="static")
    parser.add_argument("--use-mev", action="store_true")
    parser.add_argument("--mev-variant", choices=list(_MEV_VARIANTS), default="data_mev")
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--start-window", type=int, default=0,
                         help="Dynamic mode only: skip windows before this index (resume after a crash)")
    parser.add_argument("--mizzi-smote", action="store_true",
                         help="Dynamic SMOTE-family runs only: plain arrays and Mizzi's k_neighbors grid; "
                              "outputs tagged _mzsmote (see the module docstring)")
    args = parser.parse_args()

    run_experiment(
        classifier_name=args.classifier,
        sampler_name=args.sampler,
        mode=args.mode,
        use_mev=args.use_mev,
        mev_variant=args.mev_variant,
        n_jobs=args.n_jobs,
        start_window=args.start_window,
        mizzi_smote=args.mizzi_smote,
    )
