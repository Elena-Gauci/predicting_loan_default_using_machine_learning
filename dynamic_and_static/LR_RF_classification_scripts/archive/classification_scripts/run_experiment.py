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


def _build_pipeline_and_grid(classifier_name, sampler_name, mode):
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


def _run_dynamic(LoadData, ClassifyCV, classifier_name, sampler_name, mode, data_rel, n_jobs, suffix, start_window=0):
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

        pipeline, param_grid = _build_pipeline_and_grid(classifier_name, sampler_name, mode)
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
}


def run_experiment(classifier_name, sampler_name, mode="static", use_mev=False, mev_variant="data_mev", n_jobs=4, start_window=0):
    if mode not in _MODE_DIRS:
        raise ValueError(f"mode must be 'static' or 'dynamic', got {mode!r}")
    if classifier_name not in CLASSIFIERS:
        raise ValueError(f"Unknown classifier: {classifier_name!r}. Choices: {list(CLASSIFIERS)}")
    if sampler_name not in SAMPLERS:
        raise ValueError(f"Unknown sampler: {sampler_name!r}. Choices: {list(SAMPLERS)}")
    if use_mev and mev_variant not in _MEV_VARIANTS:
        raise ValueError(f"Unknown mev_variant: {mev_variant!r}. Choices: {list(_MEV_VARIANTS)}")

    mode_dir = _MODE_DIRS[mode]
    data_rel = mev_variant if use_mev else "data"
    suffix = _MEV_VARIANTS[mev_variant] if use_mev else ""

    if use_mev and not (mode_dir / data_rel).exists():
        raise FileNotFoundError(
            f"{mode_dir / data_rel} does not exist -- run merge_mevs.py for mode={mode!r} first"
        )

    LoadData, ClassifyCV = _load_imbalance(mode)

    prev_cwd = os.getcwd()
    os.chdir(mode_dir)
    try:
        if mode == "static":
            return _run_static(LoadData, ClassifyCV, classifier_name, sampler_name, mode, data_rel, n_jobs, suffix)
        else:
            return _run_dynamic(LoadData, ClassifyCV, classifier_name, sampler_name, mode, data_rel, n_jobs, suffix, start_window=start_window)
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
    args = parser.parse_args()

    run_experiment(
        classifier_name=args.classifier,
        sampler_name=args.sampler,
        mode=args.mode,
        use_mev=args.use_mev,
        mev_variant=args.mev_variant,
        n_jobs=args.n_jobs,
        start_window=args.start_window,
    )
