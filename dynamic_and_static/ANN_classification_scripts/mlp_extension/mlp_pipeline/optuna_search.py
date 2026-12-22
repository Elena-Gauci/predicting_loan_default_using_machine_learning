"""
Optuna search (Steps 2, 3, 4a, 4b): ONE study per arm on ONE window, then the
winning hyperparameters are applied UNCHANGED to all 35 windows.

Why window 0 (decision B, agreed after Part 0)
----------------------------------------------
validation_k is byte-identical to test_(k-1) for every k >= 1, so tuning on
any window k > 0 would select hyperparameters using a window that is later
SCORED as test data -> leakage into the concatenated AUROC. validation_0 is
the last 5,000 loans of the 70% training partition and is never scored, so
window 0 is the only leakage-free search window. (The search then only uses
train_0 and validation_0; test_0 is never touched during the search.)

Objective
---------
Validation AUROC from probabilities ("AUC prob", Bernard's standard) of a
single fit on train_0 with the trial's architecture and sampling params,
using the same EarlyStopping (val_loss, patience 20, restore best weights)
and the same 300-epoch cap. Direction: maximise.

Speed-only difference from a full window fit: trials skip the heavy
per-epoch evaluate-after-epoch callback. That callback only evaluates and
predicts (it never changes the weights), so skipping it does not change
the fitted model -- it only avoids writing thousands of per-epoch files for
models we throw away. The final 35-window retrain uses the full callback.

Reproducibility (for the methodology chapter)
---------------------------------------------
* The study is stored in SQLite (<arm_dir>/optuna_study.db); rerunning the
  driver resumes it and only runs the missing trials.
* TPESampler is seeded; each trial's fit is seeded with the window seed.
* <arm>_optuna_best_params.json records the winner, search space, trial
  count, library versions; <arm>_optuna_trials.csv lists every trial.
"""

import json
import logging
import os
import time

import numpy as np

from .config import (EARLY_STOPPING_MONITOR, EARLY_STOPPING_PATIENCE,
                     DEFAULT_SEED, RunConfig, build_run_table)
from .model import SEARCH_SPACE, build_model

log = logging.getLogger(__name__)

# Sampling-parameter search space per arm (the spec's ranges).
SAMPLING_SEARCH_SPACE = {
    "sampling_strategy": (0.5, 1.0),         # RU, RO, SM, SM_BL_1, SM_BL_2
    "k_neighbors": (3, 10),                  # SM, SM_BL_1, SM_BL_2
    "positive_class_multiplier": (0.5, 3.0), # class_weight
}

ARCH_KEYS = ["layer_1", "layer_2", "dropout_1", "dropout_2", "learning_rate", "batch_size"]


def suggest_sampling_params(trial, arm):
    """Draw the arm's sampling parameters from the trial."""
    s = SAMPLING_SEARCH_SPACE
    if arm == "baseline":
        return {}
    if arm in ("RU", "RO"):
        return {"sampling_strategy": trial.suggest_float("sampling_strategy", *s["sampling_strategy"])}
    if arm in ("SM", "SM_BL_1", "SM_BL_2"):
        return {"sampling_strategy": trial.suggest_float("sampling_strategy", *s["sampling_strategy"]),
                "k_neighbors": trial.suggest_int("k_neighbors", *s["k_neighbors"])}
    if arm == "class_weight":
        return {"positive_class_multiplier":
                trial.suggest_float("positive_class_multiplier", *s["positive_class_multiplier"])}
    raise ValueError(f"Unknown arm {arm!r}")


def _search_config(arm, search_window, feature_set, study_name, seed):
    """RunConfig for the search window (architecture fields are placeholders)."""
    table = build_run_table(arm, windows=[search_window], feature_set=feature_set,
                            tuned_by_optuna=True, optuna_study_name=study_name, seed=seed)
    return RunConfig.from_row(table.iloc[0])


def run_optuna_search(arm, arm_dir, data_dir, study_name, search_window=0, n_trials=30,
                      feature_set="base", mev_inputs_dir=None,
                      batch_sizes=None, seed=DEFAULT_SEED, rerun_tag=None):
    """
    Run (or resume) one Optuna study for one arm. Returns the best-params
    dict that is also written to <arm_dir>/<arm>_optuna_best_params.json.

    rerun_tag (ADDED 2026-12-09): the --tag the driver ran under (None for
    the October configuration). Only recorded in the JSON; the study name and
    batch sizes the tag implies are resolved by the driver and passed in.
    """
    import optuna
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.metrics import roc_auc_score
    from .train import collect_environment, load_and_scale, resample_to_arrays

    os.makedirs(arm_dir, exist_ok=True)
    base = _search_config(arm, search_window, feature_set, study_name, seed)

    # Load + (feature-set merge) + scale ONCE; only the resampling depends on
    # the trial. The input width Optuna's networks see is therefore already
    # the step's own (133 / 135 / 89) -- read from X_tr.shape[1] below.
    data, scaler = load_and_scale(base, data_dir, mev_inputs_dir)

    def objective(trial):
        t0 = time.time()
        cfg = RunConfig(**{**base.__dict__})            # shallow copy
        cfg.sampling_params = {**suggest_sampling_params(trial, arm),
                               "random_state": 1}
        if cfg.seed is not None:
            keras.utils.set_random_seed(int(cfg.seed))

        arrays, class_weight, info = resample_to_arrays(data, scaler, cfg)
        X_tr, y_tr = arrays["train"]
        X_val, y_val = arrays["validation"]

        # build_model(trial) suggests layer sizes, dropouts, lr, batch size.
        model, hp = build_model(trial, input_dim=X_tr.shape[1], batch_sizes=batch_sizes)
        es = keras.callbacks.EarlyStopping(
            monitor=EARLY_STOPPING_MONITOR, min_delta=0, patience=EARLY_STOPPING_PATIENCE,
            verbose=0, mode="min", restore_best_weights=True)
        hist = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=int(cfg.epochs),
                         batch_size=int(hp["batch_size"]), class_weight=class_weight,
                         callbacks=[es], verbose=0)
        val_prob = model.predict(X_val, verbose=0).ravel()
        val_auc = float(roc_auc_score(y_val, val_prob))

        trial.set_user_attr("n_epochs_run", len(hist.history["loss"]))
        trial.set_user_attr("train_rows_after_sampling", int(len(y_tr)))
        trial.set_user_attr("wall_time_s", round(time.time() - t0, 1))
        log.info("[%s] trial %d: val AUROC %.4f | %s | %s | %.0fs", study_name, trial.number,
                 val_auc, {k: hp[k] for k in ARCH_KEYS}, cfg.sampling_params, time.time() - t0)

        del model
        keras.backend.clear_session()
        return val_auc

    storage = "sqlite:///" + os.path.abspath(os.path.join(arm_dir, "optuna_study.db")).replace("\\", "/")
    study = optuna.create_study(study_name=study_name, storage=storage, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed), load_if_exists=True)

    n_done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    remaining = max(0, n_trials - n_done)
    log.info("Study %s: %d complete trials, running %d more (target %d)",
             study_name, n_done, remaining, n_trials)
    if remaining:
        study.optimize(objective, n_trials=remaining)

    best = study.best_trial
    arch = {k: best.params[k] for k in ARCH_KEYS}
    sampling = {k: best.params[k] for k in SAMPLING_SEARCH_SPACE if k in best.params}
    if arm != "baseline" and arm != "class_weight":
        sampling["random_state"] = 1
    result = {
        "arm": arm,
        "study_name": study_name,
        "search_window": search_window,
        "objective": "validation AUROC (probabilities), window %d" % search_window,
        "best_value_val_auroc": best.value,
        "best_trial_number": best.number,
        "n_complete_trials": sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
        "architecture": arch,
        "sampling_params": sampling,
        "feature_set": feature_set,
        "include_state_mev": base.include_state_mev,
        "input_dim": int(data["X_train"].shape[1]),
        "search_space": {"architecture": {k: v for k, v in SEARCH_SPACE.items()},
                         "batch_size_choices": list(batch_sizes or SEARCH_SPACE["batch_size"]),
                         "sampling": {k: v for k, v in SAMPLING_SEARCH_SPACE.items()}},
        "sampler": "TPESampler(seed=%s)" % seed,
        "versions": {"optuna": optuna.__version__, "tensorflow": tf.__version__},
        # ADDED 2026-12-09: full machine/library record (train.collect_environment)
        # and the rerun tag, so a tagged rerun documents itself.
        "environment": collect_environment(),
        "rerun_tag": rerun_tag,
        "storage": storage,
    }
    with open(os.path.join(arm_dir, f"{arm}_optuna_best_params.json"), "w") as f:
        json.dump(result, f, indent=2)
    study.trials_dataframe().to_csv(os.path.join(arm_dir, f"{arm}_optuna_trials.csv"), index=False)
    log.info("Best trial %d: val AUROC %.4f, arch %s, sampling %s",
             best.number, best.value, arch, sampling)
    return result


def run_optuna_then_retrain(arm, arm_dir, data_dir, study_name, run_name, n_trials=30,
                            search_window=0, feature_set="base", mev_inputs_dir=None,
                            batch_sizes=None, windows=None, epoch_artifacts=True,
                            save_checkpoints=True, seed=DEFAULT_SEED, rerun_tag=None):
    """
    Search once, then retrain/evaluate the winner on all windows (or the
    `windows` subset for a smoke test) via the SAME window loop as Step 1.
    """
    from .train import run_all_windows

    best = run_optuna_search(arm, arm_dir, data_dir, study_name, search_window=search_window,
                             n_trials=n_trials, feature_set=feature_set,
                             mev_inputs_dir=mev_inputs_dir, batch_sizes=batch_sizes, seed=seed,
                             rerun_tag=rerun_tag)   # ADDED 2026-12-09: recorded in the JSON only

    run_table = os.path.join(arm_dir, "run_table.csv")
    fresh = build_run_table(arm, architecture=best["architecture"],
                            sampling_params=best["sampling_params"],
                            feature_set=feature_set, tuned_by_optuna=True,
                            optuna_study_name=study_name, seed=seed)
    if not os.path.exists(run_table):
        fresh.to_csv(run_table, index=False)
    else:
        # Resume: keep the existing table (it holds finished-window results),
        # but refuse to continue if the winner has changed since it was
        # written (e.g. --n-trials was raised and a better trial appeared) --
        # otherwise windows would silently mix two hyperparameter sets.
        import pandas as pd
        old = pd.read_csv(run_table).iloc[0]
        new = fresh.iloc[0]
        same = all(np.isclose(float(old[k]), float(new[k]), rtol=1e-9) for k in ARCH_KEYS)
        same = same and json.loads(old["sampling_params"]) == json.loads(new["sampling_params"])
        if not same:
            raise RuntimeError(
                f"{run_table} was built from different hyperparameters than the "
                "current best trial. Delete that arm's window_* folders and "
                "run_table.csv to retrain with the new winner.")
    metrics = run_all_windows(run_table, arm_dir, data_dir, run_name,
                              mev_inputs_dir=mev_inputs_dir, windows=windows,
                              epoch_artifacts=epoch_artifacts,
                              save_checkpoints=save_checkpoints)
    if metrics is not None:
        metrics["best_params_json"] = json.dumps(
            {"architecture": best["architecture"], "sampling_params": best["sampling_params"]})
    return best, metrics
