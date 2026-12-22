"""
Models and samplers for the resolved holdout (RQ4, RQ5). One entry point:

    fit_model(model, sampler, X_train, y_train, train_month, cfg, log)
        -> FitResult(predictor, best_params, info)

where `predictor.predict_proba(X)` returns P(y=1) as a 1-D array.

Models: LR, RF, XGBoost, LightGBM, MLP. Samplers: none, RU, RO, SM, SM_BL_1,
SM_BL_2 (imblearn, seed `sampler_seed` = 7013 as Bernard's boosting files).
Resampling only ever touches training data:
  * LR / RF: inside the imblearn Pipeline, so GridSearchCV resamples only the
    training folds; then refit on the whole training period.
  * XGBoost / LightGBM / MLP: the training block (tuning block, then the whole
    training period for the refit); the validation block is never resampled.

Tuning respects time order (training rows are sorted by issue_d then id):
  * LR / RF: GridSearchCV(TimeSeriesSplit(3), scoring roc_auc), grids imported
    from classification_scripts/config.py (CLASSIFIERS[...]["param_grid"]["dynamic"],
    SAMPLERS[...]["param_grid"]). LR in this design: scaler -> sampler -> LR
    (StandardScaler fitted on training folds only, max_iter 1000; lr_rf.scaler in
    config.yaml; a recorded deviation). RF and the replication LR stay unscaled.
  * XGBoost / LightGBM: Optuna (TPESampler(seed), MedianPruner(n_warmup_steps=5)),
    100 trials; fit on the training period minus its last 12 months, validate on
    those 12 months; refit on the whole training period with the best
    parameters and the best number of boosting rounds (early stopping).
    Search ranges read from Bernard's hyperparameters.csv files (Mizzi Tables
    4.13 / 4.16); same parameters searched as his scripts.
  * MLP: Mizzi's architecture (mlp_pipeline BERNARD_BASELINE: 120/60, dropout
    0.5/0.5, lr 0.001, batch 32, up to 300 epochs, EarlyStopping on val_loss,
    patience 20), StandardScaler fitted on training data only; early stopping
    on the same last-12-months block, then refit on the whole training period
    for the best number of epochs. TensorFlow is imported only in this path.

Deliberate deviations from Bernard's scripts (recorded in MANIFEST.json):
see DEVIATIONS below.
"""

import importlib.util
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import common as C

MODELS = ["LR", "RF", "XGBoost", "LightGBM", "MLP"]
SAMPLERS = ["none", "RU", "RO", "SM", "SM_BL_1", "SM_BL_2"]

BOOST_DIR = C.REPO_ROOT / "dynamic_and_static" / "XGBoost_LGBM_classification_scripts"
XGB_HP_CSV = BOOST_DIR / "xgboost_hyperparameters" / "hyperparameters.csv"
LGBM_HP_CSV = BOOST_DIR / "lgbm_hyperparameters" / "hyperparameters.csv"
XGB_HP_ROW = 444    # first dynamic row (Table 4.15); every replication row has the same ranges
LGBM_HP_ROW = 0     # LightGBM file (Table 4.18 / App. B.4); same ranges in every row
MLP_PIPELINE_DIR = C.REPO_ROOT / "dynamic_and_static" / "ANN_classification_scripts" / "mlp_extension"

DEVIATIONS = [
    "Temporal tuning: LR/RF use TimeSeriesSplit(3) instead of Bernard's 5-fold StratifiedKFold; "
    "XGBoost/LightGBM/MLP validate on the last 12 months of the training period instead of the "
    "preceding test window.",
    "Optuna TPESampler(seed=935): Bernard's create_study() was unseeded (CONTEXT.md 16.5).",
    "LightGBM min_child_samples searched over the documented range 10-100 (Table 4.16), not the "
    "max_depth range 3-7 used by Bernard's code (CONTEXT.md 16.5).",
    "XGBoost/LightGBM: number of boosting rounds chosen by early stopping on the validation block "
    "(cap and patience in config.yaml) and reused for the refit; Bernard used the library default "
    "(100 rounds) and did not refit.",
    "XGBoost/LightGBM Optuna objective is the probability AUROC (sklearn roc_auc_score) on the "
    "validation block, not Bernard's 21-threshold trapezoid AUROC.",
    "Samplers use random_state = sampler_seed (7013, Bernard's sampling_technique_seed in the boosting "
    "files) for every model; Bernard's LR/RF scripts used random_state=1.",
    "MLP: refit on the whole training period for the early-stopping epoch count (Bernard predicted "
    "with the early-stopped model trained on the training window only).",
    "Feature matrices are float32 (memory), as Exp01.",
    "Kept as Bernard (not changed): LightGBM subsample has no effect (subsample_freq left at 0); "
    "scale_pos_weight, reg_alpha and reg_lambda are not searched.",
]


def deviations(cfg):
    """DEVIATIONS plus the ones that depend on config.yaml (written to MANIFEST.json)."""
    out = list(DEVIATIONS)
    lc = cfg["lr_rf"]
    if lc.get("scaler"):
        out.append(f"StandardScaler inside the pipeline for {', '.join(lc.get('scaler_models', []))} "
                   "(scaler -> sampler -> classifier, fitted on the training folds only). Deviation from the "
                   "project's no-scaler convention, adopted after the unscaled LR pilot "
                   "(run 20261114T142126Z_e4245f2) failed to converge and left the MEV coefficients at ~0. "
                   "The replication LR (CONTEXT.md Sections 6, 12) remains unscaled.")
    if int(lc.get("lr_max_iter", 100)) != 100:
        out.append(f"LR max_iter raised to {lc['lr_max_iter']} (sklearn default 100) for this design only, "
                   "because convergence warnings remained with the scaler. The replication LR keeps the "
                   "default (CONTEXT.md 12: raising it there is not a fix for the replication gap).")
    return out


@dataclass
class FitResult:
    """A fitted model plus what is needed to document it."""
    predictor: object
    best_params: dict
    info: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Samplers
# --------------------------------------------------------------------------
def make_sampler(name, cfg, sampling_strategy=None):
    """imblearn sampler for `name` (None for 'none'); seed = cfg sampler_seed."""
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.over_sampling import RandomOverSampler, SMOTE, BorderlineSMOTE
    if name not in SAMPLERS:
        raise ValueError(f"Unknown sampler {name!r}; expected one of {SAMPLERS}")
    if name == "none":
        return None
    seed = int(cfg["sampler_seed"])
    ss = cfg["samplers"]["boosting_sampling_strategy"] if sampling_strategy is None else sampling_strategy
    k = int(cfg["samplers"]["k_neighbors"])
    return {
        "RU": lambda: RandomUnderSampler(random_state=seed, sampling_strategy=ss),
        "RO": lambda: RandomOverSampler(random_state=seed, sampling_strategy=ss),
        "SM": lambda: SMOTE(random_state=seed, sampling_strategy=ss, k_neighbors=k),
        "SM_BL_1": lambda: BorderlineSMOTE(random_state=seed, sampling_strategy=ss, k_neighbors=k,
                                           kind="borderline-1"),
        "SM_BL_2": lambda: BorderlineSMOTE(random_state=seed, sampling_strategy=ss, k_neighbors=k,
                                           kind="borderline-2"),
    }[name]()


def resample(X, y, sampler):
    """Applies a sampler to a training block (identity for None)."""
    if sampler is None:
        return X, y
    Xr, yr = sampler.fit_resample(X, y)
    return np.asarray(Xr, dtype=np.float32), np.asarray(yr)


# --------------------------------------------------------------------------
# LR / RF: imblearn Pipeline + GridSearchCV(TimeSeriesSplit)
# --------------------------------------------------------------------------
def _reused_lrrf_config():
    """classification_scripts/config.py, imported by path (read-only reuse)."""
    spec = importlib.util.spec_from_file_location("_reused_lrrf_config", C.CLASSIFICATION_SCRIPTS_DIR / "config.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_lr_rf_search(model, sampler_name, cfg):
    """GridSearchCV over Bernard's dynamic grid (+ the sampler grid), TimeSeriesSplit, roc_auc."""
    from imblearn.pipeline import Pipeline
    from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
    mod = _reused_lrrf_config()
    from sklearn.preprocessing import StandardScaler
    key = {"LR": "Logistic Regression", "RF": "Random Forest"}[model]
    clf = mod.CLASSIFIERS[key]["estimator"]()
    lc = cfg["lr_rf"]
    if model == "LR":
        clf.set_params(max_iter=int(lc.get("lr_max_iter", 100)))
    grid = dict(mod.CLASSIFIERS[key]["param_grid"]["dynamic"])
    if model == "RF":
        grid["clf__random_state"] = [int(cfg["seed"])]     # 935, same value as config.py
    steps = []
    # Scaler first (scaler -> sampler -> clf): fitted inside each training fold only, and
    # SMOTE-family samplers then work on standardised distances.
    if lc.get("scaler") and model in lc.get("scaler_models", []):
        steps.append(("scaler", StandardScaler()))
    if sampler_name != "none":
        steps.append(("smt", make_sampler(sampler_name, cfg, sampling_strategy=1.0)))
        sgrid = dict(mod.SAMPLERS[sampler_name]["param_grid"])
        sgrid["smt__sampling_strategy"] = list(cfg["samplers"]["sampling_strategy_grid"])
        grid.update(sgrid)
    steps.append(("clf", clf))
    return GridSearchCV(Pipeline(steps), grid, cv=TimeSeriesSplit(n_splits=int(lc["cv_n_splits"])),
                        scoring=lc["scoring"], n_jobs=int(lc["n_jobs"]), refit=True)


class _SklearnProba:
    """Wraps a fitted sklearn/imblearn estimator: predict_proba -> 1-D P(y=1)."""
    def __init__(self, est):
        self.est = est

    def predict_proba(self, X):
        return self.est.predict_proba(X)[:, 1]


def fit_lr_rf(model, sampler_name, X, y, cfg, log, search=None):
    """Grid search on the training period, refit on all of it."""
    search = search or build_lr_rf_search(model, sampler_name, cfg)
    n_cand = int(np.prod([len(v) for v in search.param_grid.values()]))
    log(f"GridSearchCV {model}/{sampler_name}: {n_cand} candidates x {search.cv.n_splits} TimeSeriesSplit folds")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        search.fit(X, y)
    conv = sum("converge" in str(x.message).lower() for x in w)
    info = {"best_cv_score": float(search.best_score_), "n_candidates": n_cand,
            "n_convergence_warnings": int(conv),   # over all CV fits + the refit
            "pipeline_steps": [name for name, _ in search.best_estimator_.steps]}
    final = search.best_estimator_.named_steps["clf"]
    if model == "LR":
        n_iter = int(np.max(final.n_iter_))
        info.update({"final_n_iter": n_iter, "final_max_iter": int(final.max_iter),
                     "final_converged": bool(n_iter < final.max_iter)})
    return FitResult(_SklearnProba(search.best_estimator_), dict(search.best_params_), info)


# --------------------------------------------------------------------------
# Train / validation block for Optuna and early stopping
# --------------------------------------------------------------------------
def validation_split(train_month, months):
    """Boolean masks (fit, val): val = the last `months` issue months of the training period."""
    train_month = pd.PeriodIndex(train_month, freq="M")
    first_val = train_month.max() - (int(months) - 1)
    val = np.asarray(train_month >= first_val)
    if val.all() or not val.any():
        raise ValueError("Validation block is empty or covers the whole training period")
    return ~val, val


# --------------------------------------------------------------------------
# XGBoost / LightGBM with Optuna
# --------------------------------------------------------------------------
def _parse_range(v):
    """'[0.01 0.2]' -> [0.01, 0.2] (numbers) or ['binary:logistic'] (strings)."""
    items = str(v).strip().strip("[]").replace(",", " ").split()
    out = []
    for it in items:
        it = it.strip("'\"")
        try:
            out.append(float(it) if any(c in it for c in ".e") else int(it))
        except ValueError:
            out.append(it)
    return out


def boosting_ranges(model):
    """Search ranges from Bernard's hyperparameters.csv (Mizzi Tables 4.13 / 4.16) + model seed."""
    path, row = (XGB_HP_CSV, XGB_HP_ROW) if model == "XGBoost" else (LGBM_HP_CSV, LGBM_HP_ROW)
    r = pd.read_csv(path).iloc[row]
    keys = (["objective", "learning_rate", "gamma", "max_depth", "min_child_weight", "subsample",
             "colsample_bytree", "colsample_bylevel", "colsample_bynode"] if model == "XGBoost" else
            ["objective", "boosting_type", "learning_rate", "num_leaves", "max_depth", "min_child_weight",
             "subsample", "colsample_bytree", "min_child_samples"])
    ranges = {k: _parse_range(r[k]) for k in keys}
    return ranges, int(r["sub_sampling_seed"])


def suggest_boosting_params(trial, model, ranges):
    """Same parameters and distributions as Bernard's scripts (scale_pos_weight, reg_* left out, as his)."""
    lu = trial.suggest_loguniform
    if model == "XGBoost":
        return {"objective": trial.suggest_categorical("objective", ranges["objective"]),
                "learning_rate": lu("learning_rate", *ranges["learning_rate"]),
                "gamma": trial.suggest_int("gamma", *ranges["gamma"]),
                "max_depth": trial.suggest_int("max_depth", *ranges["max_depth"]),
                "min_child_weight": trial.suggest_int("min_child_weight", *ranges["min_child_weight"]),
                "subsample": lu("subsample", *ranges["subsample"]),
                "colsample_bytree": lu("colsample_bytree", *ranges["colsample_bytree"]),
                "colsample_bylevel": lu("colsample_bylevel", *ranges["colsample_bylevel"]),
                "colsample_bynode": lu("colsample_bynode", *ranges["colsample_bynode"])}
    return {"objective": trial.suggest_categorical("objective", ranges["objective"]),
            "boosting_type": trial.suggest_categorical("boosting_type", ranges["boosting_type"]),
            "learning_rate": lu("learning_rate", *ranges["learning_rate"]),
            "num_leaves": trial.suggest_int("num_leaves", *ranges["num_leaves"]),
            "max_depth": trial.suggest_int("max_depth", *ranges["max_depth"]),
            "min_child_weight": lu("min_child_weight", *ranges["min_child_weight"]),
            "subsample": lu("subsample", *ranges["subsample"]),
            "colsample_bytree": lu("colsample_bytree", *ranges["colsample_bytree"]),
            # documented range 10-100 (deviation from Bernard's code, see DEVIATIONS)
            "min_child_samples": trial.suggest_int("min_child_samples", *ranges["min_child_samples"])}


def _boost_estimator(model, params, n_rounds, seed, early_stopping=None, callbacks=None):
    """XGBClassifier / LGBMClassifier with the given parameters."""
    if model == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(**params, n_estimators=n_rounds, random_state=seed, eval_metric="auc",
                             early_stopping_rounds=early_stopping, callbacks=callbacks, n_jobs=-1,
                             verbosity=0)
    from lightgbm import LGBMClassifier
    # metric="auc" REPLACES LightGBM's default metric (binary_logloss). Passing only eval_metric="auc" to
    # fit() adds AUROC to it, and early stopping then also stops on log loss (CONTEXT.md Section 29.1).
    return LGBMClassifier(**params, n_estimators=n_rounds, random_state=seed, n_jobs=-1, verbose=-1,
                          metric="auc")


def fit_boosting(model, sampler_name, X, y, train_month, cfg, log):
    """Optuna on (train minus last 12 months -> last 12 months), then refit on the whole training period."""
    import optuna
    bc = cfg["boosting"]
    ranges, model_seed = boosting_ranges(model)
    fit_m, val_m = validation_split(train_month, bc["validation_months"])
    Xf, yf = resample(X[fit_m], y[fit_m], make_sampler(sampler_name, cfg))
    Xv, yv = X[val_m], y[val_m]
    max_rounds, es = int(bc["max_boost_rounds"]), int(bc["early_stopping_rounds"])
    log(f"Optuna {model}/{sampler_name}: {int(bc['n_trials'])} trials; tuning block {int(fit_m.sum())} rows "
        f"(after resampling {len(yf)}), validation block {int(val_m.sum())} rows")

    def objective(trial):
        params = suggest_boosting_params(trial, model, ranges)
        if model == "XGBoost":
            prune = optuna.integration.XGBoostPruningCallback(trial, "validation_0-auc")
            est = _boost_estimator(model, params, max_rounds, model_seed, early_stopping=es, callbacks=[prune])
            est.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
            best_it = int(est.best_iteration) + 1
        else:
            import lightgbm as lgb
            prune = optuna.integration.LightGBMPruningCallback(trial, "auc", valid_name="valid_0")
            est = _boost_estimator(model, params, max_rounds, model_seed)
            est.fit(Xf, yf, eval_set=[(Xv, yv)], eval_metric="auc",
                    callbacks=[prune, lgb.early_stopping(es, verbose=False)])
            # Guard: AUROC must be the only metric that early stopping can see.
            monitored = set(est.evals_result_["valid_0"])
            if monitored != {"auc"}:
                raise RuntimeError(f"LightGBM monitors {sorted(monitored)}, expected only 'auc'")
            best_it = int(est.best_iteration_ or max_rounds)
        trial.set_user_attr("best_rounds", best_it)
        return roc_auc_score(yv, est.predict_proba(Xv)[:, 1])

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=int(cfg["seed"])),
                                pruner=optuna.pruners.MedianPruner(n_warmup_steps=5))
    study.optimize(objective, n_trials=int(bc["n_trials"]))
    best = dict(study.best_params)
    rounds = int(study.best_trial.user_attrs["best_rounds"])
    # Refit on the whole (resampled) training period, fixed number of rounds, no validation data.
    Xa, ya = resample(X, y, make_sampler(sampler_name, cfg))
    est = _boost_estimator(model, best, rounds, model_seed)
    est.fit(Xa, ya)
    n_pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    return FitResult(_SklearnProba(est), {**best, "n_estimators": rounds},
                     {"best_val_auroc": float(study.best_value), "n_trials": len(study.trials),
                      "n_pruned": int(n_pruned), "model_seed": model_seed})


# --------------------------------------------------------------------------
# MLP (TensorFlow imported only here)
# --------------------------------------------------------------------------
class _MLPProba:
    """Scaler + Keras model: predict_proba -> 1-D P(y=1)."""
    def __init__(self, scaler, model):
        self.scaler, self.model = scaler, model

    def predict_proba(self, X):
        return self.model.predict(self.scaler.transform(X).astype(np.float32), verbose=0).ravel()


def mlp_hyperparameters(cfg):
    """Mizzi's fixed MLP (mlp_pipeline.config.BERNARD_BASELINE), checked against config.yaml."""
    import sys
    if str(MLP_PIPELINE_DIR) not in sys.path:
        sys.path.insert(0, str(MLP_PIPELINE_DIR))
    from mlp_pipeline.config import BERNARD_BASELINE, EARLY_STOPPING_MONITOR, EARLY_STOPPING_PATIENCE
    m = cfg["mlp"]
    hp = dict(BERNARD_BASELINE)
    assert [hp["layer_1"], hp["layer_2"]] == list(m["hidden_layers"]), "MLP layers differ from config.yaml"
    assert hp["learning_rate"] == m["learning_rate"] and hp["batch_size"] == m["batch_size"]
    # Epochs and patience are read from config.yaml (300 / 20 = Bernard's values, checked by the
    # grid test) so the unit test can shorten them; they are not taken from BERNARD_BASELINE.
    return hp, EARLY_STOPPING_MONITOR


def fit_mlp(sampler_name, X, y, train_month, cfg, log):
    """Early stopping on the last 12 training months, then refit on all training data for that many epochs."""
    try:
        import tensorflow as tf
    except ImportError as exc:  # clear message, other models unaffected
        raise ImportError("TensorFlow is required for the MLP path only") from exc
    from sklearn.preprocessing import StandardScaler
    hp, monitor = mlp_hyperparameters(cfg)          # also puts mlp_extension/ on sys.path
    from mlp_pipeline.model import build_model
    m = cfg["mlp"]
    seed = int(cfg["seed"])
    fit_m, val_m = validation_split(train_month, m["validation_months"])

    # Phase 1: scaler on the tuning block only; resample the tuning block; early stopping on validation.
    tf.keras.utils.set_random_seed(seed)
    sc1 = StandardScaler().fit(X[fit_m])
    Xf, yf = resample(sc1.transform(X[fit_m]).astype(np.float32), y[fit_m], make_sampler(sampler_name, cfg))
    Xv = sc1.transform(X[val_m]).astype(np.float32)
    # Fix (CONTEXT.md Section 18.6): columns that are constant in the tuning block (e.g. tot_hi_cred_lim,
    # bc_util: LendingClub did not report them for the early loans) get scale 1 from StandardScaler, so
    # the validation block received their RAW values (up to ~8.5e6) through first-layer weights that never
    # received a gradient (their scaled tuning input is always 0). The network's validation output was
    # then noise: validation AUROC ~0.5 and an arbitrary early-stopping epoch (run 20261115T173020Z_ab2d070).
    # Phase 1 cannot learn from these columns, so they are set to their scaled tuning-block value (0) in
    # the validation block as well, i.e. phase 1 effectively drops them. Phase 2 is unchanged.
    const_cols = sc1.var_ == 0
    Xv[:, const_cols] = 0.0
    log(f"MLP/{sampler_name}: {int(const_cols.sum())} column(s) constant in the tuning block, set to 0 in "
        f"the validation block")
    net, _ = build_model(hp, X.shape[1])
    stop = tf.keras.callbacks.EarlyStopping(monitor=monitor, min_delta=0, patience=int(m["patience"]),
                                            mode="min", restore_best_weights=True)
    hist = net.fit(Xf, yf, validation_data=(Xv, y[val_m]), epochs=int(m["max_epochs"]),
                   batch_size=int(m["batch_size"]), callbacks=[stop], verbose=0)
    losses = hist.history[monitor]
    best_epochs = int(np.argmin(losses)) + 1
    val_auc = roc_auc_score(y[val_m], net.predict(Xv, verbose=0).ravel())
    log(f"MLP/{sampler_name}: early stopping chose {best_epochs} epochs (validation AUROC {val_auc:.4f})")

    # Phase 2: scaler on the whole training period; resample; fixed number of epochs.
    tf.keras.utils.set_random_seed(seed)
    sc2 = StandardScaler().fit(X)
    Xa, ya = resample(sc2.transform(X).astype(np.float32), y, make_sampler(sampler_name, cfg))
    net2, _ = build_model(hp, X.shape[1])
    net2.fit(Xa, ya, epochs=best_epochs, batch_size=int(m["batch_size"]), verbose=0)
    return FitResult(_MLPProba(sc2, net2), {"epochs": best_epochs, "layer_1": hp["layer_1"],
                                            "layer_2": hp["layer_2"], "learning_rate": hp["learning_rate"],
                                            "batch_size": hp["batch_size"]},
                     {"best_val_auroc": float(val_auc), "epochs_run_phase1": len(losses),
                      # recorded so a fixed fit can be told apart from one of the buggy VM run
                      "phase1_constant_cols_zeroed": int(const_cols.sum())})


# --------------------------------------------------------------------------
def fit_model(model, sampler_name, X, y, train_month, cfg, log=print):
    """Dispatch to the model family; returns FitResult with timing in info."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {MODELS}")
    if sampler_name not in SAMPLERS:
        raise ValueError(f"Unknown sampler {sampler_name!r}; expected one of {SAMPLERS}")
    t0 = time.time()
    if model in ("LR", "RF"):
        res = fit_lr_rf(model, sampler_name, X, y, cfg, log)
    elif model in ("XGBoost", "LightGBM"):
        res = fit_boosting(model, sampler_name, X, y, train_month, cfg, log)
    else:
        res = fit_mlp(sampler_name, X, y, train_month, cfg, log)
    res.info["fit_seconds"] = time.time() - t0
    return res


def save_model(res, model, path_stem):
    """Saves the fitted model: joblib for sklearn-style, Keras file + scaler for the MLP. Returns paths."""
    import joblib
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    if model == "MLP":
        p1 = path_stem.with_suffix(".keras")
        res.predictor.model.save(p1)
        p2 = path_stem.with_name(path_stem.name + "_scaler.joblib")
        joblib.dump(res.predictor.scaler, p2)
        return [p1, p2]
    p = path_stem.with_suffix(".joblib")
    joblib.dump(res.predictor.est, p)
    return [p]
