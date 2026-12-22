"""
Resolved holdout, full-grid smoke test (no real data):
  * every model x sampler of run_grid.full builds and fits on a tiny synthetic
    dataset and predicts probabilities in [0, 1]:
      - LR / RF: the full GridSearchCV is built (its grid size is checked),
        then reduced to the first value of every parameter and fitted;
      - XGBoost / LightGBM: 2 Optuna trials, at most 10 boosting rounds;
      - MLP: 2 epochs (skipped with a clear message if TensorFlow is missing);
  * the configured MLP is Mizzi's (300 epochs, patience 20);
  * arms D and D_placebo are enabled (five shared state MEVs, in the full grid)
    and stop if state MEVs are disabled or the series list is empty;
  * the pilot grid is exactly LR / none (arms A, B, C; both targets).

Run: python experiments/tests/test_resolved_grid.py
"""

import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resolved_holdout"))
import common as C  # noqa: E402
import arms as A    # noqa: E402
import models as M  # noqa: E402


def _data(n=900, p=6, seed=0):
    """Tiny time-ordered imbalanced dataset over 24 issue months."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logit = -1.6 + 1.2 * X[:, 0] - 0.8 * X[:, 1]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int64)
    months = pd.PeriodIndex(np.repeat(pd.period_range("2011-01", periods=24, freq="M"), n // 24 + 1)[:n], freq="M")
    return X, y, months


def _small_cfg():
    cfg = copy.deepcopy(C.load_config())
    cfg["boosting"].update(n_trials=2, max_boost_rounds=10, early_stopping_rounds=3, validation_months=6)
    cfg["mlp"].update(max_epochs=2, patience=1, validation_months=6)
    return cfg


def test_full_grid_models_and_samplers():
    cfg = _small_cfg()
    X, y, months = _data()
    tf_ok = importlib.util.find_spec("tensorflow") is not None
    full = cfg["run_grid"]["full"]
    assert set(full["models"]) == set(M.MODELS) and set(full["samplers"]) == set(M.SAMPLERS)
    for model in full["models"]:
        for sampler in full["samplers"]:
            if model == "MLP" and not tf_ok:
                print(f"SKIP MLP/{sampler}: TensorFlow is not installed in this environment")
                continue
            if model in ("LR", "RF"):
                search = M.build_lr_rf_search(model, sampler, cfg)
                steps = [n for n, _ in search.estimator.steps]
                # Scaler only for LR, and before the sampler (scaler -> sampler -> clf).
                expected = (["scaler"] if model == "LR" and cfg["lr_rf"]["scaler"] else []) + \
                           (["smt"] if sampler != "none" else []) + ["clf"]
                assert steps == expected, (model, sampler, steps)
                g = search.param_grid
                assert len(g["clf__C" if model == "LR" else "clf__max_depth"]) >= 3
                if sampler != "none":
                    assert g["smt__sampling_strategy"] == [0.8, 0.9, 1.0]
                search.param_grid = {k: v[:1] for k, v in g.items()}
                if model == "RF":
                    search.param_grid["clf__n_estimators"] = [5]
                res = M.fit_lr_rf(model, sampler, X, y, cfg, log=lambda m: None, search=search)
            else:
                res = M.fit_model(model, sampler, X, y, months, cfg, log=lambda m: None)
            p = res.predictor.predict_proba(X[:50])
            assert p.shape == (50,) and np.all((p >= 0) & (p <= 1)) and not np.isnan(p).any(), (model, sampler)
            print(f"PASS {model}/{sampler}")


def test_mlp_validation_ignores_columns_constant_in_tuning_block():
    """Regression test for the MLP early-stopping bug of run 20261115T173020Z_ab2d070 (CONTEXT.md 18.6).
    Columns that are constant (0) in the tuning block but large in the validation block, as the
    credit-limit fields LendingClub reported only for later loans, must not reach the phase-1 network:
    before the fix they did so unscaled and the validation AUROC was ~0.5 although the signal is strong.
    The MLP's validation AUROC must be close to an independent check: a logistic regression fitted on
    the same tuning block and scored on the same validation block with sklearn's roc_auc_score."""
    if importlib.util.find_spec("tensorflow") is None:
        print("SKIP MLP validation test: TensorFlow is not installed in this environment")
        return
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    cfg = _small_cfg()
    cfg["mlp"].update(max_epochs=3, patience=3)
    rng = np.random.default_rng(1)
    X, y, months = _data(n=3000, p=8, seed=1)
    fit_m, val_m = M.validation_split(months, cfg["mlp"]["validation_months"])
    # Columns 5-7: not reported (0) in the tuning block, raw amounts of up to ~1e6 in the validation block.
    X[:, 5:] = 0.0
    X[np.ix_(val_m, [5, 6, 7])] = rng.lognormal(mean=11, sigma=1.5, size=(int(val_m.sum()), 3))
    independent = roc_auc_score(y[val_m], LogisticRegression().fit(X[fit_m][:, :5], y[fit_m])
                                .predict_proba(X[val_m][:, :5])[:, 1])
    res = M.fit_mlp("none", X, y, months, cfg, log=lambda m: None)
    val_auc = res.info["best_val_auroc"]
    print(f"MLP validation AUROC {val_auc:.4f}; independent check (LR, sklearn) {independent:.4f}")
    assert independent > 0.75, independent
    assert val_auc > independent - 0.05, (val_auc, independent)
    assert res.info["phase1_constant_cols_zeroed"] == 3


def test_mlp_config_is_mizzi():
    cfg = C.load_config()
    assert cfg["mlp"]["hidden_layers"] == [120, 60] and cfg["mlp"]["max_epochs"] == 300
    assert cfg["mlp"]["patience"] == 20 and cfg["mlp"]["batch_size"] == 32 and cfg["mlp"]["learning_rate"] == 0.001


def test_boosting_ranges_parsed():
    for model in ("XGBoost", "LightGBM"):
        r, seed = M.boosting_ranges(model)
        assert r["learning_rate"] == [0.01, 0.2] and r["max_depth"] == [3, 7] and seed == 8091, (model, r)
    assert M.boosting_ranges("LightGBM")[0]["min_child_samples"] == [10, 100]


def test_state_arms_enabled_and_guarded():
    """Arms D / D_placebo are enabled with the five shared state MEVs, in the full grid,
    and still stop if state MEVs are disabled or the series list is empty."""
    sys.path.insert(0, str(C.REPO_ROOT))
    from experiments.common import state_mev as SM
    cfg = C.load_config()
    assert cfg["state_mev"]["enabled"] is True
    assert list(cfg["state_mev"]["series"]) == SM.STATE_MEV_FEATURES
    assert {"D", "D_placebo"} <= set(cfg["run_grid"]["full"]["arms"])
    assert cfg["run_grid"]["pilot"]["arms"] == ["A", "B", "C"]
    for arm in ("D", "D_placebo"):
        A.check_arm_allowed(arm, cfg)            # no stop
    cfg_off = copy.deepcopy(cfg)
    cfg_off["state_mev"]["enabled"] = False
    for arm in ("D", "D_placebo"):
        try:
            A.check_arm_allowed(arm, cfg_off)
        except SystemExit as e:
            assert "H4.3 on hold" in str(e)
        else:
            raise AssertionError(f"arm {arm} not stopped while disabled")
    cfg_empty = copy.deepcopy(cfg)
    cfg_empty["state_mev"]["series"] = []
    try:
        A.check_arm_allowed("D", cfg_empty)
    except SystemExit as e:
        assert "series is empty" in str(e)
    else:
        raise AssertionError("arm D with empty series not stopped")


def test_pilot_grid():
    cfg = C.load_config()
    pilot = cfg["run_grid"]["pilot"]
    assert pilot["models"] == ["LR"] and pilot["samplers"] == ["none"]
    assert pilot["arms"] == ["A", "B", "C"] and sorted(pilot["targets"]) == ["default", "early12"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("test_resolved_grid.py: ALL PASSED")
