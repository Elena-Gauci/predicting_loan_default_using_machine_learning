"""
MLP extension, RQ3 steps 3pub / 4apub / 4aplacebo (no TensorFlow needed):
  * the registry wires the three steps to the new merges and the six LR/RF samplers;
  * for windows 0 and 34, the MLP's merged train/test features equal, row for row,
    the LR/RF input files the dynamic runs use:
      3pub      == dynamic/data_mev_per_loan_pub        (13 national MEVs)
      4apub     == dynamic/data_state_mev_pub           (five state MEVs)
      4aplacebo == dynamic/data_state_mev_placebo_pub   (placebo)
    so H3.1 and H3.2 compare the three models on identical inputs;
  * validation windows merge without gaps;
  * a planted leak in the copied national table is caught.

Run (needs inputs/ from prepare_shared_mev_inputs.py and the LR/RF folders):
    python experiments/tests/test_mlp_rq3_inputs.py
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
EXT = REPO / "dynamic_and_static" / "ANN_classification_scripts" / "mlp_extension"
LRRF_DYN = REPO / "dynamic_and_static" / "LR_RF_classification_scripts" / "classification_scripts" / "dynamic"
sys.path.insert(0, str(EXT))
from mlp_pipeline import config as MC          # noqa: E402
from mlp_pipeline import data as MD            # noqa: E402
from mlp_pipeline.drivers import default_data_dir  # noqa: E402

INPUTS = EXT / "inputs"
LRRF_FOLDER = {"3pub": "data_mev_per_loan_pub", "4apub": "data_state_mev_pub",
               "4aplacebo": "data_state_mev_placebo_pub"}


def _cfg(feature_set, window):
    table = MC.build_run_table("baseline", feature_set=feature_set, windows=[window])
    return MC.RunConfig.from_row(table.iloc[0])


def test_registry():
    assert MC.RQ3_STEPS == ["3pub", "4apub", "4aplacebo"]
    assert [MC.STEP_FEATURE_SET[s] for s in MC.RQ3_STEPS] == \
        ["national_mev_pub", "state_mev_pub", "state_mev_placebo_pub"]
    assert MC.ARMS_RQ3 == ["baseline", "RU", "RO", "SM", "SM_BL_1", "SM_BL_2"]
    for s in MC.RQ3_STEPS:
        assert s in MC.OPTUNA_STEPS
    assert MC.uses_state_mevs("state_mev_pub") and not MC.uses_state_mevs("national_mev_pub")


def test_same_values_as_lrrf():
    data_dir = default_data_dir()
    for step, folder in LRRF_FOLDER.items():
        fs = MC.STEP_FEATURE_SET[step]
        for w in (0, 34):
            cfg = _cfg(fs, w)
            raw = MD.load_window_data(cfg, data_dir)
            merged = MD.apply_feature_set(raw, cfg, str(INPUTS))
            for split, key, fname in (("train", "X_train", f"train_{w}.csv"), ("test", "X_test", f"test_{w}.csv")):
                X = merged[key]
                ref = pd.read_csv(LRRF_DYN / folder / fname)
                added = [c for c in X.columns if c not in raw[key].columns]
                assert len(added) == (13 if step == "3pub" else 5), (step, added)
                assert len(X) == len(ref), (step, fname, len(X), len(ref))
                # same loans in the same order
                assert np.allclose(X["loan_amnt"].to_numpy(float), ref["loan_amnt"].to_numpy(float)), (step, fname)
                for c in added:
                    assert np.allclose(X[c].to_numpy(float), ref[c].to_numpy(float), atol=1e-6), (step, fname, c)
            assert merged["X_val"].notna().all().all(), (step, w, "NaN in validation")
        print(f"  {step}: windows 0 and 34 identical to {folder}")


def test_planted_leak_caught():
    tmp = Path(tempfile.mkdtemp())
    try:
        shutil.copytree(INPUTS / "issue_d", tmp / "issue_d")
        t = pd.read_csv(INPUTS / "national_mev_pub_by_issue_month.csv")
        t["src_UNRATE"] = t["issue_month"]          # value of the issue month itself
        t.to_csv(tmp / "national_mev_pub_by_issue_month.csv", index=False)
        cfg = _cfg("national_mev_pub", 0)
        raw = MD.load_window_data(cfg, default_data_dir())
        try:
            MD.apply_feature_set(raw, cfg, str(tmp))
        except AssertionError:
            pass
        else:
            raise AssertionError("planted national MEV leak not caught")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("test_mlp_rq3_inputs.py: ALL PASSED")
