"""MLP merged inputs vs the LR/RF input files, row by row, all 35 windows, train and test
(Claude, 2026-12-16; read-only). Extends experiments/tests/test_mlp_rq3_inputs.py (windows 0 and 34).

For each RQ3 step (3pub national, 4apub state, 4aplacebo placebo), window and split, the MLP's
merged, UNSCALED features (mlp_pipeline.data.load_window_data + apply_feature_set, exactly as the
runs build them before scaling) are compared with the LR/RF file:
    3pub      vs dynamic/data_mev_per_loan_pub
    4apub     vs dynamic/data_state_mev_pub
    4aplacebo vs dynamic/data_state_mev_placebo_pub
Checks: same number of rows; same labels; every column the two share (the 23 numeric loan
features and the added MEVs; the MLP drops the dummies) equal row by row (max |difference|
reported); the added MEV columns are exactly the 13 national / 5 state ones.
Two results are reported for the added MEV columns and both are kept in the output:
  * PASS_strict:  max |difference| <= 1e-9 in float64;
  * PASS_float32: equal after casting both sides to float32 (the overall PASS).
Why both (Elena, 2026-12-16): experiments/common/state_mev.py returns the state MEVs as float32;
the MLP uses those values directly, while the LR/RF files hold the same float32 values written
as short decimal text, which reads back into float64 up to about 1e-7 away. National MEVs are
float64 on both sides and pass the strict check. Loan features and labels must match exactly.
The MLP's validation split has no LR/RF counterpart and is only checked for missing values.

Run from the repo root:
    python experiments/national_mev_losses/check_mlp_inputs_vs_lrrf.py
Writes results/experiments/national_mev_losses/mlp_inputs_vs_lrrf.csv; exit code 1 on any FAIL.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "dynamic_and_static/ANN_classification_scripts/mlp_extension"
LRRF_DYN = ROOT / "dynamic_and_static/LR_RF_classification_scripts/classification_scripts/dynamic"
OUT = ROOT / "results/experiments/national_mev_losses"
sys.path.insert(0, str(EXT))
from mlp_pipeline import config as MC              # noqa: E402
from mlp_pipeline import data as MD                # noqa: E402
from mlp_pipeline.drivers import default_data_dir  # noqa: E402

FOLDER = {"3pub": "data_mev_per_loan_pub", "4apub": "data_state_mev_pub",
          "4aplacebo": "data_state_mev_placebo_pub"}
N_ADDED = {"3pub": 13, "4apub": 5, "4aplacebo": 5}
TOL = 1e-9


def main():
    import logging
    logging.disable(logging.INFO)
    data_dir = default_data_dir()
    rows = []
    for step, folder in FOLDER.items():
        fs = MC.STEP_FEATURE_SET[step]
        for w in range(35):
            cfg = MC.RunConfig.from_row(MC.build_run_table("baseline", feature_set=fs, windows=[w]).iloc[0])
            raw = MD.load_window_data(cfg, data_dir)
            merged = MD.apply_feature_set(raw, cfg, str(EXT / "inputs"))
            val_nan = int(merged["X_val"].isna().sum().sum())
            for split, xk, yk in (("train", "X_train", "y_train"), ("test", "X_test", "y_test")):
                X, y = merged[xk], merged[yk]
                ref = pd.read_csv(LRRF_DYN / folder / f"{split}_{w}.csv")
                added = [c for c in X.columns if c not in raw[xk].columns]
                shared = [c for c in X.columns if c in ref.columns]
                r = dict(step=step, window=w, split=split, n_mlp=len(X), n_lrrf=len(ref),
                         n_added=len(added), n_shared_cols=len(shared),
                         added_all_shared=all(c in ref.columns for c in added),
                         labels_equal=False, max_abs_diff_features=np.nan, max_abs_diff_mev=np.nan,
                         worst_col="", val_nan=val_nan, n_mev_unequal_float32=-1)
                if len(X) == len(ref):
                    r["labels_equal"] = bool((np.asarray(y, int) == ref["loan_status"].astype(int).to_numpy()).all())
                    diffs = {c: float(np.nanmax(np.abs(X[c].to_numpy(float) - ref[c].to_numpy(float))))
                             for c in shared}
                    nan_mismatch = sum(int((X[c].isna().to_numpy() != ref[c].isna().to_numpy()).sum()) for c in shared)
                    r["nan_mismatch"] = nan_mismatch
                    r["max_abs_diff_features"] = max(v for c, v in diffs.items() if c not in added)
                    r["max_abs_diff_mev"] = max(diffs[c] for c in added) if added else np.nan
                    r["worst_col"] = max(diffs, key=diffs.get)
                    r["n_mev_unequal_float32"] = int(sum(
                        (X[c].to_numpy().astype(np.float32) != ref[c].to_numpy(np.float64).astype(np.float32)).sum()
                        for c in added))
                base = bool(r["n_mlp"] == r["n_lrrf"] and r["n_added"] == N_ADDED[step]
                            and r["added_all_shared"] and r["labels_equal"] and r.get("nan_mismatch", 1) == 0
                            and r["max_abs_diff_features"] == 0 and val_nan == 0)
                r["PASS_strict"] = bool(base and r["max_abs_diff_mev"] <= TOL)
                r["PASS_float32"] = bool(base and r["n_mev_unequal_float32"] == 0)
                r["PASS"] = r["PASS_float32"]
                rows.append(r)
            print(step, w, "ok" if all(x["PASS"] for x in rows[-2:]) else "FAIL", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "mlp_inputs_vs_lrrf.csv", index=False)
    print(df.groupby("step").agg(files=("PASS", "size"), pass_strict_1e9=("PASS_strict", "sum"),
                                 pass_float32=("PASS_float32", "sum"),
                                 mev_unequal_float32=("n_mev_unequal_float32", "sum"),
                                 rows=("n_mlp", "sum"), shared_cols=("n_shared_cols", "max"),
                                 max_diff_features=("max_abs_diff_features", "max"),
                                 max_diff_mev=("max_abs_diff_mev", "max")).to_string())
    ok = bool(df["PASS"].all())
    print(f"STRICT (float64, <= {TOL:g}): {int(df['PASS_strict'].sum())}/{len(df)} files")
    print("OVERALL (float32 precision):", "PASS" if ok else "FAIL", f"({int(df['PASS'].sum())}/{len(df)} files)")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
