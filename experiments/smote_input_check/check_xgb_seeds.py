"""Seed check for dynamic XGBoost with Borderline-SMOTE 2 (Section 4.1 of the thesis).

The hyperparameters that Optuna chose for each window are kept; only the seeds change. Pair 0 is
Mizzi's (model 8091, resampling 7013); pairs 1 to 3 add 1, 2 and 3 to both. The Optuna search is NOT
repeated, so this does not measure the effect of its missing seed.

  python check_xgb_seeds.py [--windows 0 1 ...]
"""
import argparse
import ast
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import BorderlineSMOTE
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dynamic_and_static/LR_RF_classification_scripts/classification_scripts/dynamic/data"
TUNED = ROOT / "dynamic_and_static/XGBoost_LGBM_classification_scripts/results/xgb/final_model_metrics/final_model_metrics.csv"
OUT = ROOT / "results" / "experiments" / "smote_input_check"
PRED = OUT / "predictions"
FIRST_ROW = 584          # rows 584 to 618 = dynamic BL-SMOTE 2, windows 0 to 34 (CONTEXT.md 16.2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="*", default=list(range(35)))
    windows = ap.parse_args().windows
    PRED.mkdir(parents=True, exist_ok=True)
    with open(TUNED, newline="") as f:
        tuned = {int(float(r["model_num"])): ast.literal_eval(r["parameters"]) for r in csv.DictReader(f)}
    for w in windows:
        out = PRED / f"XGB_BL2_seeds_{w}.npy"
        if out.exists():
            continue
        train, test = (pd.read_csv(DATA / f"{s}_{w}.csv") for s in ("train", "test"))
        X, y = train.drop(columns="loan_status").values, train["loan_status"].values
        cols = [test["loan_status"].values]
        for i in range(4):
            par = {k: v for k, v in tuned[FIRST_ROW + w].items() if v is not None}
            par.update(random_state=8091 + i, n_jobs=4)
            Xr, yr = BorderlineSMOTE(kind="borderline-2", random_state=7013 + i).fit_resample(X, y)
            cols.append(XGBClassifier(**par).fit(Xr, yr).predict_proba(test.drop(columns="loan_status").values)[:, 1])
        np.save(out, np.column_stack(cols))
    files = sorted(PRED.glob("XGB_BL2_seeds_*.npy"))
    a = np.vstack([np.load(p) for p in files])
    t = pd.DataFrame([{"model_seed": 8091 + i, "resampling_seed": 7013 + i, "n_windows": len(files),
                       "auroc_concatenated": round(roc_auc_score(a[:, 0], a[:, i + 1]), 6)} for i in range(4)])
    t.to_csv(OUT / "xgb_seed_summary.csv", index=False)
    print(t.to_string(index=False))
