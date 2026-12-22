"""SMOTE input check for the dynamic LR and RF models (Section 4.1, Section 4.3, Appendix B.1 of the thesis).

Question: does the SMOTE input format (pandas DataFrame or plain array) change the AUROC?
With a DataFrame, imbalanced-learn 0.11 casts synthetic values of integer columns back to integers.
Every fit uses FIXED settings, not the grid search, so the results are a check and not a replacement
for the reported runs.

  python check_lr_rf.py lr          # LR, plain array, SMOTE / BL-SMOTE 1 / BL-SMOTE 2, 35 windows
  python check_lr_rf.py rf          # RF, SMOTE, DataFrame and array, without and with national MEVs
  python check_lr_rf.py summary     # AUROC tables from the saved predictions
Options: --windows 0 1 ... (default all 35), --workers N (default 4).
Finished fits are skipped, so a stopped run can be continued with the same command.
"""
import os
# One thread per fit: LR stops at max_iter, so its result depends on the BLAS thread count (CONTEXT.md 22.2)
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DYN = ROOT / "dynamic_and_static" / "LR_RF_classification_scripts" / "classification_scripts" / "dynamic"
DATA = {"none": DYN / "data", "national": DYN / "data_mev_per_loan_pub"}
OUT = ROOT / "results" / "experiments" / "smote_input_check"
PRED = OUT / "predictions"                      # git-ignored; the summary tables are tracked
DROP = ["loan_status", "issue_d", "id"]          # target and non-feature columns


def make_sampler(name, ratio):
    if name == "SM":
        return SMOTE(random_state=1, sampling_strategy=ratio)          # seed 1 as in Mizzi's scripts
    return BorderlineSMOTE(random_state=1, sampling_strategy=ratio, kind=f"borderline-{name[-1]}")


def fit_one(job):
    """Fit one window and save [true label, predicted probability]."""
    model, sampler, mevs, fmt, w = job
    out = PRED / f"{model}_{sampler}_{mevs}_{fmt}_{w}.npy"
    if out.exists():
        return
    warnings.filterwarnings("ignore")            # LR reaches max_iter, as in the replication
    train, test = (pd.read_csv(DATA[mevs] / f"{s}_{w}.csv") for s in ("train", "test"))
    y, y_test = train["loan_status"], test["loan_status"]
    X, X_test = (d.drop(columns=[c for c in DROP if c in d]) for d in (train, test))
    if fmt == "array":
        X, X_test = X.values, X_test.values
    if model == "LR":
        clf, ratio = LogisticRegression(C=1, solver="newton-cg"), 1.0
    else:
        clf, ratio = RandomForestClassifier(n_estimators=100, max_depth=15, max_features="log2",
                                            random_state=935), 0.8
    Xr, yr = make_sampler(sampler, ratio).fit_resample(X, y)
    np.save(out, np.c_[y_test.values, clf.fit(Xr, yr).predict_proba(X_test)[:, 1]])


def summary():
    rows, per_window = [], []
    for key in sorted({p.stem.rsplit("_", 1)[0] for p in PRED.glob("*.npy") if not p.stem.startswith("XGB")}):
        model, rest = key.split("_", 1)
        sampler, mevs, fmt = rest.rsplit("_", 2)
        parts = {int(p.stem.rsplit("_", 1)[1]): np.load(p) for p in PRED.glob(f"{key}_*.npy")}
        auc = {w: roc_auc_score(a[:, 0], a[:, 1]) for w, a in sorted(parts.items())}
        a = np.vstack([parts[w] for w in sorted(parts)])
        tn, fp, fn, tp = confusion_matrix(a[:, 0], a[:, 1] >= 0.5).ravel()
        idx = dict(model=model, sampler=sampler, mevs=mevs, input=fmt)
        rows.append({**idx, "n_windows": len(parts), "n_loans": len(a),
                     "auroc_concatenated": roc_auc_score(a[:, 0], a[:, 1]),
                     "auroc_window_mean": np.mean(list(auc.values())), "tp": tp, "fp": fp, "tn": tn, "fn": fn})
        per_window += [{**idx, "window": w, "auroc": v} for w, v in auc.items()]
    pd.DataFrame(rows).round(6).to_csv(OUT / "lr_rf_summary.csv", index=False)
    pd.DataFrame(per_window).round(6).to_csv(OUT / "lr_rf_per_window.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["lr", "rf", "summary"])
    ap.add_argument("--windows", type=int, nargs="*", default=list(range(35)))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    PRED.mkdir(parents=True, exist_ok=True)
    if a.what == "lr":
        jobs = [("LR", s, "none", "array", w) for s in ("SM", "BL1", "BL2") for w in a.windows]
    elif a.what == "rf":
        jobs = [("RF", "SM", m, f, w) for m in DATA for f in ("dataframe", "array") for w in a.windows]
    if a.what != "summary":
        with ProcessPoolExecutor(a.workers) as ex:
            list(ex.map(fit_one, jobs))
    summary()
