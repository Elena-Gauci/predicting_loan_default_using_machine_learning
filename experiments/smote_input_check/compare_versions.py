"""Compare the SMOTE output and LR result of two imbalanced-learn versions on the same window.

Run once in each environment (it prints CSV rows; version_comparison.csv holds the rows of 2026-12-18):
  Python 3.11: scikit-learn 1.3.0,        imbalanced-learn 0.11.0, numpy 1.24.3, pandas 2.0.3, scipy 1.10.1
  Python 3.8:  scikit-learn 0.22.2.post1, imbalanced-learn 0.5.0,  numpy 1.18.5, pandas 1.0.5, scipy 1.4.1

  python compare_versions.py --data <folder with train_k.csv and test_k.csv> --windows 0 15

training_data_md5 is a hash of the resampled features (rounded to 6 decimals): equal hashes mean equal
training data. Version 0.5.0 was chosen as the last release that still accepts Mizzi's parameters
(ratio, kind); the version he used is not known.
"""
import argparse
import hashlib
import os
import warnings

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")
import imblearn
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

OLD = int(imblearn.__version__.split(".")[1]) < 6


def make_sampler(name):
    if OLD:                                             # the call in Mizzi's scripts
        kind = {"SM": "regular", "BL1": "borderline1", "BL2": "borderline2"}[name]
        return SMOTE(random_state=1, ratio=1.0, k_neighbors=5, kind=kind)
    if name == "SM":
        return SMOTE(random_state=1, sampling_strategy=1.0, k_neighbors=5)
    from imblearn.over_sampling import BorderlineSMOTE
    return BorderlineSMOTE(random_state=1, sampling_strategy=1.0, k_neighbors=5, kind="borderline-" + name[-1])


ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--windows", type=int, nargs="+", default=[0, 15])
a = ap.parse_args()
print("imblearn,sklearn,input,window,sampler,smote_seed,solver,n_iter,auroc,training_data_md5")
for fmt in ("array", "dataframe"):
    for w in a.windows:
        train, test = (pd.read_csv("%s/%s_%d.csv" % (a.data, s, w)) for s in ("train", "test"))
        X, y = train.drop(columns="loan_status"), train["loan_status"]
        Xt, yt = test.drop(columns="loan_status"), test["loan_status"]
        for name in ("NA", "SM", "BL1", "BL2"):
            Xi, yi = (X.values, y.values) if fmt == "array" else (X, y)
            Xr, yr = (Xi, yi) if name == "NA" else make_sampler(name).fit_resample(Xi, yi)
            md5 = hashlib.md5(np.round(np.asarray(Xr, float), 6).tobytes()).hexdigest()[:8]
            for solver in ("newton-cg", "lbfgs", "liblinear"):
                m = LogisticRegression(C=1, solver=solver, random_state=0).fit(Xr, yr)
                p = m.predict_proba(Xt if hasattr(m, "feature_names_in_") else Xt.values)[:, 1]
                print(imblearn.__version__, sklearn.__version__, fmt, w, name, "" if name == "NA" else 1, solver,
                      int(m.n_iter_[0]), round(roc_auc_score(yt, p), 4), md5, sep=",", flush=True)
