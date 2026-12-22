"""National-MEV losses, Part B item 2 (Claude, 2026-12-16; read-only).

Per window and national MEV (dynamic/data_mev_per_loan_pub): training issue months, distinct
training values, training SD, test z-scores on the training mean/SD, share of test values outside
the training range or unseen. Flags |z| > 5 and zero SD. Note: for a column with one training
value the z-score here is huge or inf, but scikit-learn 1.3.0 (the VM pin) scales such columns by 1,
so it is not what the MLP sees.

Run from the repo root:
    python experiments/national_mev_losses/mev_drift_by_window.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/experiments/national_mev_losses"
OUT.mkdir(parents=True, exist_ok=True)
D = ROOT / "dynamic_and_static/LR_RF_classification_scripts/classification_scripts/dynamic/data_mev_per_loan_pub"
MEV = ["UNRATE", "CPIAUCSL", "CSUSHPISA", "UMCSENT", "FEDFUNDS", "GDPC1", "INDPRO", "USEPUINDXM", "TB3MS",
       "NFCI", "SP500", "VIX", "RUSSELL2000"]
rows = []
for k in range(35):
    tr = pd.read_csv(D / f"train_{k}.csv", usecols=MEV + ["issue_d"])
    te = pd.read_csv(D / f"test_{k}.csv", usecols=MEV + ["issue_d"])
    for c in MEV:
        mu, sd = tr[c].mean(), tr[c].std(ddof=0)
        z = (te[c] - mu) / sd if sd > 0 else pd.Series(np.inf, index=te.index)
        rows.append(dict(window=k, mev=c, train_months=tr.issue_d.nunique(), test_months=te.issue_d.nunique(),
                         train_first=tr.issue_d.min(), train_last=tr.issue_d.max(),
                         test_first=te.issue_d.min(), test_last=te.issue_d.max(),
                         n_distinct_train=tr[c].nunique(), n_distinct_test=te[c].nunique(),
                         train_min=tr[c].min(), train_max=tr[c].max(), train_mean=mu, train_sd=sd,
                         test_mean=te[c].mean(), z_min=z.min(), z_max=z.max(), max_abs_z=z.abs().max(),
                         frac_test_outside_range=float(((te[c] < tr[c].min()) | (te[c] > tr[c].max())).mean()),
                         frac_test_value_unseen=float((~te[c].isin(set(tr[c]))).mean())))
    print(k, flush=True)
r = pd.DataFrame(rows)
r["flag_z5"] = r.max_abs_z > 5
r["flag_sd0"] = r.train_sd == 0
r.to_csv(OUT / "natmev_drift.csv", index=False)
