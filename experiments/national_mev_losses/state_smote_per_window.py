"""Step 3 (Claude, 2026-12-16; read-only, no refits): do the RF SMOTE losses of the state-MEV
and placebo runs (H3.2) look like the national-MEV SMOTE pattern?

Per window, for RF with SM, SM_BL_1 and SM_BL_2 (and RF baseline/RU/RO for contrast): AUROC and
mean predicted PD of the state-MEV and placebo runs vs the no-MEV run (October
_archive/predictions_refactar), plus the national run for side-by-side reading.
Writes results/experiments/national_mev_losses/state_placebo_rf_per_window.csv and
state_placebo_rf_summary.csv. The gap check itself is smote_gap_check.py (variants state, placebo).

Run from the repo root:
    python experiments/national_mev_losses/state_smote_per_window.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/experiments/national_mev_losses"
D = ROOT / "dynamic_and_static/LR_RF_classification_scripts/classification_scripts/dynamic"
SAMP = ["baseline", "RU", "RO", "SM", "SM_BL_1", "SM_BL_2"]
SUFFIX = {"state": "_state_mev_pub", "placebo": "_state_mev_placebo_pub", "national": "_mev_per_loan_pub"}


def load(s, variant, k):
    if variant == "none":
        f = D / "_archive/predictions_refactar" / f"train_{k}_test_{k}_Random Forest_{s}_predictions.csv"
    else:
        f = D / "predictions_refactar" / f"train_{k}_test_{k}_Random Forest_{s}{SUFFIX[variant]}_predictions.csv"
    d = pd.read_csv(f)
    return d["test"].to_numpy(), d["pred_prob"].to_numpy()


def main():
    rows, pooled = [], []
    for s in SAMP:
        P = {v: [] for v in ["none", *SUFFIX]}
        Y = []
        for k in range(35):
            y0, p0 = load(s, "none", k)
            Y.append(y0); P["none"].append(p0)
            row = dict(sampler=s, window=k, default_rate=y0.mean(), auc_none=roc_auc_score(y0, p0), pd_none=p0.mean())
            for v in SUFFIX:
                y1, p1 = load(s, v, k)
                assert (y1 == y0).all(), (s, v, k)
                P[v].append(p1)
                row[f"auc_diff_{v}"] = roc_auc_score(y0, p1) - row["auc_none"]
                row[f"pd_{v}"] = p1.mean()
            rows.append(row)
        y = np.concatenate(Y)
        a0 = roc_auc_score(y, np.concatenate(P["none"]))
        pr = dict(sampler=s)
        for v in SUFFIX:
            pr[f"pooled_diff_{v}"] = roc_auc_score(y, np.concatenate(P[v])) - a0
        pooled.append(pr)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "state_placebo_rf_per_window.csv", index=False)
    agg = {"sd_pd_none": ("pd_none", "std")}
    for v in SUFFIX:
        agg[f"mean_win_diff_{v}"] = (f"auc_diff_{v}", "mean")
        agg[f"n_win_loss_gt_001_{v}"] = (f"auc_diff_{v}", lambda x: int((x < -0.01).sum()))
        agg[f"sd_pd_{v}"] = (f"pd_{v}", "std")
    g = r.groupby("sampler").agg(**agg).reset_index()
    out = pd.DataFrame(pooled).merge(g, on="sampler")
    out.to_csv(OUT / "state_placebo_rf_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(4).T.to_string())


if __name__ == "__main__":
    main()
