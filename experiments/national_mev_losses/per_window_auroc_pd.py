"""National-MEV losses, Part B items 1 and 3 (Claude, 2026-12-16; read-only, no refits).

Per window: AUROC and mean predicted PD of the national-MEV run (H3.1) and the no-MEV run of the
same model and sampler (LR/RF no-MEV: October _archive/predictions_refactar; MLP: gpu2026 Step 2).
Writes natmev_per_window.csv and natmev_summary.csv (pooled vs mean per-window change, SD of mean PD).

Run from the repo root:
    python experiments/national_mev_losses/per_window_auroc_pd.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/experiments/national_mev_losses"
OUT.mkdir(parents=True, exist_ok=True)
D = ROOT / "dynamic_and_static/LR_RF_classification_scripts/classification_scripts/dynamic"
M = ROOT / "dynamic_and_static/ANN_classification_scripts/mlp_extension/mlp_experiments_gpu2026"
SAMP = ["baseline", "RU", "RO", "SM", "SM_BL_1", "SM_BL_2"]
CLF = {"LR": "Logistic Regression", "RF": "Random Forest"}


def load(model, s, variant, k):
    if model == "MLP":
        step = "step2_optuna" if variant == "none" else "step3_national_mev_pub"
        d = pd.read_csv(M / step / s / f"window_{k}" / "final_test_predictions.csv")
        return d["y_Actual"].to_numpy(), d["y_Predicted_probability"].to_numpy()
    if variant == "none":
        f = D / "_archive/predictions_refactar" / f"train_{k}_test_{k}_{CLF[model]}_{s}_predictions.csv"
    else:
        f = D / "predictions_refactar" / f"train_{k}_test_{k}_{CLF[model]}_{s}_mev_per_loan_pub_predictions.csv"
    d = pd.read_csv(f)
    return d["test"].to_numpy(), d["pred_prob"].to_numpy()


rows = []
pooled = []
for model in ["LR", "RF", "MLP"]:
    for s in SAMP:
        Y = {"none": [], "nat": []}
        P = {"none": [], "nat": []}
        for k in range(35):
            y0, p0 = load(model, s, "none", k)
            y1, p1 = load(model, s, "nat", k)
            assert len(y0) == len(y1) and (y0 == y1).all(), (model, s, k)
            Y["none"].append(y0); P["none"].append(p0); P["nat"].append(p1)
            rows.append(dict(model=model, sampler=s, window=k, n=len(y0), default_rate=y0.mean(),
                             auc_none=roc_auc_score(y0, p0), auc_nat=roc_auc_score(y0, p1),
                             pd_none=p0.mean(), pd_nat=p1.mean()))
        y = np.concatenate(Y["none"])
        a0 = roc_auc_score(y, np.concatenate(P["none"]))
        a1 = roc_auc_score(y, np.concatenate(P["nat"]))
        pooled.append(dict(model=model, sampler=s, pooled_none=a0, pooled_nat=a1, pooled_diff=a1 - a0))
        print(model, s, f"pooled diff {a1 - a0:+.4f}", flush=True)

r = pd.DataFrame(rows)
r["auc_diff"] = r.auc_nat - r.auc_none
r["pd_diff"] = r.pd_nat - r.pd_none
r.to_csv(OUT / "natmev_per_window.csv", index=False)
pl = pd.DataFrame(pooled)
g = r.groupby(["model", "sampler"]).agg(mean_win_diff=("auc_diff", "mean"), min_win_diff=("auc_diff", "min"),
                                         max_win_diff=("auc_diff", "max"),
                                         n_win_loss_gt_001=("auc_diff", lambda x: int((x < -0.01).sum())),
                                         n_win_gain=("auc_diff", lambda x: int((x > 0).sum())),
                                         sd_pd_none=("pd_none", "std"), sd_pd_nat=("pd_nat", "std"),
                                         mean_abs_pd_diff=("pd_diff", lambda x: x.abs().mean())).reset_index()
pl = pl.merge(g, on=["model", "sampler"])
pl.to_csv(OUT / "natmev_summary.csv", index=False)
pd.set_option("display.width", 250)
print(pl.round(4).to_string(index=False))
