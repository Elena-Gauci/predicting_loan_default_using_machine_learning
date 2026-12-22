"""National-MEV losses, Part B item 4, extended to the state and placebo inputs
(Claude, 2026-12-16; read-only: resampling only, no model is fitted).

How SMOTE / Borderline-SMOTE treat the MEV columns of one window's training file:
  * share of synthetic defaults whose MEV vector matches no real (training) row's MEV vector;
  * the "gaps": for each MEV and each test value that lies strictly inside the training range but
    was never seen in training, the training rows (after resampling) strictly between the two real
    training values that bracket it, and the share of those rows that are defaults
    (real rows can never lie there, so these are synthetic defaults only);
  * how many test loan-MEV values fall in such gaps.

Settings: sampling_strategy=1.0, k_neighbors=5 (imblearn default), random_state=1 as in
config.SAMPLERS. The grid-search winners are not on the laptop, so they are assumed, not read.
Features are unscaled, as in the LR/RF pipeline (no scaler in run_experiment.py).

Run from the repo root (variant: national | state | placebo; windows comma-separated):
    python experiments/national_mev_losses/smote_gap_check.py national 4,10,22,32
Writes results/experiments/national_mev_losses/smote_gaps_<variant>.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, BorderlineSMOTE

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/experiments/national_mev_losses"
LRRF = ROOT / "dynamic_and_static/LR_RF_classification_scripts/classification_scripts"
sys.path.insert(0, str(LRRF))
from non_feature_cols import drop_non_feature_cols  # noqa: E402

NATIONAL = ["UNRATE", "CPIAUCSL", "CSUSHPISA", "UMCSENT", "FEDFUNDS", "GDPC1", "INDPRO", "USEPUINDXM",
            "TB3MS", "NFCI", "SP500", "VIX", "RUSSELL2000"]
STATE = ["state_ur_diff", "state_sthpi_yoy", "state_phci_pct", "state_epu_s_dlog", "state_cpi_region_yoy"]
VARIANTS = {"national": ("data_mev_per_loan_pub", NATIONAL),
            "state": ("data_state_mev_pub", STATE),
            "placebo": ("data_state_mev_placebo_pub", STATE)}


def main(variant, windows):
    folder, mev = VARIANTS[variant]
    D = LRRF / "dynamic" / folder
    rows = []
    for k in windows:
        tr = pd.read_csv(D / f"train_{k}.csv")
        te = pd.read_csv(D / f"test_{k}.csv", usecols=mev)
        y = tr["loan_status"].astype(int)
        X = drop_non_feature_cols(tr.drop(columns=["loan_status"]))
        real_vectors = tr[mev].drop_duplicates().to_numpy()
        for name, smp in [("SM", SMOTE(random_state=1, sampling_strategy=1.0)),
                          ("SM_BL_1", BorderlineSMOTE(random_state=1, kind="borderline-1", sampling_strategy=1.0)),
                          ("SM_BL_2", BorderlineSMOTE(random_state=1, kind="borderline-2", sampling_strategy=1.0))]:
            Xr, yr = smp.fit_resample(X.values, y.values)
            Xr = pd.DataFrame(Xr, columns=X.columns)
            M = Xr.iloc[len(X):][mev].to_numpy()
            on_grid = np.zeros(len(M), bool)
            for i in range(0, len(M), 2000):   # chunked: state variants have many real vectors
                blk = M[i:i + 2000]
                on_grid[i:i + 2000] = (np.abs(blk[:, None, :] - real_vectors[None, :, :]) < 1e-9).all(axis=2).any(axis=1)
            gap_rows = gap_pos = test_in_gap = test_inside_unseen = 0
            for c in mev:
                vals = np.unique(tr[c].to_numpy())
                tv, tn = np.unique(te[c].to_numpy(), return_counts=True)
                for v, n in zip(tv, tn):
                    if v <= vals.min() or v >= vals.max() or np.isclose(vals, v).any():
                        continue
                    test_inside_unseen += int(n)
                    lo, hi = vals[vals < v].max(), vals[vals > v].min()
                    inside = ((Xr[c] > lo + 1e-12) & (Xr[c] < hi - 1e-12)).to_numpy()
                    gap_rows += int(inside.sum())
                    gap_pos += int(yr[inside].sum())
                    if inside.any():
                        test_in_gap += int(n)
            rows.append(dict(variant=variant, window=k, sampler=name, n_train=len(X),
                             train_months=tr["issue_d"].nunique(), n_real_mev_vectors=len(real_vectors),
                             n_pos_real=int(y.sum()), n_synthetic=len(M),
                             share_synthetic_mev_vector_not_real=float(1 - on_grid.mean()),
                             test_values_inside_range_unseen=test_inside_unseen,
                             test_values_in_occupied_gaps=test_in_gap,
                             n_test_loan_mev_values=len(te) * len(mev),
                             rows_in_gaps=gap_rows,
                             share_default_in_gaps=gap_pos / gap_rows if gap_rows else np.nan))
            print({k2: (round(v2, 4) if isinstance(v2, float) else v2) for k2, v2 in rows[-1].items()}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"smote_gaps_{variant}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")])
