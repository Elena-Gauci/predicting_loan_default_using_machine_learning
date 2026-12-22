"""
Tests for H4.3: do the state MEVs (arm D) improve on the borrower features (arm A) and on the national
MEVs (arm C) in the resolved temporal holdout, while the placebo does not?

Rule: dissertation/design/research_design.tex, "Test for H4.3", set 16 December 2026 before any arm D result.
  * No resampling, default target, pooled test set (January to November 2013), per model.
  * Statistic: pooled AUROC difference D - A, D - C and D_placebo - A: 5 models x 3 = 15 tests, ONE
    Benjamini-Hochberg family.
  * Paired cluster bootstrap over the 11 test issue months, 1,000 resamples, seed 935, with the same draws
    as experiments/common/bootstrap.py, so the intervals equal those in <run>/rq4/comparisons.csv (checked here).
  * Two-sided percentile p = 2 min(P(r <= 0), P(r >= 0)), floored at 1/1000.
  * Supported, per model, if D - A and D - C are both gains with q < 0.05 and D_placebo - A is not a gain
    with q < 0.05.
D - D_placebo is reported without a correction and does not decide support.

Run from the repo root (reads <run>/predictions/default/<model>_none_<arm>.csv):
    python experiments/auroc_tests/h4_3_tests.py --run 20261209T094002Z_5b50f98
Outputs: results/experiments/auroc_tests/h4_3_tests.csv, h4_3_secondary.csv, h4_3_decision.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import h1_h3_auroc_tests as T  # noqa: E402  (auc_parts, pooled_auc, test_row, add_bh: same functions as H3.1/H3.2)

REPO = HERE.parents[2]
RESOLVED = REPO / "results" / "experiments" / "resolved_holdout"
OUT = REPO / "results" / "experiments" / "auroc_tests"
MODELS = ["LR", "RF", "XGBoost", "LightGBM", "MLP"]
TESTS = [("D", "A"), ("D", "C"), ("D_placebo", "A")]     # the 15 tests (per model)
SECONDARY = [("D", "D_placebo")]                         # reported only
N_BOOT, SEED = 1000, 935


def month_draws(months):
    """(month index per loan, draw matrix). Row 0 = all ones = the point estimate; rows 1..N_BOOT = how often
    each month is drawn, in the same random sequence as experiments/common/bootstrap.py."""
    uniq, idx = np.unique(months, return_inverse=True)
    rng = np.random.default_rng(SEED)
    C = np.ones((N_BOOT + 1, len(uniq)))
    for i in range(1, N_BOOT + 1):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        C[i] = (drawn[:, None] == uniq[None, :]).sum(axis=0)
    return idx, C


def main():
    ap = argparse.ArgumentParser(description="H4.3 tests (resolved holdout, state MEVs).")
    ap.add_argument("--run", default="20261209T094002Z_5b50f98", help="run folder name")
    ap.add_argument("--pred-dir", type=Path, help="folder with the prediction files (default: <run>/predictions/default)")
    args = ap.parse_args()
    run = RESOLVED / args.run
    pred = args.pred_dir or run / "predictions" / "default"

    auc, ref, C, idx = {}, None, None, None
    for m in MODELS:
        for a in ("A", "C", "D", "D_placebo"):
            df = pd.read_csv(pred / f"{m}_none_{a}.csv")
            key = (df["id"].to_numpy(), df["y_default"].to_numpy())
            if ref is None:
                ref = key
                months = pd.to_datetime(df["issue_d"], format="%b-%Y").dt.strftime("%Y-%m").to_numpy()
                idx, C = month_draws(months)
                assert C.shape[1] == 11, f"expected 11 test months, found {C.shape[1]}"
            # Paired test: every file must hold the same loans in the same order
            assert np.array_equal(key[0], ref[0]) and np.array_equal(key[1], ref[1]), f"{m} {a}: rows not aligned"
            y, p = key[1].astype(int), df["y_proba"].to_numpy()
            auc[(m, a)] = T.pooled_auc(T.auc_parts(y, p, idx, n_windows=C.shape[1]), C)
            assert abs(auc[(m, a)][0] - roc_auc_score(y, p)) < 1e-10, f"{m} {a}: AUROC differs from scikit-learn"

    def rows(pairs):
        return pd.DataFrame([dict(family="H4.3", model=m, comparison=f"{hi} - {lo}",
                                  **T.test_row(auc[(m, hi)] - auc[(m, lo)], N_BOOT)) for m in MODELS for hi, lo in pairs])

    tests = T.add_bh(rows(TESTS))                        # one family of 15
    sec = rows(SECONDARY).rename(columns={"p_boot": "p_unadjusted"})

    # Check: estimates and intervals must equal those of evaluate.py for the same run
    comp = pd.read_csv(run / "rq4" / "comparisons.csv")
    comp = comp[comp["sampler"] == "none"].set_index(["model", "comparison"])
    for r in pd.concat([tests, sec]).itertuples():
        c = comp.loc[(r.model, r.comparison)]
        assert np.allclose([r.estimate, r.ci_low, r.ci_high],
                           [c["d_auroc"], c["d_auroc_ci_low"], c["d_auroc_ci_high"]], atol=1e-9), \
            f"{r.model} {r.comparison}: differs from comparisons.csv"

    dec = []
    for m in MODELS:
        t = tests[tests["model"] == m].set_index("comparison")
        gain = (t["significant"] & (t["direction"] == "gain")).to_dict()
        dec.append(dict(hypothesis="H4.3", model=m, gain_vs_A=gain["D - A"], gain_vs_C=gain["D - C"],
                        placebo_gain_vs_A=gain["D_placebo - A"],
                        supported=gain["D - A"] and gain["D - C"] and not gain["D_placebo - A"]))
    dec = pd.DataFrame(dec)

    OUT.mkdir(parents=True, exist_ok=True)
    tests.to_csv(OUT / "h4_3_tests.csv", index=False)
    sec.to_csv(OUT / "h4_3_secondary.csv", index=False)
    dec.to_csv(OUT / "h4_3_decision.csv", index=False)
    print(tests.round(5).to_string(index=False), "\n\n", sec.round(5).to_string(index=False), "\n\n", dec.to_string(index=False))


if __name__ == "__main__":
    main()
