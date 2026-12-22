"""
Tests for H1.5, H1.6, H3.1 and H3.2 (rules set 16 December 2026 in
dissertation/design/research_design.tex, after the point estimates had been seen: exploratory).

Common to all tests
  * Metrics on the concatenated predictions of the 35 test windows (173,500 loans).
  * Paired cluster bootstrap over the 35 windows with the SAME draw matrix as H3.3:
    h3_3_calibration_by_state_group.window_draws(35, 1000, seed 935); row 0 = all ones = the point
    estimate, rows 1..1000 = the draws. A window drawn m times enters every pooled metric with weight m
    (full weight, exactly as if its loans were copied m times).
  * Two-sided percentile p = 2 min(P(r <= 0), P(r >= 0)), floored at 1/1000 (H3.3's p_two_sided);
    Benjamini-Hochberg (H3.3's bh); 95% percentile intervals. NaN draws are counted per test.

H3.1  national-MEV minus no-MEV pooled AUROC, 3 models x 6 samplers = 18 tests, one BH family.
      Supported per model if at least one difference is a gain (point > 0) with q < 0.05.
H3.2  state-MEV minus no-MEV and placebo minus no-MEV pooled AUROC, 36 tests, one BH family.
      Supported per model if at least one state-MEV gain has q < 0.05 and no placebo gain has q < 0.05.
      Significant losses are reported (columns direction, significant).
      Secondary, unadjusted, not deciding support: mean per-window AUROC difference for each of the
      54 tests; state minus placebo pooled AUROC per model and sampler (18).
      No-MEV runs: the same as H3.3 (LR/RF October _archive/predictions_refactar; MLP gpu2026 Step 2).
H1.5  MLP gpu2026 Step 1: each of the six configurations with imbalance handling (class_weight, RU,
      RO, SM, SM_BL_1, SM_BL_2) minus Step 1 baseline, on recall at 0.5 (p >= 0.5, as in
      mlp_pipeline/metrics.py) and PR-AUC (average precision, scikit-learn definition): 12 tests, one
      BH family. Supported if one configuration improves both with q < 0.05 and the lower bound of the
      95% interval of its AUROC difference (unadjusted) is above -0.005.
H1.6  MLP gpu2026 Step 2 minus Step 1, same configuration, pooled AUROC, 7 tests, one BH family.
      Supported if at least one configuration has a gain with q < 0.05.

How the weighted metrics are computed (exact, no copies made)
  * AUROC: per run a 35 x 35 matrix A[w, v] = sum over defaults in window w of (non-defaults in
    window v with a lower score + 0.5 x ties). With window weights c, pooled AUROC =
    c'Ac / ((c.P)(c.N)), P / N = defaults / non-defaults per window; per-window AUROC = A[w,w]/(P_w N_w).
  * Recall at 0.5: c.TP / c.P.
  * PR-AUC: per-window cumulative TP and FP counts at each distinct score (descending); weighted
    totals by matrix product, then sum over thresholds of (recall step) x precision.
  The synthetic tests check every one against scikit-learn on explicitly duplicated data.

Run from the repo root:
    python experiments/auroc_tests/h1_h3_auroc_tests.py                 # the real bootstrap
    python experiments/auroc_tests/h1_h3_auroc_tests.py --check-points  # point estimates vs sklearn only
Outputs: results/experiments/auroc_tests/
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "state_calibration"))
import check_prediction_alignment as A  # noqa: E402
import h3_3_calibration_by_state_group as H  # noqa: E402

REPO = H.REPO
OUT = REPO / "results" / "experiments" / "auroc_tests"
N_WINDOWS = H.N_WINDOWS
N_BOOT, SEED = 1000, 935
SAMPLERS = H.SAMPLERS                       # baseline, RU, RO, SM, SM_BL_1, SM_BL_2
MODELS = H.MODELS                           # LR, RF, MLP
H1_ARMS = ["baseline", "class_weight", "RU", "RO", "SM", "SM_BL_1", "SM_BL_2"]
H3_VARIANTS = {"none": "", "national": "_mev_per_loan_pub", "state": "_state_mev_pub",
               "placebo": "_state_mev_placebo_pub"}
MLP_H3_STEPS = {"none": "step2_optuna", "national": "step3_national_mev_pub",
                "state": "step4a_state_mev_pub", "placebo": "step4a_state_mev_placebo_pub"}
AP_CHUNK = 50                               # draws per matrix product in the PR-AUC bootstrap
AUROC_MARGIN = -0.005                       # H1.5 AUROC margin (lower 95% bound must be above)


# --------------------------------------------------------------------------
# Weighted metrics under window multiplicities
# --------------------------------------------------------------------------
def auc_parts(y, p, win, n_windows=N_WINDOWS):
    """(A, P, N): A[w, v] = sum over positives of window w of (#negatives of window v with lower
    score + 0.5 #ties); P, N = positives / negatives per window."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, float)
    win = np.asarray(win)
    P = np.bincount(win[y], minlength=n_windows).astype(float)
    N = np.bincount(win[~y], minlength=n_windows).astype(float)
    sp, wp = p[y], win[y]
    Am = np.zeros((n_windows, n_windows))
    for v in range(n_windows):
        neg = np.sort(p[~y & (win == v)])
        if len(neg) == 0:
            continue
        lo = np.searchsorted(neg, sp, "left")
        hi = np.searchsorted(neg, sp, "right")
        Am[:, v] = np.bincount(wp, weights=lo + 0.5 * (hi - lo), minlength=n_windows)
    return Am, P, N


def pooled_auc(parts, C):
    """Pooled AUROC for each row of C (n_draws x n_windows window multiplicities)."""
    Am, P, N = parts
    C = np.atleast_2d(C)
    num = np.einsum("bw,wv,bv->b", C, Am, C)
    den = (C @ P) * (C @ N)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def mean_window_auc(parts, C):
    """Mean per-window AUROC; a window drawn m times counts m times. Windows without both classes
    are left out of the mean (none in the real data)."""
    Am, P, N = parts
    C = np.atleast_2d(C)
    with np.errstate(invalid="ignore", divide="ignore"):
        aw = np.diag(Am) / (P * N)
    ok = np.isfinite(aw)
    num = C[:, ok] @ aw[ok]
    den = C[:, ok].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def recall_parts(y, p, win, threshold=0.5, n_windows=N_WINDOWS):
    y = np.asarray(y).astype(bool)
    tp = np.bincount(np.asarray(win)[y & (np.asarray(p, float) >= threshold)], minlength=n_windows).astype(float)
    P = np.bincount(np.asarray(win)[y], minlength=n_windows).astype(float)
    return tp, P


def pooled_recall(parts, C):
    tp, P = parts
    C = np.atleast_2d(C)
    den = C @ P
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (C @ tp) / den, np.nan)


def pooled_ap(y, p, win, C, n_windows=N_WINDOWS, chunk=AP_CHUNK):
    """Average precision (scikit-learn definition: sum over distinct thresholds of
    (R_t - R_{t-1}) x P_t) for each row of C."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, float)
    win = np.asarray(win)
    order = np.argsort(-p, kind="mergesort")
    ps, ys, ws = p[order], y[order], win[order]
    last = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]       # last index of each distinct score
    TPm = np.empty((n_windows, len(last)))
    FPm = np.empty((n_windows, len(last)))
    for w in range(n_windows):
        m = ws == w
        TPm[w] = np.cumsum(ys & m)[last]
        FPm[w] = np.cumsum(~ys & m)[last]
    C = np.atleast_2d(C)
    out = np.empty(len(C))
    for i in range(0, len(C), chunk):
        c = C[i:i + chunk]
        tp = c @ TPm
        fp = c @ FPm
        ptot = tp[:, -1:]
        with np.errstate(invalid="ignore", divide="ignore"):
            prec = tp / (tp + fp)
            prec = np.where(tp + fp > 0, prec, 0.0)
            d_rec = np.diff(np.c_[np.zeros(len(c)), tp], axis=1) / ptot
            out[i:i + chunk] = np.where(ptot[:, 0] > 0, (d_rec * prec).sum(axis=1), np.nan)
    return out


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def test_row(diff, n_boot):
    """Point (row 0), interval, p and NaN count of a (n_boot + 1) vector of differences."""
    r = diff[1:]
    return dict(estimate=float(diff[0]), ci_low=float(np.nanpercentile(r, 2.5)),
                ci_high=float(np.nanpercentile(r, 97.5)), p_boot=H.p_two_sided(r, n_boot),
                n_nan_draws=int(np.isnan(r).sum()))


def add_bh(df):
    df = df.copy()
    df["q_bh"] = H.bh(df["p_boot"].to_numpy())
    df["significant"] = df["q_bh"] < 0.05
    df["direction"] = np.where(df["estimate"] > 0, "gain", np.where(df["estimate"] < 0, "loss", "none"))
    return df


def h3_tests(auc, mwa, n_boot):
    """auc / mwa: {(model, sampler, variant): (n_boot+1) pooled / mean per-window AUROC}."""
    rows, sec = [], []
    for model in MODELS:
        for s in SAMPLERS:
            base = (model, s, "none")
            for v in ("national", "state", "placebo"):
                key = (model, s, v)
                rows.append(dict(family="H3.1" if v == "national" else "H3.2", model=model, sampler=s,
                                 variant=v, **test_row(auc[key] - auc[base], n_boot)))
                sec.append(dict(kind="mean_per_window_auroc", model=model, sampler=s, variant=v,
                                **test_row(mwa[key] - mwa[base], n_boot)))
            sec.append(dict(kind="state_minus_placebo_pooled_auroc", model=model, sampler=s, variant="state-placebo",
                            **test_row(auc[(model, s, "state")] - auc[(model, s, "placebo")], n_boot)))
    t = pd.DataFrame(rows)
    t = pd.concat([add_bh(t[t.family == "H3.1"]), add_bh(t[t.family == "H3.2"])], ignore_index=True)
    sec = pd.DataFrame(sec)
    sec["p_unadjusted"] = sec.pop("p_boot")
    dec = []
    for model in MODELS:
        n = t[(t.family == "H3.1") & (t.model == model)]
        dec.append(dict(hypothesis="H3.1", model=model, n_tests=len(n),
                        n_sig_gain=int((n.significant & (n.direction == "gain")).sum()),
                        n_sig_loss=int((n.significant & (n.direction == "loss")).sum()),
                        n_placebo_sig_gain=np.nan, n_placebo_sig_loss=np.nan,
                        supported=bool((n.significant & (n.direction == "gain")).any())))
        st = t[(t.family == "H3.2") & (t.model == model) & (t.variant == "state")]
        pl = t[(t.family == "H3.2") & (t.model == model) & (t.variant == "placebo")]
        sg = int((st.significant & (st.direction == "gain")).sum())
        pg = int((pl.significant & (pl.direction == "gain")).sum())
        dec.append(dict(hypothesis="H3.2", model=model, n_tests=len(st) + len(pl), n_sig_gain=sg,
                        n_sig_loss=int((st.significant & (st.direction == "loss")).sum()),
                        n_placebo_sig_gain=pg,
                        n_placebo_sig_loss=int((pl.significant & (pl.direction == "loss")).sum()),
                        supported=bool(sg > 0 and pg == 0)))
    return t, sec, pd.DataFrame(dec)


def h1_tests(step1, step2, n_boot):
    """step1 / step2: {arm: {"auc": ..., "recall": ..., "ap": ...}} vectors of length n_boot+1."""
    rows = []
    for arm in H1_ARMS[1:]:
        for metric in ("recall_at_0.5", "pr_auc"):
            k = "recall" if metric == "recall_at_0.5" else "ap"
            rows.append(dict(family="H1.5", arm=arm, metric=metric,
                             **test_row(step1[arm][k] - step1["baseline"][k], n_boot)))
    h15 = add_bh(pd.DataFrame(rows))
    auc_rows = [dict(arm=arm, metric="auroc_unadjusted", **test_row(step1[arm]["auc"] - step1["baseline"]["auc"], n_boot))
                for arm in H1_ARMS[1:]]
    h15_auc = pd.DataFrame(auc_rows)
    h16 = add_bh(pd.DataFrame([dict(family="H1.6", arm=arm, metric="auroc",
                                    **test_row(step2[arm]["auc"] - step1[arm]["auc"], n_boot)) for arm in H1_ARMS]))
    passing = []
    for arm in H1_ARMS[1:]:
        x = h15[h15.arm == arm]
        both = bool((x.significant & (x.direction == "gain")).all() and len(x) == 2)
        lo = float(h15_auc.loc[h15_auc.arm == arm, "ci_low"].iloc[0])
        if both and lo > AUROC_MARGIN:
            passing.append(arm)
    dec = pd.DataFrame([
        dict(hypothesis="H1.5", n_tests=len(h15), n_sig_gain=int((h15.significant & (h15.direction == "gain")).sum()),
             n_sig_loss=int((h15.significant & (h15.direction == "loss")).sum()),
             supported=bool(passing), detail=",".join(passing)),
        dict(hypothesis="H1.6", n_tests=len(h16), n_sig_gain=int((h16.significant & (h16.direction == "gain")).sum()),
             n_sig_loss=int((h16.significant & (h16.direction == "loss")).sum()),
             supported=bool((h16.significant & (h16.direction == "gain")).any()), detail="")])
    return h15, h15_auc, h16, dec


# --------------------------------------------------------------------------
# Real predictions
# --------------------------------------------------------------------------
def h3_files():
    files = {}
    for clf, model in H.CLASSIFIERS.items():
        for s in SAMPLERS:
            for v, suf in H3_VARIANTS.items():
                f = H._lrrf_files(clf, s + suf)
                if sorted(f) != list(range(N_WINDOWS)):
                    raise SystemExit(f"incomplete run {model} {s} {v}: {len(f)} windows")
                files[(model, s, v)] = [f[k] for k in range(N_WINDOWS)]
    root = H.MLP_ROOT / "mlp_experiments_gpu2026"
    for s in SAMPLERS:
        for v, step in MLP_H3_STEPS.items():
            files[("MLP", s, v)] = [root / step / s / f"window_{k}" / "final_test_predictions.csv"
                                    for k in range(N_WINDOWS)]
    return files


def h1_files():
    root = H.MLP_ROOT / "mlp_experiments_gpu2026"
    return {(step, arm): [root / folder / arm / f"window_{k}" / "final_test_predictions.csv" for k in range(N_WINDOWS)]
            for step, folder in (("step1", "step1_sampling"), ("step2", "step2_optuna")) for arm in H1_ARMS}


def load_all(out_dir):
    f3, f1 = h3_files(), h1_files()
    missing = [str(f) for fl in list(f3.values()) + list(f1.values()) for f in fl if not Path(f).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} prediction files missing, e.g. {missing[:3]}")
    allf = {**{("H3",) + k: v for k, v in f3.items()}, **{("H1",) + k: v for k, v in f1.items()}}
    # alignment check on every file first (H3.3's guard; stops on any FAIL)
    A.require_aligned(sorted({f for fl in allf.values() for f in fl}),
                      Path(out_dir) / "alignment" / "alignment_auroc_test_inputs.csv")
    y = H.load_labels()
    win = np.concatenate([np.full(len(pd.read_csv(H.G.TEST_DIR / f"test_{k}.csv", usecols=["loan_status"])), k)
                          for k in range(N_WINDOWS)])
    preds = {}
    for key, files in allf.items():
        yc, pc = (("y_Actual", "y_Predicted_probability") if Path(files[0]).name == A.MLP_NAME
                  else ("test", "pred_prob"))
        d = [pd.read_csv(f, usecols=[yc, pc]) for f in files]
        yy = np.concatenate([x[yc].to_numpy(float) for x in d])
        if len(yy) != len(y) or not np.array_equal(yy, y):
            raise SystemExit(f"labels of {key} differ from the test files")
        preds[key] = np.concatenate([x[pc].to_numpy(float) for x in d])
    return y.astype(int), win, preds


def check_points(y, win, preds):
    """Row-0 (all-ones) estimates vs scikit-learn on the concatenated predictions."""
    from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
    one = np.ones((1, N_WINDOWS))
    rows = []
    for key, p in preds.items():
        parts = auc_parts(y, p, win)
        r = dict(run="/".join(key), auroc_diff=abs(pooled_auc(parts, one)[0] - roc_auc_score(y, p)),
                 mean_window_auroc_diff=abs(mean_window_auc(parts, one)[0]
                                            - np.mean([roc_auc_score(y[win == k], p[win == k]) for k in range(N_WINDOWS)])))
        if key[0] == "H1" and key[1] == "step1":
            r["recall_diff"] = abs(pooled_recall(recall_parts(y, p, win), one)[0] - recall_score(y, (p >= 0.5).astype(int)))
            r["pr_auc_diff"] = abs(pooled_ap(y, p, win, one)[0] - average_precision_score(y, p))
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-points", action="store_true",
                    help="only compare the point estimates with scikit-learn (no bootstrap, no test)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    y, win, preds = load_all(out)
    print(f"{len(y):,} test loans, {len(preds)} runs loaded in {time.time() - t0:.0f} s")
    if a.check_points:
        c = check_points(y, win, preds)
        c.to_csv(out / "point_estimate_check.csv", index=False)
        worst = c.drop(columns="run").max()
        print("max |ours - scikit-learn| over all runs:\n" + worst.to_string())
        ok = bool((worst.fillna(0) < 1e-10).all())
        print("POINT ESTIMATES:", "PASS" if ok else "FAIL")
        return 0 if ok else 1

    wmat = np.vstack([np.ones(N_WINDOWS), H.window_draws(N_WINDOWS, N_BOOT, SEED)])
    auc, mwa, h1 = {}, {}, {"step1": {}, "step2": {}}
    for key, p in preds.items():
        parts = auc_parts(y, p, win)
        if key[0] == "H3":
            auc[key[1:]] = pooled_auc(parts, wmat)
            mwa[key[1:]] = mean_window_auc(parts, wmat)
        else:
            d = {"auc": pooled_auc(parts, wmat)}
            if key[1] == "step1":
                d["recall"] = pooled_recall(recall_parts(y, p, win), wmat)
                d["ap"] = pooled_ap(y, p, win, wmat)
            h1[key[1]][key[2]] = d
    t3, sec, d3 = h3_tests(auc, mwa, N_BOOT)
    h15, h15_auc, h16, d1 = h1_tests(h1["step1"], h1["step2"], N_BOOT)
    t3.to_csv(out / "h3_1_h3_2_tests.csv", index=False)
    sec.to_csv(out / "h3_secondary.csv", index=False)
    h15.to_csv(out / "h1_5_tests.csv", index=False)
    h15_auc.to_csv(out / "h1_5_auroc_margin.csv", index=False)
    h16.to_csv(out / "h1_6_tests.csv", index=False)
    dec = pd.concat([d1, d3], ignore_index=True)
    dec.to_csv(out / "decision.csv", index=False)
    n_nan = {"H3.1/H3.2": int(t3.n_nan_draws.sum()), "H3 secondary": int(sec.n_nan_draws.sum()),
             "H1.5": int(h15.n_nan_draws.sum() + h15_auc.n_nan_draws.sum()), "H1.6": int(h16.n_nan_draws.sum())}
    print("NaN bootstrap draws:", n_nan)
    if any(n_nan.values()):
        print("WARNING: some tests have NaN draws; their p-values use fewer than 1000 draws (see n_nan_draws).")
    print(dec.to_string(index=False))
    print(f"Written to {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
