"""
Tests for experiments/auroc_tests/h1_h3_auroc_tests.py (H1.5, H1.6, H3.1, H3.2; rules of
16 December 2026). Synthetic data, except the last test, which compares the point estimates
(no bootstrap, no test) with scikit-learn on the real predictions.

Run: python experiments/tests/test_auroc_tests.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "auroc_tests"))
import h1_h3_auroc_tests as T  # noqa: E402

NW = T.N_WINDOWS


def _data(seed=0, strength=1.0, n_min=60, n_max=160, ties=True):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(n_min, n_max, NW)
    win = np.repeat(np.arange(NW), sizes)
    signal = rng.normal(size=len(win))
    y = (rng.random(len(win)) < 1 / (1 + np.exp(-(signal - 1)))).astype(int)
    return win, signal, y, rng


def _score(signal, strength, rng, ties=True, shift=0.0):
    z = strength * signal + rng.normal(size=len(signal)) + shift
    p = 1 / (1 + np.exp(-(z - 1)))
    return np.round(p, 2) if ties else p          # rounding creates many ties


def test_weighted_metrics_match_sklearn_on_duplicated_data():
    win, signal, y, rng = _data(1)
    p = _score(signal, 1.0, rng)
    C = np.vstack([np.ones(NW), T.H.window_draws(NW, 6, 935)])
    parts, rparts = T.auc_parts(y, p, win), T.recall_parts(y, p, win)
    got_auc, got_mwa = T.pooled_auc(parts, C), T.mean_window_auc(parts, C)
    got_rec, got_ap = T.pooled_recall(rparts, C), T.pooled_ap(y, p, win, C, chunk=4)
    for b, c in enumerate(C):
        idx = np.concatenate([np.nonzero(win == w)[0] for w in range(NW) for _ in range(int(c[w]))])
        yy, pp = y[idx], p[idx]
        assert abs(got_auc[b] - roc_auc_score(yy, pp)) < 1e-12, b
        assert abs(got_rec[b] - recall_score(yy, (pp >= 0.5).astype(int))) < 1e-12, b
        assert abs(got_ap[b] - average_precision_score(yy, pp)) < 1e-12, (b, got_ap[b], average_precision_score(yy, pp))
        per = [roc_auc_score(y[win == w], p[win == w]) for w in range(NW) for _ in range(int(c[w]))]
        assert abs(got_mwa[b] - np.mean(per)) < 1e-12, b
    print("  weighted AUROC, mean per-window AUROC, recall, PR-AUC == scikit-learn on duplicated windows (7 draws)")


def test_draws_are_h3_3_draws():
    w = T.H.window_draws(NW, T.N_BOOT, T.SEED)
    assert w.shape == (1000, NW) and (w.sum(axis=1) == NW).all()
    assert np.array_equal(w, T.H.window_draws(NW, 1000, 935))
    print("  draw matrix: H3.3 window_draws(35, 1000, seed 935), every row sums to 35")


def _h3_runs(n_boot, lr_state_gain=True, lr_placebo_gain=False, rf_national_loss=True):
    win, signal, y, rng = _data(2, n_min=150, n_max=250)
    wmat = np.vstack([np.ones(NW), T.H.window_draws(NW, n_boot, 935)])
    base = {m: _score(signal, 1.0, np.random.default_rng(10 + i), ties=False) for i, m in enumerate(T.MODELS)}
    strong = _score(signal, 3.0, np.random.default_rng(99), ties=False)
    weak = _score(signal, 0.0, np.random.default_rng(98), ties=False)
    auc, mwa = {}, {}
    for m in T.MODELS:
        for s in T.SAMPLERS:
            runs = {"none": base[m], "national": base[m], "state": base[m], "placebo": base[m]}
            if m == "LR" and lr_state_gain:
                runs["state"] = strong
            if m == "LR" and lr_placebo_gain:
                runs["placebo"] = strong
            if m == "RF" and rf_national_loss:
                runs["national"] = weak
            for v, p in runs.items():
                parts = T.auc_parts(y, p, win)
                auc[(m, s, v)], mwa[(m, s, v)] = T.pooled_auc(parts, wmat), T.mean_window_auc(parts, wmat)
    return T.h3_tests(auc, mwa, n_boot)


def test_known_gain_and_no_difference_h3():
    t, sec, dec = _h3_runs(200)
    assert len(t[t.family == "H3.1"]) == 18 and len(t[t.family == "H3.2"]) == 36
    d = dec.set_index(["hypothesis", "model"])
    # known gain: LR state MEVs much better, placebo identical to no-MEV
    lr_state = t[(t.model == "LR") & (t.variant == "state")]
    assert (lr_state.direction == "gain").all() and lr_state.significant.all() and (lr_state.p_boot == 1 / 200).all()
    assert d.loc[("H3.2", "LR"), "supported"] and d.loc[("H3.2", "LR"), "n_sig_gain"] == 6
    # no difference: identical runs give exactly 0, p = 1, q = 1, not significant
    same = t[(t.model != "LR") & (t.variant != "national")]
    assert (same.estimate == 0).all() and (same.p_boot == 1).all() and (same.q_bh == 1).all() and not same.significant.any()
    assert not d.loc[("H3.2", "RF"), "supported"] and not d.loc[("H3.2", "MLP"), "supported"]
    # a significant loss is reported but never supports
    assert d.loc[("H3.1", "RF"), "n_sig_loss"] == 6 and not d.loc[("H3.1", "RF"), "supported"]
    assert not dec[dec.hypothesis == "H3.1"].supported.any()
    assert (t.n_nan_draws == 0).all() and (sec.n_nan_draws == 0).all()
    assert len(sec) == 54 + 18
    # a significant placebo gain blocks H3.2
    _, _, dec2 = _h3_runs(200, lr_placebo_gain=True)
    assert not dec2.set_index(["hypothesis", "model"]).loc[("H3.2", "LR"), "supported"]
    print("  H3: known gain found and supported; identical runs p = 1; loss reported, not supporting; placebo gain blocks")


def test_same_quality_runs_not_significant():
    win, signal, y, _ = _data(3, n_min=150, n_max=250)
    wmat = np.vstack([np.ones(NW), T.H.window_draws(NW, 1000, 935)])
    a = T.pooled_auc(T.auc_parts(y, _score(signal, 1.0, np.random.default_rng(5), ties=False), win), wmat)
    b = T.pooled_auc(T.auc_parts(y, _score(signal, 1.0, np.random.default_rng(6), ties=False), win), wmat)
    r = T.test_row(b - a, 1000)
    assert r["p_boot"] > 0.05 and r["ci_low"] < 0 < r["ci_high"], r
    print(f"  two runs of equal quality, different noise: p = {r['p_boot']:.3f}, 95% interval covers 0")


def _h1(n_boot, auroc_drop=False):
    win, signal, y, _ = _data(4, n_min=150, n_max=250)
    wmat = np.vstack([np.ones(NW), T.H.window_draws(NW, n_boot, 935)])
    base = _score(signal, 1.0, np.random.default_rng(20), ties=False)
    s1, s2 = {}, {}
    for i, arm in enumerate(T.H1_ARMS):
        if arm == "SM":       # better ranking and probabilities shifted up: recall and PR-AUC rise
            p = _score(signal, 0.2 if auroc_drop else 3.0, np.random.default_rng(21), ties=False, shift=1.5)
        else:
            p = base
        s1[arm] = dict(auc=T.pooled_auc(T.auc_parts(y, p, win), wmat),
                       recall=T.pooled_recall(T.recall_parts(y, p, win), wmat), ap=T.pooled_ap(y, p, win, wmat))
        p2 = _score(signal, 3.0, np.random.default_rng(22), ties=False) if arm == "RO" else p
        s2[arm] = dict(auc=T.pooled_auc(T.auc_parts(y, p2, win), wmat))
    return T.h1_tests(s1, s2, n_boot)


def test_known_gain_and_margin_h1():
    h15, h15_auc, h16, dec = _h1(200)
    d = dec.set_index("hypothesis")
    assert len(h15) == 12 and len(h16) == 7
    assert d.loc["H1.5", "supported"] and d.loc["H1.5", "detail"] == "SM"
    assert d.loc["H1.6", "supported"] and d.loc["H1.6", "n_sig_gain"] == 1
    assert (h16[h16.arm != "RO"].p_boot == 1).all()
    # recall rises but ranking collapses: the AUROC margin must reject it
    h15b, h15b_auc, _, dec_b = _h1(200, auroc_drop=True)
    sm = h15b[h15b.arm == "SM"]
    lo = float(h15b_auc.loc[h15b_auc.arm == "SM", "ci_low"].iloc[0])
    assert lo < T.AUROC_MARGIN, lo
    assert not dec_b.set_index("hypothesis").loc["H1.5", "supported"], sm
    print("  H1.5: known gain supported; AUROC margin rejects a configuration whose ranking collapses;"
          " H1.6: one known gain, identical runs p = 1")


def test_point_estimates_match_sklearn_on_real_predictions():
    script = HERE.parents[1] / "auroc_tests" / "h1_h3_auroc_tests.py"
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, str(script), "--check-points", "--out", tmp],
                           capture_output=True, text=True)
        print("\n".join("    " + x for x in r.stdout.strip().splitlines()))
        assert r.returncode == 0, r.stderr[-2000:]
    print("  real predictions: point estimates == scikit-learn")


if __name__ == "__main__":
    fns = [test_draws_are_h3_3_draws, test_weighted_metrics_match_sklearn_on_duplicated_data,
           test_known_gain_and_no_difference_h3, test_same_quality_runs_not_significant,
           test_known_gain_and_margin_h1, test_point_estimates_match_sklearn_on_real_predictions]
    for f in fns:
        print(f.__name__)
        f()
    print(f"ALL {len(fns)} AUROC-TEST TESTS PASSED")
