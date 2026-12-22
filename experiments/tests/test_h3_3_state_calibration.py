"""
Tests for the H3.3 grouping and analysis code (design of 11 December 2026). SYNTHETIC predictions,
labels and loans only: no real prediction or outcome is read.

Run: python experiments/tests/test_h3_3_state_calibration.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "state_calibration"))
import check_prediction_alignment as A  # noqa: E402
import h3_3_groups as G  # noqa: E402
import h3_3_calibration_by_state_group as H  # noqa: E402

ALL_STATES = sorted(s for _, (_, sts) in H.DIVISIONS.items() for s in sts)


def test_condition_terciles_and_ties():
    x = np.repeat([-1.0, 0.0, 1.0], 50)
    g, info = G.condition_groups(x)
    assert info["rule"] == "terciles" and info["cuts"] == [-1.0, 0.0]
    for v in (-1.0, 0.0, 1.0):
        assert len(set(g[x == v])) == 1, "tied values split across groups"
    assert list(pd.Series(g).value_counts()[G.COND_TERCILE_LABELS]) == [50, 50, 50]
    # cut-point value goes to the lower group
    x = np.array([-2.0, -1.0, -1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0])
    g, info = G.condition_groups(x)
    assert (g[x == info["cuts"][0]] == G.COND_TERCILE_LABELS[0]).all()
    assert (g[x == info["cuts"][1]] == G.COND_TERCILE_LABELS[1]).all()


def test_condition_fallback_median():
    x = np.repeat([0.0, 1.0, 2.0], [80, 10, 10])          # terciles: middle group empty
    g, info = G.condition_groups(x)
    assert info["rule"] == "median" and info["cuts"] == [0.0]
    assert (g[x == 0.0] == "at or below median").all() and (g[x > 0] == "above median").all()
    x = np.repeat([0.0, 1.0, 2.0], [55, 25, 20])          # shares 55/25/20: exactly 20% -> terciles
    assert G.condition_groups(x)[1]["rule"] == "terciles"
    x = np.repeat([0.0, 1.0, 2.0], [56, 25, 19])          # 19% -> median
    assert G.condition_groups(x)[1]["rule"] == "median"


def test_size_thirds():
    states = ALL_STATES[:50]
    loans = np.repeat(states, np.arange(1, 51))
    g, by = G.size_groups(loans)
    assert [len(by[k]) for k in G.SIZE_LABELS] == [17, 17, 16]
    assert set(by["small"]) == set(states[:17]) and set(by["large"]) == set(states[34:])


def test_ur_change_12m():
    idx = pd.period_range("2014-01", "2016-12", freq="M")
    levels = {"AA": pd.Series(np.arange(len(idx)) * 0.1, index=idx), "BB": pd.Series(5.0, index=idx)}
    out = G.ur_change_12m(np.array(["AA", "BB"]), pd.PeriodIndex(["2015-03", "2016-12"], freq="M"), levels=levels)
    assert np.allclose(out, [1.2, 0.0])                    # UR(M-1) - UR(M-13) = 12 steps of 0.1
    try:
        G.ur_change_12m(np.array(["AA"]), pd.PeriodIndex(["2014-06"], freq="M"), levels=levels)
        raise AssertionError("missing month not caught")
    except KeyError:
        pass


def test_make_units():
    rng = np.random.default_rng(1)
    d = pd.Series(rng.integers(5, 400, len(ALL_STATES)), index=ALL_STATES)
    d[["VT", "WY", "AK", "ND", "SD"]] = [3, 4, 5, 6, 7]
    units = H.make_units(d)
    flat = [s for sts in units.values() for s in sts]
    assert sorted(flat) == sorted(ALL_STATES), "every state exactly once"
    assert all(d[sts].sum() >= 100 for sts in units.values())
    d2 = pd.Series(10, index=ALL_STATES)                   # every state tiny: pools must still reach 100
    assert all(d2[sts].sum() >= 100 for sts in H.make_units(d2).values())


def test_metrics_point_estimates():
    rng = np.random.default_rng(2)
    n = 4000
    win = np.repeat(np.arange(4), n // 4)
    p = rng.uniform(0.02, 0.6, n)
    y = (rng.uniform(size=n) < np.clip(1.3 * p, 0, 1)).astype(float)
    cells = H.Cells(win, np.zeros(n, int), 1, 4)
    m = H.metrics_all(cells, y, p, np.ones((1, 4)))[:, 0, 0]
    x = np.log(p / (1 - p))

    def nll(b):
        eta = b[0] + b[1] * x
        return np.sum(np.logaddexp(0, eta) - y * eta)
    b = optimize.minimize(nll, [0, 1], method="BFGS", options={"gtol": 1e-10}).x
    assert np.isclose(m[0], abs(p.mean() - y.mean()))
    assert np.isclose(m[1], abs(b[1] - 1), atol=1e-5)
    assert np.isclose(m[2], np.mean((p - y) ** 2))
    # a replicate drawing window 0 twice = duplicating its rows
    w = np.array([[2.0, 1.0, 0.0, 1.0]])
    mr = H.metrics_all(cells, y, p, w)[:, 0, 0]
    rows = np.concatenate([np.where(win == 0)[0]] * 2 + [np.where(win == 1)[0], np.where(win == 3)[0]])
    assert np.isclose(mr[2], np.mean((p[rows] - y[rows]) ** 2))
    assert np.isclose(mr[0], abs(p[rows].mean() - y[rows].mean()))


def _ref_slope(y, p):
    pc = np.clip(p, H.EPS, 1 - H.EPS)
    x = np.log(pc / (1 - pc))

    def nll(b):
        eta = b[0] + b[1] * x
        return np.sum(np.logaddexp(0, eta) - y * eta)

    def grad(b):
        r = 1 / (1 + np.exp(-(b[0] + b[1] * x))) - y
        return np.array([r.sum(), (r * x).sum()])
    return optimize.minimize(nll, [0, 1], jac=grad, method="BFGS", options={"gtol": 1e-10}).x[1]


def test_slope_fit_with_clipped_predictions():
    """Regression test (2026-12-15): a few predictions at exactly 0 and 1 in a small group (clipped to
    logit +-34.5) made the plain Newton fit run away (|slope - 1| of order 1e6 to 1e308). The fit must
    match an independent maximum-likelihood fit, leave a normal group unchanged, and give NaN, never a
    value, where no finite slope exists."""
    rng = np.random.default_rng(11)
    n_small, n_big = 300, 4000
    p = np.concatenate([rng.uniform(0.03, 0.5, n_small), rng.uniform(0.02, 0.6, n_big)])
    y = (rng.uniform(size=len(p)) < p).astype(float)
    i = rng.choice(n_small, 6, replace=False)
    p[i[:3]], y[i[:3]] = 1.0, 0.0                 # exactly 1, no default
    p[i[3:]], y[i[3:]] = 0.0, 1.0                 # exactly 0, default
    grp = np.r_[np.zeros(n_small, int), np.ones(n_big, int)]
    win = np.r_[np.arange(n_small) % 4, np.arange(n_big) % 4]
    cells = H.Cells(win, grp, 2, 4)
    w = np.vstack([np.ones(4), [2.0, 1.0, 0.0, 1.0]])
    m = H.metrics_all(cells, y, p, w)[1]           # |slope - 1|, (replicate, group)
    assert np.isfinite(m).all() and (m < 5).all(), m
    for j in (0, 1):
        assert np.isclose(m[0, j], abs(_ref_slope(y[grp == j], p[grp == j]) - 1), atol=1e-6)
    rows = np.concatenate([np.where((grp == 0) & (win == 0))[0]] * 2 +
                          [np.where((grp == 0) & (win == k))[0] for k in (1, 3)])
    assert np.isclose(m[1, 0], abs(_ref_slope(y[rows], p[rows]) - 1), atol=1e-6)
    # no defaults in a group: no finite maximum-likelihood slope -> NaN, the other group unaffected
    y2 = y.copy()
    y2[grp == 0] = 0.0
    m2 = H.metrics_all(cells, y2, p, np.ones((1, 4)))[1, 0]
    assert np.isnan(m2[0]) and np.isclose(m2[1], m[0, 1], atol=1e-6)
    # all predictions equal in a group: singular Hessian -> NaN
    p3 = p.copy()
    p3[grp == 0] = 0.2
    assert np.isnan(H.metrics_all(cells, y, p3, np.ones((1, 4)))[1, 0, 0])


def test_meta_regression():
    rng = np.random.default_rng(3)
    logn = rng.uniform(5, 10, 40)
    se = np.full(40, 0.01)
    gain = 0.05 - 0.004 * logn + rng.normal(0, 0.01, 40)
    r = H.meta_regression(gain, se, logn)
    assert r["ci_low"] < -0.004 < r["ci_high"] and r["p"] < 0.05


def synthetic(effect, seed=4):
    """Synthetic loans and predictions. effect=True: the no-MEV run over-predicts by 60% in small
    states and the state-MEV run fixes it; the placebo equals no-MEV plus noise."""
    rng = np.random.default_rng(seed)
    states = ALL_STATES[:50]
    weights = 1 / np.arange(1, 51) ** 0.9
    n_per_win = 1500
    rows = []
    for k in range(35):
        st = rng.choice(states, n_per_win, p=weights / weights.sum())
        rows.append(pd.DataFrame({"window": k, "state": st}))
    keys = pd.concat(rows, ignore_index=True)
    keys["size"], _ = G.size_groups(keys["state"].to_numpy())
    chg = {s: rng.choice(np.round(np.arange(-2, 1.6, 0.1), 1)) for s in states}
    keys["ur_chg_12m"] = keys["state"].map(chg).to_numpy() + rng.choice([-0.1, 0, 0.1], len(keys))
    keys["conditions"], info = G.condition_groups(np.round(keys["ur_chg_12m"].to_numpy(), 6))
    keys.attrs["cond_rule"] = info["rule"]
    n = len(keys)
    true = rng.uniform(0.05, 0.35, n)
    y = (rng.uniform(size=n) < true).astype(float)
    small = (keys["size"] == "small").to_numpy()
    runs = {}

    def draw(over_small):
        """One run: true PD with its own independent noise; over-predicts by 60% in small states."""
        p = true * np.exp(rng.normal(0, 0.05, n))
        if over_small:
            p = np.where(small, p * 1.6, p)
        return np.clip(p, 1e-4, 0.95)

    # Null runs are drawn from the SAME process as no-MEV with independent noise, so their gain
    # (and the difference in gain between groups) is zero in expectation.
    for model in ("LR", "MLP"):
        for s in ("baseline", "RU"):
            runs[(model, s, "none")] = draw(over_small=effect)
            runs[(model, s, "state")] = draw(over_small=False) if effect else draw(over_small=False)
            runs[(model, s, "placebo")] = draw(over_small=effect)
    return keys, y, runs


def test_analysis_effect_and_null():
    keys, y, runs = synthetic(effect=True)
    res = H.analyse(keys, y, runs, n_boot=200, seed=935, log=lambda *a: None)
    hd, dec = res["headline"], res["decision"]
    assert len(hd) == 2 * 2 * 2 * 3 * 2            # groupings x models x samplers x metrics x runs
    size_state = hd[(hd["grouping"] == "size") & (hd["run"] == "state")]
    assert (size_state.query("metric != 'abs_slope_minus_1'")["significant"]).all()
    assert (size_state.query("metric != 'abs_slope_minus_1'")["direction"] == "expected").all()
    pl_size = hd[(hd["grouping"] == "size") & (hd["run"] == "placebo")]
    assert not pl_size["significant"].any(), "placebo size difference flagged"
    for met in ("abs_citl", "brier"):
        st = size_state.query("metric == @met")["diff_gain"].abs().min()
        assert pl_size.query("metric == @met")["diff_gain"].abs().max() < st / 5
    d = dec.set_index(["grouping", "model"])
    assert d.loc[("size", "LR"), "supported"] and d.loc[("size", "MLP"), "supported"]
    assert not d["complete"].any()                   # only 2 of 6 samplers present
    # within-group: gain in small states positive and significant, ~0 in large
    wg = res["within_group"].query("run == 'state' and metric == 'brier' and grouping == 'size'")
    assert (wg.query("group == 'small'")["p_unadjusted"] < 0.05).all()
    # every unit has >= 100 defaults; unit gains exist for all units
    assert (res["units"]["n_defaults"] >= 100).all()
    assert res["unit_gains"].groupby(["model", "sampler", "run", "metric"]).size().eq(len(res["units"])).all()
    assert res["meta_regression"]["k"].eq(len(res["units"])).all()
    # null scenario: no support anywhere
    keys, y, runs = synthetic(effect=False, seed=5)
    res = H.analyse(keys, y, runs, n_boot=200, seed=935, log=lambda *a: None)
    assert not res["decision"]["supported"].any()


def test_null_false_positive_rate():
    """Null runs (same process, independent noise): raw p < 0.05 rate over seeds close to nominal.
    One seed can show a false positive (seed 4 did, in one configuration); the rate cannot be high."""
    hits, total = 0, 0
    for seed in range(20, 26):
        keys, y, runs = synthetic(effect=False, seed=seed)
        hd = H.analyse(keys, y, runs, n_boot=200, seed=935, log=lambda *a: None)["headline"]
        hits += int((hd["p_boot"] < 0.05).sum())
        total += len(hd)
    rate = hits / total
    print(f"    null raw p<0.05 rate: {hits}/{total} = {rate:.3f}")
    assert rate <= 0.10, rate


def test_support_rule_all_placebo_cells():
    """Decision 50 as fixed: any significant placebo cell of a grouping x model blocks support."""
    keys, y, runs = synthetic(effect=True, seed=6)
    # make the LR placebo identical to the state run in ONE sampler: its size difference becomes significant
    runs[("LR", "RU", "placebo")] = runs[("LR", "RU", "state")].copy()
    res = H.analyse(keys, y, runs, n_boot=200, seed=935, log=lambda *a: None)
    d = res["decision"].set_index(["grouping", "model"])
    assert d.loc[("size", "LR"), "placebo_significant"] > 0
    assert not d.loc[("size", "LR"), "supported"]
    assert d.loc[("size", "MLP"), "supported"]


def test_forest_plot(tmp=Path(__file__).resolve().parent / "_tmp_h3_3"):
    keys, y, runs = synthetic(effect=True, seed=7)
    res = H.analyse(keys, y, runs, n_boot=50, seed=935, log=lambda *a: None)
    tmp.mkdir(exist_ok=True)
    H.forest_plots(res, tmp)
    files = sorted(tmp.glob("forest_*.png"))
    assert len(files) == 2 * 3, files
    for f in files:
        f.unlink()
    tmp.rmdir()


def _alignment_files(tmp, n=500):
    """Synthetic test_0/test_1 (same length, different labels) and aligned LR and MLP files."""
    rng = np.random.default_rng(8)
    tests, preds = Path(tmp) / "tests", Path(tmp) / "preds"
    tests.mkdir()
    preds.mkdir()
    files = {}
    for k in (0, 1):
        y = (rng.uniform(size=n) < 0.2).astype(int)
        pd.DataFrame({"loan_status": y}).to_csv(tests / f"test_{k}.csv", index=False)
        p = rng.uniform(size=n)
        f = preds / f"train_{k}_test_{k}_Logistic Regression_RU_state_mev_pub_predictions.csv"
        pd.DataFrame({"test": y, "pred_labels": (p > 0.5).astype(int), "pred_prob": p}).to_csv(f, index=False)
        m = Path(tmp) / "mlp" / "step2_optuna" / "RU" / f"window_{k}" / "final_test_predictions.csv"
        m.parent.mkdir(parents=True)
        pd.DataFrame({"y_Actual": y, "y_Predicted_probability": p,
                      "y_Predicted_label": (p > 0.5).astype(int)}).to_csv(m, index=False)
        files[("LR", k)], files[("MLP", k)] = f, m
    return tests, preds, files


def _cli(folder, tests, tmp):
    return subprocess.run([sys.executable, A.__file__, str(folder), "--test-dir", str(tests), "--out",
                           str(Path(tmp) / "res.csv")], capture_output=True, text=True).returncode


def _guard_refuses(files, tests, tmp):
    try:
        H.load_predictions({("LR", "RU", "state"): files}, tmp, tests)
    except SystemExit as e:
        return "FAIL" in str(e)
    return False


def test_alignment_aligned_passes():
    with tempfile.TemporaryDirectory() as tmp:
        tests, preds, files = _alignment_files(tmp)
        res = A.check_files(files.values(), tests)
        assert (res["status"] == "PASS").all() and (res["n_mismatches"] == 0).all()
        assert len(A.discover(preds)) == 2 and len(A.discover(Path(tmp) / "mlp")) == 2
        assert _cli(preds, tests, tmp) == 0 and _cli(Path(tmp) / "mlp", tests, tmp) == 0
        runs = H.load_predictions({("LR", "RU", "state"): [files[("LR", 0)], files[("LR", 1)]],
                                   ("MLP", "RU", "none"): [files[("MLP", 0)], files[("MLP", 1)]]}, tmp, tests)
        assert len(runs) == 2 and all(len(p) == 1000 for _, p in runs.values())


def test_alignment_shuffled_fails():
    with tempfile.TemporaryDirectory() as tmp:
        tests, preds, files = _alignment_files(tmp)
        for model, folder in (("LR", preds), ("MLP", Path(tmp) / "mlp")):
            f = files[(model, 1)]
            pd.read_csv(f).sample(frac=1, random_state=0).to_csv(f, index=False)      # same rows, new order
            r = A.check_file(f, tests)
            assert r["status"] == "FAIL" and r["n_rows"] == 500 and r["n_mismatches"] > 0
            assert A.check_file(files[(model, 0)], tests)["status"] == "PASS"
            assert _cli(folder, tests, tmp) == 1
        assert _guard_refuses([files[("LR", 0)], files[("LR", 1)]], tests, tmp)


def test_alignment_wrong_window_fails():
    with tempfile.TemporaryDirectory() as tmp:
        tests, preds, files = _alignment_files(tmp)
        for model, folder in (("LR", preds), ("MLP", Path(tmp) / "mlp")):
            files[(model, 1)].write_bytes(files[(model, 0)].read_bytes())             # window 0 saved as window 1
            r = A.check_file(files[(model, 1)], tests)
            assert r["status"] == "FAIL" and r["n_rows"] == 500 and r["n_mismatches"] > 0
            assert _cli(folder, tests, tmp) == 1
        assert _guard_refuses([files[("LR", 0)], files[("LR", 1)]], tests, tmp)


def test_alignment_bad_files_fail():
    """Short file, missing label, train/test window clash, empty folder."""
    with tempfile.TemporaryDirectory() as tmp:
        tests, preds, files = _alignment_files(tmp)
        d = pd.read_csv(files[("LR", 0)])
        d.iloc[:-1].to_csv(files[("LR", 0)], index=False)
        r = A.check_file(files[("LR", 0)], tests)
        assert r["status"] == "FAIL" and r["n_mismatches"] is None
        d = pd.read_csv(files[("LR", 1)]).astype({"test": float})
        d.loc[3, "test"] = np.nan
        d.to_csv(files[("LR", 1)], index=False)
        assert A.check_file(files[("LR", 1)], tests)["n_mismatches"] == 1
        assert A.check_file(preds / "train_0_test_1_Random Forest_RU_predictions.csv", tests)["status"] == "FAIL"
        (Path(tmp) / "empty").mkdir()
        assert _cli(Path(tmp) / "empty", tests, tmp) == 1


def test_manifest_compare():
    with tempfile.TemporaryDirectory() as tmp:
        loc, vm = Path(tmp) / "loc.txt", Path(tmp) / "vm.txt"
        loc.write_text("aa  x/test_0.csv\nbb  x/test_1.csv\n")
        vm.write_text("aa  x/test_0.csv\n")                       # a VM may hold only some folders
        assert A.compare_manifest(vm, loc)
        vm.write_text("aa  x/test_0.csv\ncc  x/test_1.csv\n")
        assert not A.compare_manifest(vm, loc)
        vm.write_text("")
        assert not A.compare_manifest(vm, loc)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"ALL {len(tests)} H3.3 TESTS PASSED")
