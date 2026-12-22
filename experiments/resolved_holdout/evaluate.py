"""
Evaluation of the resolved holdout fits (called by `run.py --stage finalize`).

RQ4 (<run>/rq4/, target `default`):
  Ref.  AUROC, PR-AUC, Brier, log loss, calibration-in-the-large (CITL),
        calibration intercept / slope, ECE (calibration_metrics.py, imported).
  H4.1  B - A;  H4.2  C - B and C - A: differences in AUROC (paired cluster
        bootstrap, experiments/common/bootstrap.py) and in Brier, log loss,
        |CITL| (paired cluster bootstrap of calibration_metrics.py), clusters =
        test issue months, 1,000 resamples, seed 935.
  Per test month: AUROC and CITL per arm. Model-free checks: rank AUROC of
  issue_month_ordinal alone; default rate by issue month (train and test).

RQ5 (<run>/rq5/):
  H5.1  From the `default` predictions: AUROC of early defaulters (charge-off
        <= 12 months on book) vs all non-defaulters and of late defaulters vs
        the SAME non-defaulters; MEV gains C - A, C - B (and B - A) per group and
        the difference between the groups' gains, paired cluster bootstrap.
        Bounds: primary, 120-day (mob_at_chargeoff_min), 150-day (_max).
  H5.2  The dedicated early-default model (target `early12`): same metrics as
        RQ4 against y_early12, C - B and C - A; and dedicated vs general (the
        `default` model scored against y_early12): AUROC / PR-AUC differences.

The test set has only ~11 issue months, so every cluster-bootstrap interval
rests on ~11 clusters and is approximate; this is written into each README.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import common as C
import st_plot as sp
import matplotlib.pyplot as plt

from experiments.common.bootstrap import cluster_bootstrap_ci, single_arm_ci

_CAL_PATH = C.REPO_ROOT / "experiments" / "Calibration" / "calibration_metrics.py"
_spec = importlib.util.spec_from_file_location("_calibration_metrics", _CAL_PATH)
CAL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CAL)        # calibration_metrics(), paired_bootstrap() reused, not copied

ARM_PAIRS = [("B", "A", "H4.1"), ("C", "B", "H4.2 (primary)"), ("C", "A", "H4.2"),
             # H4.3: beyond the state dummies (D - A, primary), beyond national MEVs (D - C),
             # and the placebo (D_placebo - A must not improve; D - D_placebo isolates the state link)
             ("D", "A", "H4.3 (primary)"), ("D", "C", "H4.3"), ("D_placebo", "A", "H4.3 placebo"),
             ("D", "D_placebo", "H4.3 placebo")]
CLUSTER_NOTE = ("Clusters = test issue months (about 11): bootstrap intervals rest on very few clusters "
                "and are approximate.")
ARM_COLORS = {"A": sp.SERIES[0], "B": sp.SERIES[1], "C": sp.SERIES[2], "D": sp.SERIES[3], "D_placebo": sp.SERIES[4]}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_predictions(rd, fits, target):
    """{(model, sampler, arm): DataFrame} for one target, in identical row order."""
    out = {}
    for f in fits:
        if f["target"] != target:
            continue
        p = rd / "predictions" / target / f"{f['model']}_{f['sampler']}_{f['arm']}.csv"
        out[(f["model"], f["sampler"], f["arm"])] = pd.read_csv(p)
    ids = [tuple(df["id"]) for df in out.values()]
    assert all(i == ids[0] for i in ids), "prediction files are not row-aligned"
    return out


def month_of(df):
    """Test issue month as 'YYYY-MM' strings (the bootstrap cluster)."""
    return C.to_month(df["issue_d"]).astype(str).to_numpy()


# --------------------------------------------------------------------------
# Generic paired cluster bootstrap (same scheme as experiments/common/bootstrap.py)
# --------------------------------------------------------------------------
def cluster_resample_indices(clusters, n_resamples, seed):
    """Yields row-index arrays: clusters drawn with replacement, all rows of each drawn cluster."""
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    rows = {c: np.where(clusters == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        yield np.concatenate([rows[c] for c in drawn])


def percentile_ci(values, ci):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    a = (1 - ci) / 2
    return (float(np.quantile(v, a)), float(np.quantile(v, 1 - a))) if len(v) else (np.nan, np.nan)


def _auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


# --------------------------------------------------------------------------
# Metrics tables shared by RQ4 and H5.2
# --------------------------------------------------------------------------
def summary_table(preds, ycol, cfg, fits_by_key, target):
    """One row per (model, sampler, arm): discrimination + calibration on the pooled test set."""
    b = cfg["bootstrap"]
    rows = []
    for (m, s, a), df in preds.items():
        y = df[ycol].to_numpy().astype(int)
        p = df["y_proba"].to_numpy()
        cm = CAL.calibration_metrics(y, p)
        ci = single_arm_ci(y, p, month_of(df), n_resamples=b["n_resamples"], seed=b["seed"], ci=b["ci"])
        f = fits_by_key[(m, s, a, target)]
        rows.append({"model": m, "sampler": s, "arm": a, "target": target, "n": cm["n"],
                     "n_events": cm["n_default"], "event_rate": cm["default_rate"],
                     "auroc": roc_auc_score(y, p), "auroc_ci_low": ci["ci_low"], "auroc_ci_high": ci["ci_high"],
                     "pr_auc": average_precision_score(y, p), "brier": cm["brier"],
                     "brier_skill": cm["brier_skill"], "logloss": cm["logloss"], "mean_pred": cm["mean_pred"],
                     "citl": cm["citl"], "oe_ratio": cm["oe_ratio"], "cal_intercept": cm["cal_intercept"],
                     "cal_slope": cm["cal_slope"], "ece": cm["ece"],
                     "best_params": json.dumps(f["best_params"], default=str),
                     "fit_seconds": f["info"].get("fit_seconds")})
    return pd.DataFrame(rows)


def comparison_table(preds, ycol, cfg, target):
    """B - A, C - B, C - A per (model, sampler): AUROC (bootstrap.py) and Brier / log loss / |CITL|
    (calibration_metrics.paired_bootstrap), clusters = test issue months."""
    b = cfg["bootstrap"]
    rows = []
    for (m, s) in sorted({(k[0], k[1]) for k in preds}):
        for hi, lo, hyp in ARM_PAIRS:
            if (m, s, hi) not in preds or (m, s, lo) not in preds:
                continue
            dh, dl = preds[(m, s, hi)], preds[(m, s, lo)]
            y = dl[ycol].to_numpy().astype(int)
            cl = month_of(dl)
            r = cluster_bootstrap_ci(y, dl["y_proba"].to_numpy(), dh["y_proba"].to_numpy(), cl,
                                     n_resamples=b["n_resamples"], seed=b["seed"], ci=b["ci"])
            cal = CAL.paired_bootstrap({"y": y, "p": dl["y_proba"].to_numpy(), "clusters": cl},
                                       {"y": y, "p": dh["y_proba"].to_numpy(), "clusters": cl},
                                       b["n_resamples"], np.random.default_rng(b["seed"]))
            rows.append({"model": m, "sampler": s, "target": target, "comparison": f"{hi} - {lo}",
                         "hypothesis": hyp, "auroc_hi": r["auroc_b"]["point"], "auroc_lo": r["auroc_a"]["point"],
                         "d_auroc": r["delta_b_minus_a"]["point"], "d_auroc_ci_low": r["delta_b_minus_a"]["ci_low"],
                         "d_auroc_ci_high": r["delta_b_minus_a"]["ci_high"],
                         **{k: v for k, v in cal.items()},
                         "n_clusters": int(len(np.unique(cl))), "n_resamples": b["n_resamples"],
                         "seed": b["seed"]})
    return pd.DataFrame(rows)


def per_month_table(preds, ycol, target):
    """AUROC and CITL per test issue month for every fit."""
    rows = []
    for (m, s, a), df in preds.items():
        mon = month_of(df)
        for mm in sorted(set(mon)):
            k = mon == mm
            y = df.loc[k, ycol].to_numpy().astype(int)
            p = df.loc[k, "y_proba"].to_numpy()
            rows.append({"model": m, "sampler": s, "arm": a, "target": target, "issue_month": mm,
                         "n": int(k.sum()), "n_events": int(y.sum()), "event_rate": y.mean(),
                         "mean_pred": p.mean(), "citl": p.mean() - y.mean(), "auroc": _auc(y, p)})
    return pd.DataFrame(rows)


def plot_per_month(pm, title, ylab_events, path):
    """Per-month AUROC (top) and CITL (bottom), one line per arm, per model/sampler."""
    combos = sorted({(r.model, r.sampler) for r in pm.itertuples()})
    fig, axes = plt.subplots(2, len(combos), figsize=(5.5 * len(combos), 6), squeeze=False, sharex=True)
    for j, (m, s) in enumerate(combos):
        sub = pm[(pm["model"] == m) & (pm["sampler"] == s)]
        for i, (col, lab) in enumerate((("auroc", "AUROC"), ("citl", "CITL (mean PD - observed rate)"))):
            ax = axes[i, j]
            sp.style_ax(ax)
            for arm, g in sub.groupby("arm"):
                x = pd.PeriodIndex(g["issue_month"], freq="M").to_timestamp()
                ax.plot(x, g[col], color=ARM_COLORS.get(arm, sp.INK2), linewidth=1.8, marker="o", markersize=3,
                        label=f"arm {arm}")
            if col == "citl":
                ax.axhline(0, color=sp.AXIS, linewidth=1)
            ax.set_ylabel(lab, fontsize=8, color=sp.INK2)
            if i == 0:
                ax.set_title(f"{title}: {m}, sampler {s}", fontsize=9, color=sp.INK, loc="left")
                ax.legend(fontsize=7, frameon=False)
            ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    sp.footnote(fig, f"Test issue months (pooled n per month in per_month.csv). {ylab_events}")
    fig.tight_layout()
    sp.save(fig, path)


def reliability_table(preds, ycol, target):
    """Reliability bins for every fit: 10 equal-frequency bins of predicted PD
    (calibration_metrics.reliability_bins, the same bins as the ECE), with the
    observed event rate per bin and a 95% normal-approximation binomial interval."""
    rows = []
    for (m, s, a), df in preds.items():
        y = df[ycol].to_numpy().astype(float)
        p = df["y_proba"].to_numpy().astype(float)
        rel = CAL.reliability_bins(y, p)
        se = np.sqrt(rel["obs_rate"] * (1 - rel["obs_rate"]) / rel["n"])
        rel = rel.assign(model=m, sampler=s, arm=a, target=target,
                         obs_ci_low=(rel["obs_rate"] - 1.96 * se).clip(lower=0),
                         obs_ci_high=rel["obs_rate"] + 1.96 * se)
        rows.append(rel)
    cols = ["model", "sampler", "arm", "target", "bin", "n", "mean_pred", "obs_rate", "obs_ci_low", "obs_ci_high"]
    return pd.concat(rows, ignore_index=True)[cols]


def plot_reliability(rel, title, note, path):
    """Reliability diagram per model/sampler: one panel per arm (A, B, C) plus a
    panel with the three arms overlaid, so arm differences are visible at a glance."""
    combos = sorted({(r.model, r.sampler) for r in rel.itertuples()})
    arms = [a for a in ("A", "B", "C", "D", "D_placebo") if a in set(rel["arm"])]
    ncol = len(arms) + 1
    fig, axes = plt.subplots(len(combos), ncol, figsize=(3.3 * ncol, 3.4 * len(combos)), squeeze=False)
    for i, (m, s) in enumerate(combos):
        sub = rel[(rel["model"] == m) & (rel["sampler"] == s)]
        hi = max(sub["mean_pred"].max(), sub["obs_ci_high"].max()) * 1.05   # same axes in every panel
        for j, arm in enumerate(arms + ["all"]):
            ax = axes[i, j]
            sp.style_ax(ax)
            ax.plot([0, hi], [0, hi], ls="--", color=sp.AXIS, linewidth=1)   # perfect calibration
            for a in (arms if arm == "all" else [arm]):
                g = sub[sub["arm"] == a]
                col = ARM_COLORS.get(a, sp.INK2)
                if arm != "all":   # interval bars only on the single-arm panels (overlay stays readable)
                    ax.errorbar(g["mean_pred"], g["obs_rate"],
                                yerr=[g["obs_rate"] - g["obs_ci_low"], g["obs_ci_high"] - g["obs_rate"]],
                                fmt="none", ecolor=col, elinewidth=0.8, alpha=0.6)
                ax.plot(g["mean_pred"], g["obs_rate"], color=col, marker="o", markersize=3, linewidth=1.4,
                        label=f"arm {a}")
            ax.set_xlim(0, hi)
            ax.set_ylim(0, hi)
            ax.set_xlabel("Mean predicted PD (bin)", fontsize=7, color=sp.INK2)
            if j == 0:
                ax.set_ylabel("Observed rate (bin)", fontsize=7, color=sp.INK2)
            name = "arms overlaid" if arm == "all" else f"arm {arm}"
            ax.set_title(f"{m}, sampler {s}: {name}", fontsize=8, color=sp.INK, loc="left")
            ax.tick_params(labelsize=7)
            if arm == "all":
                ax.legend(fontsize=7, frameon=False, loc="upper left")
    sp.footnote(fig, f"{title}. 10 equal-frequency bins of predicted PD (same bins as the ECE); "
                     f"bars: 95% binomial interval of the observed rate. {note}")
    fig.tight_layout()
    sp.save(fig, path)


REF_COMBO = ("LR", "none")   # reference model/sampler: the unsuffixed figure files (the chapters use them)


def figures_by_combo(table, plot_fn, out, stem, *args):
    """One figure per model x sampler, because a single figure with every combination (30 in the full
    grid) is unreadable. Writes <stem>.png for the reference combination (LR, no resampling; else the
    first one), plus <stem>__<model>_<sampler>.png for every combination when there is more than one.
    Returns the files written (fixed names, no run id)."""
    combos = sorted({(r.model, r.sampler) for r in table.itertuples()})
    ref = REF_COMBO if REF_COMBO in combos else combos[0]
    pick = lambda m, s: table[(table["model"] == m) & (table["sampler"] == s)]   # noqa: E731
    files = [out / f"{stem}.png"]
    plot_fn(pick(*ref), *args, files[0])
    if len(combos) > 1:
        for m, s in combos:
            f = out / f"{stem}__{m}_{s}.png"
            plot_fn(pick(m, s), *args, f)
            files.append(f)
    return files


def fmt_table(df, cols, floats=4):
    """Markdown table of selected columns."""
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                vals.append(f"{v:.{floats}f}" if abs(v) >= 1e-3 or v == 0 else f"{v:.2e}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def grid_note(preds):
    """Which model/sampler combinations a table contains (pilot note when only LR/none)."""
    combos = sorted({(k[0], k[1]) for k in preds})
    if combos == [("LR", "none")]:
        return "Pilot: LR, no resampling"
    return "Model/sampler combinations: " + ", ".join(f"{m}/{s}" for m, s in combos)


# --------------------------------------------------------------------------
# RQ4
# --------------------------------------------------------------------------
def rq4(rd, cfg, arrays, meta, fits, fits_by_key):
    """RQ4 outputs in <run>/rq4/; returns the list of files written."""
    out = rd / "rq4"
    out.mkdir(exist_ok=True)
    preds = load_predictions(rd, fits, "default")
    if not preds:
        return []
    summ = summary_table(preds, "y_default", cfg, fits_by_key, "default")
    comp = comparison_table(preds, "y_default", cfg, "default")
    pm = per_month_table(preds, "y_default", "default")
    summ.to_csv(out / "summary.csv", index=False)
    comp.to_csv(out / "comparisons.csv", index=False)
    pm.to_csv(out / "per_month.csv", index=False)

    # Model-free checks.
    te_ord = arrays["ordinal_test"]
    mf = []
    for ycol in ("y_default", "y_early12"):
        y = arrays[f"{ycol}_test"].astype(int)
        mf.append({"check": f"rank AUROC of issue_month_ordinal alone, test set, {ycol}",
                   "value": roc_auc_score(y, te_ord), "n": len(y), "n_events": int(y.sum())})
    pd.DataFrame(mf).to_csv(out / "model_free.csv", index=False)
    dr = []
    for s in ("train", "test"):
        mon = C.to_month(pd.Series(arrays[f"issue_d_{s}"])).astype(str)
        d = pd.DataFrame({"issue_month": mon, "y_default": arrays[f"y_default_{s}"],
                          "y_early12": arrays[f"y_early12_{s}"]})
        g = d.groupby("issue_month").agg(n=("y_default", "size"), n_defaults=("y_default", "sum"),
                                         default_rate=("y_default", "mean"), early12_rate=("y_early12", "mean"))
        g["split"] = s
        dr.append(g.reset_index())
    dr = pd.concat(dr, ignore_index=True)
    dr.to_csv(out / "default_rate_by_issue_month.csv", index=False)
    arms_note = "Arms: A borrower features, B + issue-month counter, C + 13 national MEVs (lag 1)."
    figs = figures_by_combo(pm, plot_per_month, out, "per_month_auroc_citl", "RQ4, target default", arms_note)
    # Reliability diagrams per arm (pooled test set): the pilot's MEV effect is on calibration.
    rel = reliability_table(preds, "y_default", "default")
    rel.to_csv(out / "reliability_bins.csv", index=False)
    figs += figures_by_combo(rel, plot_reliability, out, "reliability_by_arm",
                             "RQ4, target default, pooled test set", arms_note)
    write_rq4_readme(out, summ, comp, pm, pd.DataFrame(mf), dr, preds, meta)
    return [out / f for f in ("summary.csv", "comparisons.csv", "per_month.csv", "model_free.csv",
                              "default_rate_by_issue_month.csv", "reliability_bins.csv", "README.md")] + figs


def write_rq4_readme(out, summ, comp, pm, mf, dr, preds, meta):
    note = grid_note(preds)
    pm_w = pm.pivot_table(index="issue_month", columns="arm", values="auroc").reset_index()
    te = dr[dr["split"] == "test"]
    tr = dr[dr["split"] == "train"]
    text = f"""# RQ4: MEVs in the fully resolved temporal holdout (target: default)

{note}. Generated by `experiments/resolved_holdout/run.py --stage finalize` (evaluate.py).

Population: 36-month loans issued {meta['train_months'][0]} to {meta['test_months'][1]}, all resolved.
Train {meta['train_months'][0]} to {meta['train_months'][1]} ({meta['row_counts']['train']:,} loans);
test {meta['test_months'][0]} to {meta['test_months'][1]} ({meta['row_counts']['test']:,} loans).
Arms: **A** = {meta['n_base_features']} borrower features; **B** = A + issue-month counter;
**C** = A + 13 national MEVs (lag 1 month, {meta['mev_source']} table `{meta['mev_table']}`).

## Reference (arm A) and all arms: performance per arm (pooled test set)

{fmt_table(summ, ['model', 'sampler', 'arm', 'auroc', 'auroc_ci_low', 'auroc_ci_high', 'pr_auc', 'brier', 'logloss', 'citl', 'cal_slope', 'ece'])}

Event rate in the test set: {summ['event_rate'].iloc[0]:.4f} (PR-AUC of a random model). AUROC CI: cluster
bootstrap by test issue month. Calibration metrics from `experiments/Calibration/calibration_metrics.py`
(CITL = mean predicted PD minus observed rate; slope from logistic recalibration; ECE with 10 equal-frequency bins).

## H4.1 (B - A), H4.2 (C - B, C - A) and H4.3 (D - A, D - C, D_placebo - A, D - D_placebo): paired cluster bootstrap

{fmt_table(comp, ['model', 'sampler', 'comparison', 'd_auroc', 'd_auroc_ci_low', 'd_auroc_ci_high', 'd_brier', 'd_brier_ci_low', 'd_brier_ci_high', 'd_logloss', 'd_logloss_ci_low', 'd_logloss_ci_high', 'd_abs_citl', 'd_abs_citl_ci_low', 'd_abs_citl_ci_high'], floats=5)}

Negative d_brier / d_logloss / d_abs_citl = the first arm is better. {CLUSTER_NOTE}
1,000 resamples, seed 935, percentile intervals.

## Per test month (AUROC)

{fmt_table(pm_w, list(pm_w.columns))}

CITL per month and arm: `per_month.csv`; figure `per_month_auroc_citl.png`.

## Reliability (pooled test set)

Reliability diagram per arm, plus the arms overlaid: `reliability_by_arm.png`; bins in
`reliability_bins.csv` (10 equal-frequency bins of predicted PD, the bins of the ECE above, with a 95%
binomial interval of the observed rate per bin).

## Model-free checks

{fmt_table(mf, ['check', 'value', 'n', 'n_events'])}

Default rate by issue month: train {tr['default_rate'].min():.3f} to {tr['default_rate'].max():.3f}
(months with >= 100 loans: {tr.loc[tr['n'] >= 100, 'default_rate'].min():.3f} to {tr.loc[tr['n'] >= 100, 'default_rate'].max():.3f});
test {te['default_rate'].min():.3f} to {te['default_rate'].max():.3f}. File: `default_rate_by_issue_month.csv`.
With fully resolved loans the default rate no longer falls mechanically with issue date, so an
issue-month effect here is a genuine vintage effect, not right-censoring.

## Files

`summary.csv`, `comparisons.csv`, `per_month.csv`, `model_free.csv`, `default_rate_by_issue_month.csv`,
`per_month_auroc_citl.png`, `reliability_bins.csv`, `reliability_by_arm.png` (figures without a suffix:
LR, no resampling; with more than one model/sampler, also one file per combination,
`<figure>__<model>_<sampler>.png`). Predictions in
`../predictions/default/` (untracked), best hyperparameters in
`../best_params/default/`, fit logs in `../logs/`.
"""
    (out / "README.md").write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------
# RQ5
# --------------------------------------------------------------------------
BOUNDS = {"primary": "mob_at_chargeoff", "120day": "mob_at_chargeoff_min", "150day": "mob_at_chargeoff_max"}


def early_late_masks(df, mob_col, horizon):
    """Boolean masks: early defaulters, late defaulters, non-defaulters."""
    d = df["y_default"].to_numpy() == 1
    mob = df[mob_col].to_numpy()
    return d & (mob <= horizon), d & (mob > horizon), ~d


def h51(rd, cfg, preds, horizon, flags):
    """Group AUROCs and gains (early vs late) with the paired cluster bootstrap."""
    b = cfg["bootstrap"]
    auc_rows, gain_rows = [], []
    for (m, s) in sorted({(k[0], k[1]) for k in preds}):
        arms_here = [a for a in ("A", "B", "C") if (m, s, a) in preds]
        base = preds[(m, s, arms_here[0])]
        cl = month_of(base)
        for bound, mob_col in BOUNDS.items():
            e, l, n = early_late_masks(base, mob_col, horizon)
            idx_e, idx_l = np.where(e | n)[0], np.where(l | n)[0]
            ye, yl = e[idx_e].astype(int), l[idx_l].astype(int)
            pts = {}
            for a in arms_here:
                p = preds[(m, s, a)]["y_proba"].to_numpy()
                pts[(a, "early")] = roc_auc_score(ye, p[idx_e])
                pts[(a, "late")] = roc_auc_score(yl, p[idx_l])
                for grp in ("early", "late"):
                    auc_rows.append({"model": m, "sampler": s, "arm": a, "bound": bound, "group": grp,
                                     "n_defaulters": int(e.sum() if grp == "early" else l.sum()),
                                     "n_non_defaulters": int(n.sum()), "auroc": pts[(a, grp)]})
            # Bootstrap: resample months; recompute the 2 x len(arms) group AUROCs on the same draw.
            P = {a: preds[(m, s, a)]["y_proba"].to_numpy() for a in arms_here}
            reps = []
            for idx in cluster_resample_indices(cl, b["n_resamples"], b["seed"]):
                ee, ll, nn = e[idx], l[idx], n[idx]
                r = {}
                for a in arms_here:
                    pa = P[a][idx]
                    ke, kl = ee | nn, ll | nn
                    r[(a, "early")] = _auc(ee[ke].astype(int), pa[ke])
                    r[(a, "late")] = _auc(ll[kl].astype(int), pa[kl])
                reps.append(r)
            for hi, lo in (("C", "A"), ("C", "B"), ("B", "A")):
                if hi not in arms_here or lo not in arms_here:
                    continue
                ge = pts[(hi, "early")] - pts[(lo, "early")]
                gl = pts[(hi, "late")] - pts[(lo, "late")]
                bge = [r[(hi, "early")] - r[(lo, "early")] for r in reps]
                bgl = [r[(hi, "late")] - r[(lo, "late")] for r in reps]
                bd = [x - y for x, y in zip(bge, bgl)]
                gain_rows.append({"model": m, "sampler": s, "bound": bound, "comparison": f"{hi} - {lo}",
                                  "gain_early": ge, "gain_early_ci_low": percentile_ci(bge, b["ci"])[0],
                                  "gain_early_ci_high": percentile_ci(bge, b["ci"])[1],
                                  "gain_late": gl, "gain_late_ci_low": percentile_ci(bgl, b["ci"])[0],
                                  "gain_late_ci_high": percentile_ci(bgl, b["ci"])[1],
                                  "early_minus_late": ge - gl, "early_minus_late_ci_low": percentile_ci(bd, b["ci"])[0],
                                  "early_minus_late_ci_high": percentile_ci(bd, b["ci"])[1],
                                  "n_early": int(e.sum()), "n_late": int(l.sum()), "n_non_defaulters": int(n.sum()),
                                  "n_clusters": int(len(np.unique(cl)))})
    groups = []
    base = next(iter(preds.values()))
    for bound, mob_col in BOUNDS.items():
        e, l, n = early_late_masks(base, mob_col, horizon)
        fl = flags.reindex(base["id"]).fillna(0).astype(int)
        groups.append({"bound": bound, "n_early": int(e.sum()), "n_late": int(l.sum()), "n_non_defaulters": int(n.sum()),
                       "n_flag_capped_primary_in_test": int(fl["flag_capped_primary"].sum()),
                       "n_flag_timing_inconsistent_in_test": int(fl["flag_timing_inconsistent"].sum()),
                       "n_flagged_among_early": int(fl["flag_capped_primary"].to_numpy()[e].sum())})
    return pd.DataFrame(auc_rows), pd.DataFrame(gain_rows), pd.DataFrame(groups)


def h52_dedicated_vs_general(cfg, gen, ded):
    """Dedicated (early12) vs general (default) model, both scored against y_early12, same arm and loans."""
    b = cfg["bootstrap"]
    rows = []
    for key in sorted(set(gen) & set(ded)):
        g, d = gen[key], ded[key]
        assert (g["id"].to_numpy() == d["id"].to_numpy()).all()
        y = d["y_early12"].to_numpy().astype(int)
        pg, pd_ = g["y_proba"].to_numpy(), d["y_proba"].to_numpy()
        cl = month_of(d)
        r = cluster_bootstrap_ci(y, pg, pd_, cl, n_resamples=b["n_resamples"], seed=b["seed"], ci=b["ci"])
        reps = []
        for idx in cluster_resample_indices(cl, b["n_resamples"], b["seed"]):
            yy = y[idx]
            reps.append(average_precision_score(yy, pd_[idx]) - average_precision_score(yy, pg[idx])
                        if 0 < yy.sum() < len(yy) else np.nan)
        dpr = average_precision_score(y, pd_) - average_precision_score(y, pg)
        lo, hi = percentile_ci(reps, b["ci"])
        rows.append({"model": key[0], "sampler": key[1], "arm": key[2],
                     "auroc_dedicated": r["auroc_b"]["point"], "auroc_general": r["auroc_a"]["point"],
                     "d_auroc": r["delta_b_minus_a"]["point"], "d_auroc_ci_low": r["delta_b_minus_a"]["ci_low"],
                     "d_auroc_ci_high": r["delta_b_minus_a"]["ci_high"],
                     "pr_auc_dedicated": average_precision_score(y, pd_), "pr_auc_general": average_precision_score(y, pg),
                     "d_pr_auc": dpr, "d_pr_auc_ci_low": lo, "d_pr_auc_ci_high": hi,
                     "n": len(y), "n_early": int(y.sum()), "n_clusters": int(len(np.unique(cl)))})
    return pd.DataFrame(rows)


def rq5(rd, cfg, arrays, meta, fits, fits_by_key):
    """RQ5 outputs in <run>/rq5/; returns the list of files written."""
    out = rd / "rq5"
    out.mkdir(exist_ok=True)
    horizon = int(cfg["population"]["early_default_months"])
    gen = load_predictions(rd, fits, "default")
    ded = load_predictions(rd, fits, "early12")
    flags = pd.read_csv(C.population_table_path(cfg), usecols=["id", "flag_capped_primary",
                                                               "flag_timing_inconsistent"]).set_index("id")
    files = []
    if gen:
        aucs, gains, groups = h51(rd, cfg, gen, horizon, flags)
        aucs.to_csv(out / "early_late_auroc.csv", index=False)
        gains.to_csv(out / "early_late_gains.csv", index=False)
        groups.to_csv(out / "early_late_groups.csv", index=False)
        files += [out / "early_late_auroc.csv", out / "early_late_gains.csv", out / "early_late_groups.csv"]
    else:
        aucs = gains = groups = None
    if ded:
        summ = summary_table(ded, "y_early12", cfg, fits_by_key, "early12")
        comp = comparison_table(ded, "y_early12", cfg, "early12")
        pm = per_month_table(ded, "y_early12", "early12")
        dvg = h52_dedicated_vs_general(cfg, gen, ded) if gen else pd.DataFrame()
        summ.to_csv(out / "early_model_summary.csv", index=False)
        comp.to_csv(out / "early_model_comparisons.csv", index=False)
        pm.to_csv(out / "early_model_per_month.csv", index=False)
        dvg.to_csv(out / "dedicated_vs_general.csv", index=False)
        ev_note = "Event = charged off within 12 months of issue."
        figs = figures_by_combo(pm, plot_per_month, out, "early_model_per_month", "H5.2, target early12", ev_note)
        # Reliability diagrams per arm of the dedicated model (pooled test set).
        rel = reliability_table(ded, "y_early12", "early12")
        rel.to_csv(out / "early_model_reliability_bins.csv", index=False)
        figs += figures_by_combo(rel, plot_reliability, out, "early_model_reliability_by_arm",
                                 "H5.2, target early12, pooled test set", ev_note)
        files += [out / f for f in ("early_model_summary.csv", "early_model_comparisons.csv",
                                    "early_model_per_month.csv", "dedicated_vs_general.csv",
                                    "early_model_reliability_bins.csv")] + figs
    else:
        summ = comp = dvg = None
    write_rq5_readme(out, aucs, gains, groups, summ, comp, dvg, gen or ded, horizon)
    return files + [out / "README.md"]


def write_rq5_readme(out, aucs, gains, groups, summ, comp, dvg, preds, horizon):
    note = grid_note(preds)
    parts = [f"# RQ5: does the value of MEVs depend on when the default happens?\n\n{note}. "
             "Generated by `experiments/resolved_holdout/run.py --stage finalize` (evaluate.py).\n\n"
             f"Early default = charged off within {horizon} months of issue (estimated charge-off month, "
             "last payment + 1 + 5 months, +/-1 month); late = charged off later. Bounds: `primary` and "
             "`150day` use the 150-day rule (identical in `chargeoff_dates.csv`), `120day` the 120-day rule."]
    if gains is not None:
        a = aucs[aucs["bound"] == "primary"].pivot_table(index=["model", "sampler", "arm"], columns="group",
                                                          values="auroc").reset_index()
        parts.append(f"""## H5.1: early vs late defaulters in the RQ4 models (no new fits)

AUROC of each defaulter group against all non-defaulters (the same non-defaulters for both groups).

Group sizes:

{fmt_table(groups, list(groups.columns))}

AUROC by group (primary bound):

{fmt_table(a, list(a.columns))}

MEV gains by group and the difference between the groups' gains (paired cluster bootstrap by test issue
month, 1,000 resamples, seed 935):

{fmt_table(gains, ['bound', 'comparison', 'gain_early', 'gain_early_ci_low', 'gain_early_ci_high', 'gain_late', 'gain_late_ci_low', 'gain_late_ci_high', 'early_minus_late', 'early_minus_late_ci_low', 'early_minus_late_ci_high'], floats=5)}

**Compare gains, not levels.** Early defaulters look riskier at application (worse grades, higher
interest rates), so every arm ranks them better than late defaulters; H5.1 is about whether the MEV *gain*
differs between the groups, not about which group is easier to rank. {CLUSTER_NOTE}""")
    if summ is not None:
        parts.append(f"""## H5.2: dedicated early-default model (target early12)

{fmt_table(summ, ['model', 'sampler', 'arm', 'n_events', 'event_rate', 'auroc', 'auroc_ci_low', 'auroc_ci_high', 'pr_auc', 'brier', 'logloss', 'citl', 'cal_slope', 'ece'])}

The event is rare (rate {summ['event_rate'].iloc[0]:.4f} = PR-AUC of a random model), so PR-AUC is reported next to AUROC.

MEV comparisons (paired cluster bootstrap):

{fmt_table(comp, ['model', 'sampler', 'comparison', 'd_auroc', 'd_auroc_ci_low', 'd_auroc_ci_high', 'd_brier', 'd_brier_ci_low', 'd_brier_ci_high', 'd_logloss', 'd_abs_citl'], floats=5)}

### Dedicated vs general model (same arm, same test loans, both scored against y_early12)

{fmt_table(dvg, ['model', 'sampler', 'arm', 'auroc_dedicated', 'auroc_general', 'd_auroc', 'd_auroc_ci_low', 'd_auroc_ci_high', 'pr_auc_dedicated', 'pr_auc_general', 'd_pr_auc', 'd_pr_auc_ci_low', 'd_pr_auc_ci_high'], floats=5) if dvg is not None and len(dvg) else 'No general-model predictions.'}

Only ranking metrics are compared here: the general model predicts any default (rate ~12%), so its
probabilities are not calibrated for the 12-month event and Brier/CITL would be unfair to it. {CLUSTER_NOTE}

Per-month AUROC and CITL: `early_model_per_month.csv`, `early_model_per_month.png`. Reliability per arm
(pooled test set, 10 equal-frequency bins, 95% binomial intervals): `early_model_reliability_by_arm.png`,
`early_model_reliability_bins.csv` (figures without a suffix: LR, no resampling; with more than one
model/sampler, also `<figure>__<model>_<sampler>.png` per combination).""")
    else:
        parts.append("## H5.2\n\nNot run yet (no `early12` fits in this run folder).")
    (out / "README.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
def evaluate_run(rd, cfg, arrays, meta, fits, parts=("rq4", "rq5")):
    """Runs the requested evaluation parts; returns the files written."""
    fits_by_key = {(f["model"], f["sampler"], f["arm"], f["target"]): f for f in fits}
    files = []
    if "rq4" in parts:
        files += rq4(rd, cfg, arrays, meta, fits, fits_by_key)
    if "rq5" in parts:
        files += rq5(rd, cfg, arrays, meta, fits, fits_by_key)
    return files
