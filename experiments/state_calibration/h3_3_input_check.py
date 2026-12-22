"""
H3.3 input-only check of the economic-conditions grouping variable (step 2, 11 December 2026,
after the design commit 8640e04). Reads no outcome and no prediction value.

  * 12-month change in state unemployment, UR(M-1) - UR(M-13), on the 173,500 test loans:
    distinct values, histogram with cut-points (PNG), loans and share per group, rule applied
  * group x issue year crosstab; states and test windows per group
  * consistency: UR(M-1) - UR(M-2) from the same cache equals the test files' state_ur_diff
  * linkage: every test file carries id / issue_d / state dummies; prediction files are checked
    by header and row count only (they carry no key, so rows link to the test file by position)

Outputs: results/eda/dynamic/h3_3_ur_change_12m_*.{csv,png,md}

Usage (repo root):  python experiments/state_calibration/h3_3_input_check.py
"""

import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3_3_groups as G  # noqa: E402

OUT = G.REPO / "results" / "eda" / "dynamic"
MLP_ROOT = G.REPO / "dynamic_and_static" / "ANN_classification_scripts" / "mlp_extension"


def count_rows(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f) - 1


def linkage(keys):
    """Header / row-count check of every prediction file present (no values read)."""
    n_test = keys.groupby("window").size()
    rows = []
    pat = re.compile(r"^train_\d+_test_(?P<w>\d+)_(?P<run>.+)_predictions$")
    folders = [G.DYN / "predictions", G.DYN / "predictions_refactar", G.DYN / "_archive" / "predictions_refactar"]
    for folder in folders:
        if not folder.is_dir():
            rows.append({"source": str(folder.relative_to(G.REPO)), "run": "(folder absent)"})
            continue
        runs = {}
        for f in folder.glob("train_*_test_*_predictions.csv"):
            m = pat.match(f.stem)
            if m:
                runs.setdefault(m.group("run"), {})[int(m.group("w"))] = f
        for run, files in sorted(runs.items()):
            headers = {tuple(pd.read_csv(f, nrows=0).columns) for f in files.values()}
            ok = all(count_rows(f) == n_test[w] for w, f in files.items())
            rows.append({"source": str(folder.relative_to(G.REPO)), "run": run, "windows": len(files),
                         "headers": " | ".join(",".join(h) for h in headers), "rows_match_test_files": ok})
    for root in sorted(MLP_ROOT.glob("mlp_experiments*")):
        for step_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("step")):
            for arm in sorted(p for p in step_dir.iterdir() if p.is_dir()):
                files = {k: arm / f"window_{k}" / "final_test_predictions.csv" for k in range(G.N_WINDOWS)}
                files = {k: f for k, f in files.items() if f.is_file()}
                if not files:
                    continue
                headers = {tuple(pd.read_csv(f, nrows=0).columns) for f in files.values()}
                ok = all(count_rows(f) == n_test[w] for w, f in files.items())
                rows.append({"source": str(step_dir.relative_to(G.REPO)), "run": arm.name, "windows": len(files),
                             "headers": " | ".join(",".join(h) for h in headers), "rows_match_test_files": ok})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    keys = G.load_test_keys()
    head0 = pd.read_csv(G.TEST_DIR / "test_0.csv", nrows=0).columns
    assert {"id", "issue_d"} <= set(head0), "test files lack id / issue_d"
    assert keys["state"].notna().all() and keys["issue_month"].notna().all()
    keys, size_states, info = G.build_groups(keys)
    x = keys["ur_chg_12m"].to_numpy()

    # consistency with the model input state_ur_diff (inputs only)
    lv = G.load_ur_levels(keys["state"])
    d1 = np.empty(len(keys))
    for s in keys["state"].unique():
        m = (keys["state"] == s).to_numpy()
        mo = pd.PeriodIndex(keys.loc[m, "issue_month"], freq="M")
        d1[m] = lv[s].loc[mo - 1].to_numpy() - lv[s].loc[mo - 2].to_numpy()
    sud = np.concatenate([pd.read_csv(G.TEST_DIR / f"test_{k}.csv", usecols=["state_ur_diff"])["state_ur_diff"]
                          .to_numpy() for k in range(G.N_WINDOWS)])
    max_dev = float(np.abs(np.round(d1, 6) - sud).max())

    # distribution
    vals = pd.Series(x).value_counts().sort_index()
    vals.rename_axis("ur_chg_12m").rename("n_loans").to_csv(OUT / "h3_3_ur_change_12m_values.csv")

    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=200)
    ax.bar(vals.index, vals.to_numpy(), width=0.08, color="#3b6fb6", edgecolor="white", linewidth=0.5)
    labs = ["1/3 cut", "2/3 cut"] if info["rule"] == "terciles" else ["median"]
    for i, (c, lab) in enumerate(zip(info["cuts"], labs)):
        ax.axvline(c + 0.05, color="#444444", ls="--", lw=1)
        left = i == 0 and len(labs) > 1
        ax.text(c + 0.05 + (-0.03 if left else 0.03), ax.get_ylim()[1] * 0.97,
                f"{lab}: <= {c:+.1f}", va="top", ha="right" if left else "left", fontsize=7, color="#222222")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("12-month change in state unemployment at issue, UR(M-1) - UR(M-13) (points)")
    ax.set_ylabel("Test loans")
    ax.set_title(f"12-month state unemployment change, {len(keys):,} dynamic test loans", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01, "Dashed line: cut-point; a loan at the cut-point value is in the lower group.",
             fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "h3_3_ur_change_12m_hist.png")
    plt.close(fig)

    # groups
    order = (G.COND_TERCILE_LABELS if info["rule"] == "terciles" else G.COND_MEDIAN_LABELS)
    gsum = []
    for gtype, labels in (("conditions", order), ("size", G.SIZE_LABELS)):
        for lab in labels:
            m = keys[gtype] == lab
            gsum.append({"grouping": gtype, "group": lab, "n_loans": int(m.sum()),
                         "share": float(m.mean()), "n_states": keys.loc[m, "state"].nunique(),
                         "n_windows": keys.loc[m, "window"].nunique(),
                         "min_change": float(keys.loc[m, "ur_chg_12m"].min()),
                         "max_change": float(keys.loc[m, "ur_chg_12m"].max())})
    gsum = pd.DataFrame(gsum)
    gsum.to_csv(OUT / "h3_3_ur_change_12m_groups.csv", index=False)
    year = keys["issue_month"].dt.year
    ct = pd.crosstab(keys["conditions"], year, margins=True).reindex(order + ["All"])
    ct.to_csv(OUT / "h3_3_ur_change_12m_by_year.csv")
    ct_size = pd.crosstab(keys["size"], year, margins=True).reindex(G.SIZE_LABELS + ["All"])
    link = linkage(keys)
    link.to_csv(OUT / "h3_3_prediction_linkage.csv", index=False)

    lines = ["# H3.3 input check: 12-month state unemployment change (inputs only)", "",
             f"Design commit 8640e04 (2026-12-11 20:24). Test loans: {len(keys):,}; windows "
             f"{keys['window'].nunique()}; states {keys['state'].nunique()}; issue months "
             f"{keys['issue_month'].min()} to {keys['issue_month'].max()}.", "",
             f"Distinct values: {len(vals)} (from {x.min():+.1f} to {x.max():+.1f}).", "",
             vals.to_string(), "",
             f"Tercile cut-points (inverted CDF): {info.get('tercile_cuts', info['cuts'])}; tercile shares "
             f"{ {k: round(v, 4) for k, v in info['tercile_shares'].items()} }.",
             f"Rule applied: **{info['rule']}** (cut-points {info['cuts']}).", "",
             gsum.to_string(index=False), "", "Conditions group x issue year:", "", ct.to_string(), "",
             "Size group x issue year:", "", ct_size.to_string(), "",
             "Size thirds: " + "; ".join(f"{k} ({len(v)}): {', '.join(v)}" for k, v in size_states.items()), "",
             f"Consistency: max |UR(M-1) - UR(M-2) - state_ur_diff| = {max_dev:.2e}.", "",
             "Prediction files (header and row count only):", "", link.to_string(index=False)]
    (OUT / "h3_3_ur_change_12m_check.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
