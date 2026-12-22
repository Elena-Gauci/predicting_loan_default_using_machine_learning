"""
per_window_auroc.py

Purpose
-------
Per-window AUROC for the dynamic LR and RF runs (with and without MEVs), so the
thesis can report the per-window mean / IQR and window 34 next to the
concatenated AUROC (CONTEXT.md section 13 reporting rule). The same columns are
already produced for XGBoost and LightGBM by aggregate_boosting_results.py.

Safety
------
* Prediction files are only READ.
* Writes two NEW files only, and never touches any auroc_summary.csv:
    dynamic/results/per_window_auroc.csv   (one row per config and window)
    dynamic/results/per_window_summary.csv (one row per config)
* The concatenated AUROC is recomputed and compared with auroc_summary.csv as
  a check that the same prediction files were used.

Usage (from classification_scripts/):
    python per_window_auroc.py
"""

from pathlib import Path
import re

import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
DYN = HERE / "dynamic"

# All configurations (with and without MEVs) are read from the October
# run_experiment.py output, which was moved to dynamic/_archive/predictions_refactar/.
# These are the predictions behind dynamic/results/auroc_summary.csv.
# (dynamic/predictions/ holds the earlier runs of Bernard's original scripts.)
SOURCES = [
    (DYN / "_archive" / "predictions_refactar", lambda tech: True),
    # Publication-timed MEV reruns (2026-12-08): run_experiment.py writes them to
    # dynamic/predictions_refactar/. Only the "_pub" variants are taken from there, so no
    # configuration is read twice.
    (DYN / "predictions_refactar", lambda tech: tech.endswith("_pub")),
]
# Concatenated-AUROC references for the check at the end: the October summary and the
# summary of the publication-timed reruns (aggregate_results.py dynamic --out-dir results_mev_pub).
REFERENCE_SUMMARIES = [DYN / "results" / "auroc_summary.csv",
                       DYN / "results_mev_pub" / "auroc_summary.csv"]
CLASSIFIERS = ["Logistic Regression", "Random Forest"]

# File name pattern: train_<k>_test_<k>_<classifier>_<technique>_predictions.csv
PATTERN = re.compile(r"^train_(\d+)_test_(\d+)_(.+)_predictions$")


def parse(path: Path):
    """Return (window, classifier, technique) or None if the name does not match."""
    m = PATTERN.match(path.stem)
    if not m:
        return None
    window, rest = int(m.group(2)), m.group(3)
    for clf in CLASSIFIERS:
        if rest.startswith(clf + "_"):
            return window, clf, rest[len(clf) + 1:]
    return None


def main():
    rows, concat = [], {}
    for folder, keep in SOURCES:
        if not folder.exists():
            continue
        for f in sorted(folder.glob("*_predictions.csv")):
            parsed = parse(f)
            if parsed is None:
                continue
            window, clf, tech = parsed
            if not keep(tech):
                continue
            df = pd.read_csv(f)
            # Per-window AUROC on predicted probabilities.
            rows.append({"classifier": clf, "technique": tech, "window": window,
                         "n_loans": len(df), "n_defaults": int(df["test"].sum()),
                         "auroc": roc_auc_score(df["test"], df["pred_prob"])})
            concat.setdefault((clf, tech), []).append(df[["test", "pred_prob"]])

    per_window = pd.DataFrame(rows).sort_values(["classifier", "technique", "window"])
    per_window.to_csv(DYN / "results" / "per_window_auroc.csv", index=False)

    # Summary per configuration.
    summary = []
    for (clf, tech), g in per_window.groupby(["classifier", "technique"]):
        allp = pd.concat(concat[(clf, tech)], ignore_index=True)
        q1, q3 = g["auroc"].quantile([0.25, 0.75])
        w34 = g.loc[g["window"] == 34, "auroc"]
        summary.append({"classifier": clf, "technique": tech, "n_windows": len(g),
                        "n_predictions": len(allp),
                        "auroc_concat": roc_auc_score(allp["test"], allp["pred_prob"]),
                        "window_auroc_mean": g["auroc"].mean(),
                        "window_auroc_median": g["auroc"].median(),
                        "window_auroc_q1": q1, "window_auroc_q3": q3,
                        "window_auroc_iqr": q3 - q1,
                        "window_auroc_min": g["auroc"].min(),
                        "window_34_auroc": w34.iloc[0] if len(w34) else float("nan"),
                        "windows_lt_100_defaults": int((g["n_defaults"] < 100).sum())})
    summary = pd.DataFrame(summary)

    # Check against the existing auroc_summary.csv (rounded to 4 d.p. there).
    ref = pd.concat([pd.read_csv(p) for p in REFERENCE_SUMMARIES if p.exists()], ignore_index=True)
    ref = ref.drop_duplicates(["classifier", "technique"], keep="first")
    chk = summary.merge(ref[["classifier", "technique", "auroc"]], on=["classifier", "technique"], how="left")
    chk["matches_auroc_summary"] = (chk["auroc_concat"].round(4) - chk["auroc"]).abs() < 1e-4
    summary["matches_auroc_summary"] = chk["matches_auroc_summary"].values
    summary.to_csv(DYN / "results" / "per_window_summary.csv", index=False)

    print(summary[["classifier", "technique", "n_windows", "auroc_concat", "window_auroc_mean",
                   "window_auroc_iqr", "window_34_auroc", "matches_auroc_summary"]].to_string(index=False))
    bad = summary[~summary["matches_auroc_summary"]]
    if len(bad):
        print(f"\nWARNING: {len(bad)} configs do not match auroc_summary.csv")


if __name__ == "__main__":
    main()
