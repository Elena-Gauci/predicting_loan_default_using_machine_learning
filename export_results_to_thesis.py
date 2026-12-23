"""
export_results_to_thesis.py

Purpose
-------
Copy finished results from this code repository (p2p-loan-dissertation) into
the separate thesis repository that is synchronised with Overleaf:

  * Tables  : selected results CSVs -> LaTeX tables in <thesis>/tables/
  * Figures : EDA plots and MLP PR/calibration curves -> <thesis>/figures/

The thesis chapters load these files with \\input{tables/...} and
\\includegraphics{figures/...}, so every number in the thesis comes from a
script and not from manual typing.

Safety
------
  * Source CSVs are only READ. Nothing in this repository is changed.
  * The script writes only inside <thesis>/tables/ and <thesis>/figures/.
  * Generated .tex files carry an "AUTO-GENERATED" header. Do not edit them
    in Overleaf; re-run this script instead.
  * If a source file is missing, that table is skipped with a message and the
    rest still run.

Usage (from the repo root, p2p-dissertation env, OneDrive stopped)
-----
    python export_results_to_thesis.py              # export everything
    python export_results_to_thesis.py --dry-run    # only report what it would do
    python export_results_to_thesis.py --only resolved_rq4_summary resolved_rq4_figures
    python export_results_to_thesis.py --no-figures

--only takes table names and figure-group names (see table_specs() and
figure_specs()); figure groups not named are then not copied. Resolved-holdout
tables read the latest complete run folder (resolved_run_dir()).

LaTeX preamble needs:  \\usepackage{booktabs}  and  \\usepackage{graphicx}
(graphicx is used by \\resizebox for the wide tables).

No jinja2 needed: the LaTeX is written directly, not with pandas.to_latex().
"""

from pathlib import Path
from datetime import datetime
import argparse
import json
import shutil
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. PATHS
# ---------------------------------------------------------------------------

# Root of this code repository (the folder this script sits in).
REPO_ROOT = Path(__file__).resolve().parent

# Local clone of the THESIS repository (linked to Overleaf via GitHub).
DEFAULT_THESIS_ROOT = Path(r"C:\Users\User\Projects\p2p-loan-thesis")

# Result folders inside this repository.
LRRF = REPO_ROOT / "dynamic_and_static" / "LR_RF_classification_scripts" / "classification_scripts"
BOOST = REPO_ROOT / "dynamic_and_static" / "XGBoost_LGBM_classification_scripts" / "results"
MLP = REPO_ROOT / "dynamic_and_static" / "ANN_classification_scripts" / "mlp_extension" / "mlp_experiments"
# gpu2026 reruns (VM_RUN_MLP.md; CPU VM mlp-cpu despite the tag name; CONTEXT.md Section 21): Step 2 and the RQ3 steps
# 3pub/4apub/4aplacebo on one machine. When this folder exists, Step 2 and the RQ3 steps are taken from
# it; since 2026-12-16 Step 1 is taken from it as well (same machine as Step 2, as in the H1.5/H1.6 tests).
# MLP above still supplies the per-arm figures of Steps 1 and 2. Renamed 2026-12-09 from
# mlp_experiments_gpu to the tagged out-root mlp_experiments_gpu2026 (run_step*.py --tag gpu2026).
MLP_GPU = MLP.parent / "mlp_experiments_gpu2026"
REPL = REPO_ROOT / "dissertation" / "results" / "replication_results"
EXP01 = REPO_ROOT / "results" / "experiments" / "exp01_temporal_holdout"   # superseded (CONTEXT.md 18); no longer exported
EDA = REPO_ROOT / "results" / "eda"
# Resolved temporal holdout (CONTEXT.md Section 18). Part 0 and Part 1 outputs sit in fixed folders;
# Parts 2-3 sit in one folder per run (<run_id>/rq4, <run_id>/rq5), picked by resolved_run_dir().
RESOLVED = REPO_ROOT / "results" / "experiments" / "resolved_holdout"
RES_POP = RESOLVED / "00_population"
RES_COMP = RESOLVED / "rq2_composition"
# Calibration analysis of the existing (non-resolved) runs.
CALIB = REPO_ROOT / "results" / "experiments" / "calibration"
# Short-term analysis (target check, vintage cumulative incidence).
STA = REPO_ROOT / "results" / "experiments" / "short_term_analysis"
# H3.3 (calibration by groups of states) and the H1.5/H1.6/H3.1/H3.2 AUROC tests (added 2026-12-16).
H33 = REPO_ROOT / "results" / "experiments" / "h3_3_state_calibration"
AUROC_TESTS = REPO_ROOT / "results" / "experiments" / "auroc_tests"

# ---------------------------------------------------------------------------
# 2. DISPLAY NAMES AND ORDER
# ---------------------------------------------------------------------------

# "none" is the label the resolved-holdout and calibration outputs use for "no resampling".
SAMPLER_ORDER = ["baseline", "NA", "none", "RU", "RO", "SM", "SM_BL_1", "SM_BL_2", "class_weight"]
SAMPLER_NAME = {"baseline": "None", "NA": "None", "none": "None", "RU": "RU", "RO": "RO",
                "SM": "SMOTE", "SM_BL_1": "BL-SMOTE 1", "SM_BL_2": "BL-SMOTE 2",
                "class_weight": "Class weight"}
MODEL_NAME = {"Logistic Regression": "LR", "Random Forest": "RF"}
MODEL_ORDER = ["LR", "RF", "XGBoost", "LightGBM", "MLP"]
# MLP steps reported in the thesis (2026-12-08): 1, 2 and the RQ3 steps, which use the same
# inputs as the dynamic LR/RF runs. The older steps 3, 4a and 4b are not reported.
STEP_ORDER = ["1", "2", "3pub", "4apub", "4aplacebo"]
STEP_NAME = {"1": "1 Sampling", "2": "2 Optuna", "3pub": "3 National MEVs",
             "4apub": "4a State MEVs", "4aplacebo": "4a Placebo"}
# MLP extension step folders behind the H3.1 / H3.2 rows (reference = Step 2).
MLP_RQ3_STEPS = {"none": "step2_optuna", "per_loan": "step3_national_mev_pub",
                 "state": "step4a_state_mev_pub", "state_placebo": "step4a_state_mev_placebo_pub"}
MLP_RQ3_ARMS = ["baseline", "RU", "RO", "SM", "SM_BL_1", "SM_BL_2"]
EXP01_ARM_NAME = {"A": "A: borrower features", "B": "B: A + issue-month ordinal",
                  "C": "C: A + national MEVs"}
# Resolved holdout arms (D and D_placebo: H4.3, enabled 2026-12-08).
RES_ARM_NAME = {"A": "A: borrower features", "B": "B: A + issue-month counter",
                "C": "C: A + national MEVs", "D": "D: A + state MEVs",
                "D_placebo": "D placebo: A + permuted state MEVs"}
RES_COMPARISON_ORDER = ["B - A", "C - B", "C - A", "D - A", "D - C", "D_placebo - A", "D - D_placebo"]
# H2.3 table: the main composition series (Part 1 runs 15) and the two regressors shown.
RES_COMP_SERIES = ["fico_mean", "grade_A_share", "grade_B_share", "grade_C_share", "int_rate_mean",
                   "dti_mean", "share_60m", "n_loans"]
RES_COMP_MEV = {"UNRATE_level": "Unemployment rate (level)", "CSUSHPISA": "House-price growth (CSUSHPISA)"}
CITE_MIZZI = r"\cite{Mizzi2022}"   # same key as chap2/background_and_lit_review_biblio.bib in the thesis repo


# ---------------------------------------------------------------------------
# 3. HELPERS
# ---------------------------------------------------------------------------

class Raw(str):
    """A table cell that already contains LaTeX and must not be escaped."""


_LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                  "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                  "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex_escape(text) -> str:
    """Escape characters that have a special meaning in LaTeX (e.g. '_')."""
    return "".join(_LATEX_SPECIAL.get(ch, ch) for ch in str(text))


def rel(path: Path) -> str:
    """Path relative to the repo root, with forward slashes (for comments)."""
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV read-only. keep_default_na=False keeps the sampler label 'NA'
    as text (otherwise pandas turns it into a missing value). A column becomes
    numeric only if every non-empty cell is a number."""
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    for col in df.columns:
        text = df[col].str.strip()
        nonempty = text != ""
        numbers = pd.to_numeric(text.where(nonempty), errors="coerce")
        if nonempty.any() and numbers[nonempty].notna().all():
            df[col] = numbers
    return df


def sort_by(df: pd.DataFrame, keys) -> pd.DataFrame:
    """Sort by (column, preferred order or None) pairs, stable."""
    tmp = df.copy()
    sort_cols = []
    for i, (col, order) in enumerate(keys):
        key = f"_k{i}"
        if order:
            rank = {v: j for j, v in enumerate(order)}
            tmp[key] = tmp[col].astype(str).map(rank).fillna(len(order))
        else:
            tmp[key] = tmp[col]
        sort_cols.append(key)
    return tmp.sort_values(sort_cols, kind="stable").drop(columns=sort_cols).reset_index(drop=True)


def signed(value) -> Raw:
    """Signed difference in math mode, so LaTeX prints a proper minus sign."""
    return Raw(f"${float(value):+.4f}$")


def fmt_cell(value, kind: str) -> str:
    """Format one cell. kind: text, int, f3, f4, d4 (signed)."""
    if isinstance(value, Raw):
        return str(value)
    if value is None or (not isinstance(value, str) and pd.isna(value)) or value == "":
        return "--"
    if kind == "int":
        return f"{int(round(float(value))):,}".replace(",", "{,}")
    if kind in ("f3", "f4"):
        return f"{float(value):.{kind[1]}f}"
    if kind == "d4":
        return signed(value)
    return tex_escape(value)


def infer_kind(series: pd.Series) -> str:
    """Guess a format from the column type."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        vals = series.dropna()
        if len(vals) and (vals == vals.round()).all() and vals.abs().max() > 1:
            return "int"
        return "f4"
    return "text"


# ---------------------------------------------------------------------------
# 4. TABLE BUILDERS
#    Each returns (dataframe ready to print, list of notes). Columns are
#    renamed to their final header text at the end of each builder.
# ---------------------------------------------------------------------------

def build_static_lrrf(spec):
    prim, fb = spec["sources"]
    a = read_csv(prim).assign(_src="primary")
    b = read_csv(fb).assign(_src="fallback")
    # Re-run values first; a configuration missing from the re-run summary
    # (overwrite incident) is taken from the original static run.
    df = pd.concat([a, b], ignore_index=True).drop_duplicates(["classifier", "technique"], keep="first")
    df["model"] = df["classifier"].map(MODEL_NAME).fillna(df["classifier"])
    df = sort_by(df, [("model", MODEL_ORDER), ("technique", SAMPLER_ORDER)])
    df["delta"] = df["auroc"] - pd.to_numeric(df["bernard_target"], errors="coerce")
    df["sampling"] = [
        Raw(tex_escape(SAMPLER_NAME.get(t, t)) + (r"$^{\dagger}$" if s == "fallback" else ""))
        for t, s in zip(df["technique"], df["_src"])]
    df["delta"] = [signed(d) if pd.notna(d) else "--" for d in df["delta"]]
    notes = [f"Targets are the two-decimal values reported by Mizzi {CITE_MIZZI}; -- means not reported."]
    if (df["_src"] == "fallback").any():
        notes.append(r"$^{\dagger}$Not in the re-run summary; value from the original static run.")
    out = df[["model", "sampling", "auroc", "bernard_target", "delta"]]
    out.columns = ["Model", "Sampling", "AUROC", "Target", r"$\Delta$"]
    return out, notes


# Technique suffix -> MEV variant label. Order matters (longest suffix first). Since
# 2026-12-08 the thesis reports the publication-timed per-loan reruns ("_mev_per_loan_pub",
# H3.1) and the state MEV runs with their placebo (H3.2). The window-blended merge is
# superseded and the October 1-month-lag runs are kept under their own labels; none of these
# is shown in the tables.
MEV_SUFFIXES = [("_state_mev_placebo_pub", "state_placebo"), ("_state_mev_pub", "state"),
                ("_mev_per_loan_pub", "per_loan"), ("_mev_pub", "blended_superseded"),
                ("_mev_per_loan", "per_loan_lag1"), ("_mev", "blended_lag1")]


def _mev_variant(technique: str):
    """(sampler, MEV variant) for a run_experiment.py technique tag."""
    for suffix, label in MEV_SUFFIXES:
        if technique.endswith(suffix):
            return technique[: -len(suffix)], label
    return technique, "none"


def lrrf_dynamic_frame(summary_csv, per_window_csv: Path, extra_summaries=()) -> pd.DataFrame:
    """Dynamic LR/RF summary (October run_experiment.py runs, plus any extra summary files such as
    the publication-timed MEV reruns) joined with the per-window statistics of per_window_auroc.py."""
    df = pd.concat([read_csv(p) for p in [summary_csv, *extra_summaries]], ignore_index=True)
    df = df.drop_duplicates(["classifier", "technique"], keep="first")
    pw = read_csv(per_window_csv)
    df = df.merge(pw[["classifier", "technique", "window_auroc_mean", "window_auroc_iqr", "window_34_auroc"]],
                  on=["classifier", "technique"], how="left")
    df["model"] = df["classifier"].map(MODEL_NAME).fillna(df["classifier"])
    # technique = sampler + optional MEV suffix, e.g. "SM_BL_2_mev_per_loan_pub"
    df["sampler"], df["mev"] = zip(*[_mev_variant(t) for t in df["technique"]])
    return df


# Mizzi's Table 4.11 also gives RF with Borderline-SMOTE 1 and 2. config.BERNARD_TARGETS lacked both when
# auroc_summary.csv was written, so they are filled in here and the finished summary file is not changed.
T411_MISSING = {("RF", "SM_BL_1"): 0.72, ("RF", "SM_BL_2"): 0.72}

# The thesis merged H1.1-H1.4 into H1.1 on 2026-12-18, so the former H1.5 and H1.6 are now H1.2 and H1.3.
# The test scripts, their CSV files and the table file names keep the old numbers; only the printed IDs change.
THESIS_HYP = {"H1.5": "H1.2", "H1.6": "H1.3"}


def build_dynamic_lrrf(spec):
    summary_csv, per_window_csv = spec["sources"]
    df = lrrf_dynamic_frame(summary_csv, per_window_csv)
    df = df[df["mev"] == "none"].copy()
    df = sort_by(df, [("model", MODEL_ORDER), ("sampler", SAMPLER_ORDER)])
    df["sampling"] = df["sampler"].map(lambda s: SAMPLER_NAME.get(s, s))
    target = pd.to_numeric(df["bernard_target"], errors="coerce")
    target = target.fillna(pd.Series([T411_MISSING.get(k) for k in zip(df["model"], df["sampler"])],
                                     index=df.index, dtype=float))
    df["bernard_target"] = target
    delta = df["auroc"] - target
    df["delta"] = [signed(d) if pd.notna(d) else "--" for d in delta]
    df["within"] = ["--" if pd.isna(d) else ("Yes" if abs(d) <= 0.005 else "No") for d in delta]
    notes = [f"Concatenated AUROC over all 35 test windows; targets from Mizzi {CITE_MIZZI}, Table 4.11; "
             "tolerance $\\pm 0.005$; -- means no target is available. Precision and recall at the 0.5 threshold. "
             "Per-window columns summarise the AUROC of each test window; window 34 is shown separately (right-censoring)."]
    out = df[["model", "sampling", "auroc", "bernard_target", "delta", "within", "precision", "recall",
              "window_auroc_mean", "window_auroc_iqr", "window_34_auroc"]]
    out.columns = ["Model", "Sampling", "AUROC", "Target", r"$\Delta$", "Within tol.", "Precision", "Recall",
                   "Window mean", "Window IQR", "Window 34"]
    return out, notes


def build_mlp_replication(spec):
    (comp,) = spec["sources"]
    df = read_csv(comp)
    df = df[df["source_table"].astype(str) == "4.12"].copy()

    # The architecture is stored as "layer_1=60,layer_2=30,...": split it up.
    parsed = df["sampling_or_architecture"].map(
        lambda s: dict(kv.split("=", 1) for kv in str(s).split(",") if "=" in kv))
    df["layers"] = parsed.map(lambda d: f"{d.get('layer_1', '?')}/{d.get('layer_2', '?')}")
    df["batch"] = parsed.map(lambda d: int(d.get("batch_size", 0)))
    df["lr"] = parsed.map(lambda d: d.get("learning_rate", ""))
    df["l1"] = parsed.map(lambda d: int(d.get("layer_1", 0)))
    df = df.sort_values(["l1", "batch", "lr"], kind="stable")
    # Per-architecture target from Mizzi's Table 4.12 (MIZZI_T412, matched by row order to his Table C.1).
    key = list(zip(df["layers"], df["batch"], df["lr"].astype(str)))
    df["target"] = [MIZZI_T412.get(k, (None, None))[1] for k in key]
    df["c1_row"] = [MIZZI_T412.get(k, (None, None))[0] for k in key]
    df["delta"] = [signed(a - t) if t is not None else "" for a, t in zip(df["recomputed_auroc"], df["target"])]
    notes = [f"Fixed settings for all rows: 300 epochs, early-stopping patience 20, dropout 0.5 on both layers. "
             f"Target: AUROC that Mizzi {CITE_MIZZI} reports in his Table 4.12 for the same architecture (two "
             "decimals). Table 4.12 does not name the architectures; its rows follow the order of his Table C.1 (C.1 row "
             "given), confirmed by the summed per-window confusion counts in his results file. "
             "$\\Delta$ = replicated $-$ target."]
    out = df[["layers", "batch", "lr", "c1_row", "target", "recomputed_auroc", "delta", "precision", "recall", "f1"]]
    out.columns = ["Neurons", "Batch", "Learning rate", "C.1 row", "Target", "AUROC", "$\\Delta$",
                   "Precision", "Recall", "F1"]
    return out, notes


# Mizzi (2022) Table 4.12 AUROC per ANN, keyed by (neurons, batch size, learning rate). Table 4.12 lists
# 19 unnamed rows "for each ANN described in Table C.1"; the rows are matched by order to the 19 blocks of
# Table C.1. Value: (Table C.1 row, Table 4.12 AUROC). Typed from the PDF (pp. 89, 135-139), checked 2026-12-05:
# the TP/FP/TN/FN summed over the 35 windows in ANN_classification_scripts/hyperparameters_and_final_results/
# hyperparameters.csv equal the Table 4.12 counts of the matched row for all eight architectures.
MIZZI_T412 = {
    ("120/60", 64, "0.0005"): (6, 0.74), ("120/60", 32, "0.0005"): (9, 0.74),
    ("120/60", 64, "0.001"): (14, 0.74), ("80/40", 64, "0.001"): (15, 0.74),
    ("60/30", 64, "0.001"): (16, 0.74), ("120/60", 32, "0.001"): (17, 0.74),
    ("80/40", 32, "0.001"): (18, 0.74), ("60/30", 32, "0.001"): (19, 0.73),
}


def build_boosting_dynamic(spec):
    (src,) = spec["sources"]
    df = read_csv(src)
    df = df[df["design"] == "dynamic"].copy()
    df = sort_by(df, [("model", MODEL_ORDER), ("sampler", SAMPLER_ORDER)])
    df["sampler"] = df["sampler"].map(lambda s: SAMPLER_NAME.get(s, s))
    df["within_tol"] = df["within_tol"].map(lambda v: "Yes" if str(v).lower() in ("yes", "true") else "No")
    df["delta"] = [signed(d) for d in df["delta"]]
    notes = [f"Targets from Mizzi {CITE_MIZZI}, Tables 4.15 and 4.18. Per-window columns summarise "
             "the AUROC of each test window; window 34 is shown separately (right-censoring)."]
    out = df[["model", "sampler", "auroc_concat", "target_auroc", "delta", "within_tol",
              "window_auroc_mean", "window_auroc_iqr", "window_34_auroc"]]
    out.columns = ["Model", "Sampling", "AUROC", "Target", r"$\Delta$", "Within tol.",
                   "Window mean", "Window IQR", "Window 34"]
    return out, notes


def build_boosting_appendix_b(spec):
    (src,) = spec["sources"]
    df = read_csv(src)
    df = sort_by(df, [("model", MODEL_ORDER), ("design", ["static", "dynamic"]), ("sampler", SAMPLER_ORDER)])
    df["sampler"] = df["sampler"].map(lambda s: SAMPLER_NAME.get(s, s))
    df["design"] = df["design"].str.capitalize()
    df["mean_diff"] = [signed(d) for d in df["mean_diff"]]
    notes = [f"Per-window AUROC compared window by window with Mizzi {CITE_MIZZI}, Appendix B.3 (XGBoost) "
             "and B.4 (LightGBM). Corr.: Pearson correlation of the per-window values."]
    out = df[["model", "design", "sampler", "mizzi_mean", "ours_mean", "mean_diff", "max_abs_diff", "corr"]]
    out.columns = ["Model", "Design", "Sampling", "Mizzi mean", "Our mean", r"$\Delta$ mean",
                   r"Max $|\Delta|$", "Corr."]
    return out, notes


def _delta_cells(df, variant):
    """Concatenated and per-window-mean AUROC change of `variant` from the no-MEV run, per model/sampler."""
    conc = df.pivot_table(index=["model", "sampler"], columns="mev", values="auroc", aggfunc="first")
    wmean = df.pivot_table(index=["model", "sampler"], columns="mev", values="window_auroc_mean", aggfunc="first")
    for v in ("none", variant):
        if v not in conc.columns:
            raise FileNotFoundError(f"no '{v}' runs in the dynamic summaries (run them first)")
    return conc, wmean


def mlp_rq3_frame(variants):
    """MLP rows for the H3.1 / H3.2 tables: concatenated and per-window-mean AUROC per arm and
    MEV variant, from the extension's saved test predictions (window_k/final_test_predictions.csv).
    Only complete runs (all 35 windows) are returned; an empty frame if none exists yet."""
    from sklearn.metrics import roc_auc_score
    rows = []
    for mev in variants:
        for arm in MLP_RQ3_ARMS:
            root = MLP_GPU if MLP_GPU.is_dir() else MLP
            d = root / MLP_RQ3_STEPS[mev] / arm
            files = {int(w.name.split("_")[-1]): w / "final_test_predictions.csv"
                     for w in d.glob("window_*") if (w / "final_test_predictions.csv").is_file()}
            if sorted(files) != list(range(35)):
                continue
            ys, ps, aucs = [], [], []
            for k in range(35):
                f = pd.read_csv(files[k])
                y, p = f["y_Actual"].to_numpy(), f["y_Predicted_probability"].to_numpy()
                ys.append(y); ps.append(p); aucs.append(roc_auc_score(y, p))
            rows.append({"model": "MLP", "sampler": arm, "mev": mev,
                         "auroc": roc_auc_score(np.concatenate(ys), np.concatenate(ps)),
                         "window_auroc_mean": float(np.mean(aucs))})
    return pd.DataFrame(rows, columns=["model", "sampler", "mev", "auroc", "window_auroc_mean"])


def _with_mlp(df, variants):
    """LR/RF frame plus the MLP rows that are complete for the reference and every variant."""
    mlp = mlp_rq3_frame(["none", *variants])
    if mlp.empty:
        return df, "MLP rows not shown: its runs are not complete yet."
    ok = mlp.groupby("sampler")["mev"].apply(lambda s: set(["none", *variants]) <= set(s))
    mlp = mlp[mlp["sampler"].isin(ok[ok].index)]
    if mlp.empty:
        return df, "MLP rows not shown: its runs are not complete yet."
    note = "MLP: Step 2 is the reference (no MEVs); each step is retuned with Optuna, as Step 2."
    return pd.concat([df[["model", "sampler", "mev", "auroc", "window_auroc_mean"]], mlp], ignore_index=True), note


def build_mev_dynamic_lrrf(spec):
    """H3.1: per-loan national MEVs (publication timing) against the no-MEV run."""
    summary_csv, per_window_csv, pub_summary_csv = spec["sources"]
    df = lrrf_dynamic_frame(summary_csv, per_window_csv, extra_summaries=[pub_summary_csv])
    df, mlp_note = _with_mlp(df, ["per_loan"])
    conc, wmean = _delta_cells(df, "per_loan")
    out = conc.reset_index()[["model", "sampler"]]
    out["c_none"] = conc["none"].values
    out["c_pl"] = (conc["per_loan"] - conc["none"]).values
    out["w_none"] = wmean["none"].values
    out["w_pl"] = (wmean["per_loan"] - wmean["none"]).values
    out = sort_by(out, [("model", MODEL_ORDER), ("sampler", SAMPLER_ORDER)])
    # Flag the RF SMOTE-family per-loan runs (large unexplained drop in the October runs).
    flag = (out["model"] == "RF") & out["sampler"].isin(["SM", "SM_BL_1", "SM_BL_2"])
    for c in ["c_pl", "w_pl"]:
        out[c] = [Raw(str(signed(v)) + (r"$^{\ast}$" if f else "")) for v, f in zip(out[c], flag)]
    out["sampler"] = out["sampler"].map(lambda s: SAMPLER_NAME.get(s, s))
    notes = ["Dynamic design, 35 test windows. Concatenated: AUROC of all test predictions pooled; "
             "per-window mean: mean of the 35 window AUROCs. $\\Delta$: difference from the no-MEV run "
             "of the same model and sampler. The 13 national MEVs are joined on each loan's issue month, each "
             "taken from the latest period published by that month. "
             "$^{\\ast}$The large falls for RF with SMOTE-family resampling are consistent with synthetic defaults "
             "filling the gaps between real monthly MEV values (see text).", mlp_note]
    out = out[["model", "sampler", "c_none", "c_pl", "w_none", "w_pl"]]
    out.columns = ["Model", "Sampling", "Conc. no MEV", r"$\Delta$ national", "Window mean no MEV",
                   r"$\Delta$ national "]
    return out, notes


def build_state_dynamic_lrrf(spec):
    """H3.2: five state MEVs and the placebo against the no-MEV run (LR, RF)."""
    summary_csv, per_window_csv, pub_summary_csv = spec["sources"]
    df = lrrf_dynamic_frame(summary_csv, per_window_csv, extra_summaries=[pub_summary_csv])
    df, mlp_note = _with_mlp(df, ["state", "state_placebo"])
    conc, wmean = _delta_cells(df, "state")
    if "state_placebo" not in conc.columns:
        raise FileNotFoundError("no 'state_placebo' runs in the dynamic summaries (run them first)")
    out = conc.reset_index()[["model", "sampler"]]
    out["c_none"] = conc["none"].values
    out["c_st"] = (conc["state"] - conc["none"]).values
    out["c_pb"] = (conc["state_placebo"] - conc["none"]).values
    out["w_none"] = wmean["none"].values
    out["w_st"] = (wmean["state"] - wmean["none"]).values
    out["w_pb"] = (wmean["state_placebo"] - wmean["none"]).values
    out = sort_by(out, [("model", MODEL_ORDER), ("sampler", SAMPLER_ORDER)])
    for c in ["c_st", "c_pb", "w_st", "w_pb"]:
        out[c] = [signed(v) for v in out[c]]
    out["sampler"] = out["sampler"].map(lambda s: SAMPLER_NAME.get(s, s))
    notes = ["Dynamic design, 35 test windows. $\\Delta$: difference from the no-MEV run of the same model and "
             "sampler (Mizzi's features, which include the 50 state indicators). State: the five state MEVs of the "
             "loan's own state; placebo: the five state-level values permuted across areas (one permutation of the 51 areas per "
             "issue month, seed 935). H3.2 expects a gain for the state MEVs and none for the placebo.", mlp_note]
    out = out[["model", "sampler", "c_none", "c_st", "c_pb", "w_none", "w_st", "w_pb"]]
    out.columns = ["Model", "Sampling", "Conc. no MEV", r"$\Delta$ state", r"$\Delta$ placebo",
                   "Window mean no MEV", r"$\Delta$ state ", r"$\Delta$ placebo "]
    return out, notes


def build_boosting_static(spec):
    (src,) = spec["sources"]
    df = read_csv(src)
    df = df[df["design"] == "static"].copy()
    df = sort_by(df, [("model", MODEL_ORDER), ("sampler", SAMPLER_ORDER)])
    df["sampler"] = df["sampler"].map(lambda s: SAMPLER_NAME.get(s, s))
    notes = [f"Static design: one model trained on the 20,240-loan static sample and tested on the 35 test "
             f"windows. Mizzi {CITE_MIZZI} reports no concatenated static target for these models; the per-window "
             "comparison with his Appendix B is in Table~\\ref{tab:repl-boosting-appendixB}. Precision and "
             "recall at the 0.5 threshold."]
    out = df[["model", "sampler", "auroc_concat", "precision", "recall", "window_auroc_mean",
              "window_auroc_iqr", "window_34_auroc"]]
    out.columns = ["Model", "Sampling", "AUROC", "Precision", "Recall", "Window mean", "Window IQR", "Window 34"]
    return out, notes


def build_model_comparison(spec):
    static_lrrf, dyn_lrrf, dyn_pw, boost, mlp = spec["sources"]
    rows = []
    # LR and RF, static (re-run summary) and dynamic (October summary, no MEV)
    st = read_csv(static_lrrf)
    for _, r in st.iterrows():
        rows.append(("static", MODEL_NAME.get(r["classifier"], r["classifier"]), r["technique"], r["auroc"]))
    dy = lrrf_dynamic_frame(dyn_lrrf, dyn_pw)
    for _, r in dy[dy["mev"] == "none"].iterrows():
        rows.append(("dynamic", r["model"], r["sampler"], r["auroc"]))
    # XGBoost and LightGBM
    b = read_csv(boost)
    for _, r in b.iterrows():
        rows.append((r["design"], r["model"], "baseline" if r["sampler"] == "NA" else r["sampler"], r["auroc_concat"]))
    # MLP: extension Step 1 (Mizzi's fixed architecture plus each sampler), dynamic only
    m = read_mlp_summary(mlp)
    for _, r in m[m["step"] == "1"].iterrows():
        if r["arm"] != "class_weight":
            rows.append(("dynamic", "MLP", r["arm"], r["auroc_prob"]))
    long = pd.DataFrame(rows, columns=["design", "model", "sampler", "auroc"])
    wide = long.pivot_table(index="sampler", columns=["design", "model"], values="auroc", aggfunc="first")
    out = pd.DataFrame({"sampler": wide.index})
    cols = [("static", "LR"), ("static", "RF"), ("static", "XGBoost"), ("static", "LightGBM"),
            ("dynamic", "LR"), ("dynamic", "RF"), ("dynamic", "XGBoost"), ("dynamic", "LightGBM"), ("dynamic", "MLP")]
    for d, mdl in cols:
        vals = wide[(d, mdl)] if (d, mdl) in wide.columns else pd.Series(index=wide.index, dtype=float)
        out[f"{d}_{mdl}"] = vals.values
    # Bold the best model of each row within each design (below).
    out = sort_by(out, [("sampler", SAMPLER_ORDER)])
    for d in ["static", "dynamic"]:
        dcols = [f"{d}_{mdl}" for dd, mdl in cols if dd == d]
        best = out[dcols].astype(float).idxmax(axis=1)
        for c in dcols:
            out[c] = [Raw(r"\textbf{" + f"{v:.4f}" + "}") if b == c else Raw(f"{v:.4f}") if pd.notna(v) else "--"
                      for v, b in zip(out[c].astype(float), best)]
    out["sampler"] = out["sampler"].map(lambda s: SAMPLER_NAME.get(s, s))
    notes = ["Concatenated AUROC over the 35 test windows (173,500 loans). Best model per row and design in bold. "
             "MLP: Mizzi's fixed architecture (120/60 neurons) with each sampler, from Step 1 of the MLP extension "
             "as rerun on one machine with Step 2 (\\texttt{gpu2026}), the same Step 1 as the H1.2 and H1.3 tests; "
             f"Mizzi's own MLP runs ({CITE_MIZZI}, Table 4.12) used no resampling and are in "
             "Table~\\ref{tab:repl-mlp}. No MEVs in any column."]
    out.columns = ["Sampling", "S: LR", "S: RF", "S: XGBoost", "S: LightGBM",
                   "D: LR", "D: RF", "D: XGBoost", "D: LightGBM", "D: MLP"]
    return out, notes


def exp01_run_dir() -> Path:
    """Folder of the current Exp01 run (from .current_run_id)."""
    marker = EXP01 / ".current_run_id"
    if marker.exists():
        return EXP01 / marker.read_text().strip()
    runs = sorted(p for p in EXP01.glob("*") if p.is_dir())
    return runs[-1] if runs else EXP01 / "missing_run"


def build_exp01_summary(spec):
    (src,) = spec["sources"]
    df = read_csv(src)
    df = sort_by(df, [("model", MODEL_ORDER), ("arm", ["A", "B", "C"])])
    df["arm"] = df["arm"].map(lambda a: EXP01_ARM_NAME.get(a, a))
    df["ci"] = [Raw(f"[{lo:.4f}, {hi:.4f}]") for lo, hi in zip(df["auroc_ci_low"], df["auroc_ci_high"])]
    notes = ["Pooled AUROC on the 2013 to March 2015 test set; 95\\% CI from a paired bootstrap "
             "clustered by issue month. Quarter columns summarise the per-quarter AUROC."]
    out = df[["model", "arm", "pooled_auroc", "ci", "quarter_auroc_mean", "quarter_auroc_iqr"]]
    out.columns = ["Model", "Arm", "AUROC", "95\\% CI", "Quarter mean", "Quarter IQR"]
    return out, notes


def build_exp01_bootstrap(spec):
    (src,) = spec["sources"]
    df = read_csv(src)
    df = sort_by(df, [("model", MODEL_ORDER), ("arm_lo", ["A", "B"]), ("arm_hi", ["B", "C"])])
    df["comparison"] = df["arm_hi"] + " vs " + df["arm_lo"]
    df["delta_point"] = [signed(d) for d in df["delta_point"]]
    df["ci"] = [Raw(f"[${lo:+.4f}$, ${hi:+.4f}$]") for lo, hi in zip(df["delta_ci_low"], df["delta_ci_high"])]
    df["excl"] = ["Yes" if lo > 0 or hi < 0 else "No" for lo, hi in zip(df["delta_ci_low"], df["delta_ci_high"])]
    notes = ["Arms as in the previous table. Paired cluster bootstrap (clusters: issue months)."]
    out = df[["model", "comparison", "delta_point", "ci", "excl"]]
    out.columns = ["Model", "Comparison", r"$\Delta$ AUROC", "95\\% CI", "CI excludes 0"]
    return out, notes


def read_mlp_summary(src):
    """MLP extension summary of the gpu2026 reruns (src = mlp_experiments_gpu2026/summary/all_runs_summary.csv):
    Steps 1, 2 and the RQ3 steps, all from one machine."""
    # CHANGED 2026-12-16 (Elena): every MLP extension step, Step 1 included, comes from the gpu2026 reruns
    # (one machine), so the Step 1 shown matches the H1.5 and H1.6 tests. The October Step 1 is no longer
    # mixed in; the replication of Mizzi's own MLP runs is the separate table replication_mlp.
    df = read_csv(src)
    df["step"] = df["step"].astype(str)
    return df


def build_mlp_steps(spec):
    (src,) = spec["sources"]
    df = read_mlp_summary(src)
    df["step"] = df["step"].astype(str)
    df = df[df["step"].isin(STEP_ORDER)].copy()       # steps reported in the thesis only
    df = sort_by(df, [("step", STEP_ORDER), ("arm", SAMPLER_ORDER)])
    df["step"] = df["step"].map(lambda s: STEP_NAME.get(s, s))
    df["arm"] = df["arm"].map(lambda s: SAMPLER_NAME.get(s, s))
    notes = ["All steps rerun on one machine (\\texttt{gpu2026}), so Step 1 is the same as in the H1.2 and H1.3 "
             "tests. AUROC and PR-AUC from predicted probabilities, concatenated over all test windows. "
             "MCC, recall and F1 at the per-window tuned threshold."]
    out = df[["step", "arm", "auroc_prob", "pr_auc", "brier_score", "mcc_at_tuned",
              "recall_at_tuned", "f1_at_tuned"]]
    out.columns = ["Step", "Sampling", "AUROC", "PR-AUC", "Brier", "MCC", "Recall", "F1"]
    return out, notes


def build_mlp_deltas(spec):
    (runs_csv,) = spec["sources"]
    runs = read_mlp_summary(runs_csv)
    runs["step"] = runs["step"].astype(str)
    auroc = runs.pivot_table(index="arm", columns="step", values="auroc_prob", aggfunc="first")
    for st in ("2", "3pub", "4apub", "4aplacebo"):
        if st not in auroc.columns:
            auroc[st] = np.nan
    df = pd.DataFrame({"arm": [a for a in MLP_RQ3_ARMS if a in auroc.index]})
    df["s2"] = df["arm"].map(auroc["2"])
    df["d3"] = df["arm"].map(auroc["3pub"] - auroc["2"])          # national MEVs vs Step 2 (H3.1)
    df["d4a"] = df["arm"].map(auroc["4apub"] - auroc["2"])        # state MEVs vs Step 2 (H3.2)
    df["d4p"] = df["arm"].map(auroc["4aplacebo"] - auroc["2"])    # placebo vs Step 2 (H3.2)
    df = sort_by(df, [("arm", SAMPLER_ORDER)])
    for c in ["d3", "d4a", "d4p"]:
        df[c] = [signed(v) if pd.notna(v) else "--" for v in df[c]]
    df["arm"] = df["arm"].map(lambda s: SAMPLER_NAME.get(s, s))
    notes = ["Steps 3, 4a and the placebo each add inputs to Step 2, so Step 2 is the reference; every step is "
             "retuned with Optuna. Inputs identical to the dynamic LR/RF runs. Differences are point estimates; "
             "intervals in the H3.1 and H3.2 calibration comparisons."]
    out = df[["arm", "s2", "d3", "d4a", "d4p"]]
    out.columns = ["Sampling", "Step 2 AUROC", r"$\Delta$ national", r"$\Delta$ state", r"$\Delta$ placebo"]
    return out, notes


def build_mlp_hparams(spec):
    (src,) = spec["sources"]
    df = read_mlp_summary(src)
    df["step"] = df["step"].astype(str)
    df = df[df["winning_hyperparameters_json"].astype(str).str.strip() != ""].copy()   # Step 1 is fixed
    df = df[df["step"].isin(STEP_ORDER)].copy()       # steps reported in the thesis only
    df = sort_by(df, [("step", STEP_ORDER), ("arm", SAMPLER_ORDER)])

    def unpack(text):
        d = json.loads(text)
        arch, samp = d.get("architecture", {}), d.get("sampling_params", {})
        ratio = samp.get("sampling_strategy", samp.get("positive_class_multiplier"))
        return pd.Series({
            "neurons": f"{arch.get('layer_1')}/{arch.get('layer_2')}",
            "batch": arch.get("batch_size"),
            "lr": f"{arch.get('learning_rate', float('nan')):.1e}",
            "drop": f"{arch.get('dropout_1', float('nan')):.2f}/{arch.get('dropout_2', float('nan')):.2f}",
            "ratio": ratio, "k": samp.get("k_neighbors")})

    hp = df["winning_hyperparameters_json"].apply(unpack)
    df = pd.concat([df.reset_index(drop=True), hp.reset_index(drop=True)], axis=1)
    df["step"] = df["step"].map(lambda s: STEP_NAME.get(s, s))
    df["arm"] = df["arm"].map(lambda s: SAMPLER_NAME.get(s, s))
    notes = ["Best Optuna trial on window 0, applied unchanged to all windows. Ratio: sampling "
             "strategy (RU, RO, SMOTE family) or positive-class weight multiplier (class weight). "
             "$k$: SMOTE neighbours. Step 1 uses Mizzi's fixed architecture and is not listed."]
    out = df[["step", "arm", "neurons", "batch", "lr", "drop", "ratio", "k", "optuna_best_val_auroc"]]
    out.columns = ["Step", "Sampling", "Neurons", "Batch", "Learning rate", "Dropout", "Ratio", "$k$",
                   "Val. AUROC"]
    return out, notes


# ---------------------------------------------------------------------------
# 4b. RESOLVED TEMPORAL HOLDOUT (CONTEXT.md Section 18) AND CALIBRATION
# ---------------------------------------------------------------------------

def resolved_run_dir() -> Path:
    """Latest complete resolved-holdout run folder. run.py writes MANIFEST.json
    last, so a folder without it is incomplete and is skipped. Run ids start
    with a UTC timestamp (e.g. 20261114T144846Z_e020bdb), so the name order is
    the time order."""
    runs = sorted(p for p in RESOLVED.glob("*") if p.is_dir() and (p / "MANIFEST.json").exists())
    return runs[-1] if runs else RESOLVED / "missing_run"


def signed_n(value, digits: int) -> Raw:
    """Signed number in math mode with a chosen number of decimals."""
    return Raw(f"${float(value):+.{digits}f}$")


def ci_cell(lo, hi, digits: int = 4, sign: bool = True) -> Raw:
    """Confidence interval as [lo, hi]; signed (in math mode) for differences."""
    if sign:
        return Raw(f"[${float(lo):+.{digits}f}$, ${float(hi):+.{digits}f}$]")
    return Raw(f"[{float(lo):.{digits}f}, {float(hi):.{digits}f}]")


def sig_cell(value, sig: int = 4) -> Raw:
    """Number with about `sig` significant digits and no exponent (regression
    coefficients range from ~0.07 to ~10,000 depending on the series)."""
    import math
    v = float(value)
    if v == 0 or not math.isfinite(v):
        return Raw(f"${v:.0f}$")
    decimals = min(6, max(0, sig - 1 - int(math.floor(math.log10(abs(v))))))
    return Raw(f"${v:.{decimals}f}$")


def cmp_cell(text) -> Raw:
    """Arm comparison label such as 'C - B' with a proper minus sign."""
    return Raw(tex_escape(text).replace(" - ", " $-$ "))


def p_cell(value) -> Raw:
    """p-value with three decimals; below 0.001 printed as <0.001."""
    v = float(value)
    return Raw("$<0.001$" if v < 0.001 else f"${v:.3f}$")


def grid_note(df: pd.DataFrame, run: Path) -> str:
    """Table note naming the model/sampler combinations a table contains.
    While only the pilot (LR, no resampling) has run it says exactly that."""
    combos = sorted({(m, s) for m, s in zip(df["model"], df["sampler"])},
                    key=lambda ms: (MODEL_ORDER.index(ms[0]) if ms[0] in MODEL_ORDER else 99,
                                    SAMPLER_ORDER.index(ms[1]) if ms[1] in SAMPLER_ORDER else 99))
    if combos == [("LR", "none")]:
        text = "Pilot: LR, no resampling."
    elif all(s == "none" for _, s in combos):          # main-text variants: no-resampling rows only
        text = "Models (no resampling): " + ", ".join(m for m, _ in combos) + "."
    else:
        text = "Models and samplers: " + ", ".join(f"{m}/{SAMPLER_NAME.get(s, s)}" for m, s in combos) + "."
    return tex_escape(f"{text} Run {run.name}.")


def lr_params(text) -> str:
    """Compact selected hyperparameters. LR keeps its short form, e.g.
    'C 0.001, newton-cg'; any other model lists every tuned parameter as
    'name value', with pipeline prefixes (clf__, smt__) removed."""
    try:
        d = json.loads(text)
    except (TypeError, ValueError):
        return "--"
    if not isinstance(d, dict) or not d:
        return "--"
    if "clf__C" in d:
        return f"C {d['clf__C']:g}, {d.get('clf__solver', '')}".strip(", ")
    parts = []
    for k, v in d.items():
        name = k.split("__", 1)[-1]
        parts.append(f"{name} {v:g}" if isinstance(v, float) else f"{name} {v}")
    return ", ".join(parts)


# --- Main-text variants (no resampling only) -------------------------------
# A spec with main=True keeps only the "none" sampler rows (one block per model, all arms) and adds a
# note pointing to the full table (all samplers) in Appendix C. The full tables are unchanged.

def main_only(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """The no-resampling rows for a main-text variant; the whole frame otherwise."""
    return df[df["sampler"] == "none"].copy() if spec.get("main") else df


# With arm D there are seven comparisons per model. The main-text tables keep the ones the chapter discusses;
# the full tables in Appendix C keep all of them.
MAIN_RQ4_COMPARISONS = ["B - A", "C - B", "D - A", "D - D_placebo"]
MAIN_RQ5_COMPARISONS = ["C - B", "C - A", "D - A"]


def main_note(spec: dict) -> list:
    """Note of a main-text variant: what it shows and where the full table is."""
    if not spec.get("main"):
        return []
    return ["Main-text table: the no-resampling configuration, which was pre-specified; all samplers and comparisons are in "
            f"Appendix~C (Table~\\ref{{{spec['full_label']}}})."]


# --- Grouped layout (resolved-holdout and calibration tables) ---------------
# Model and sampler are group header rows rather than columns; each 95% CI sits on a
# second line under its estimate; the body is \footnotesize (never scaled). Tables
# that can grow past ~35 rows with the full grid are longtables that break across
# pages and repeat their header.

class Sub(str):
    """A sub-heading row inside a group (e.g. the 150-day / 120-day bound)."""


class GroupedTable:
    """columns: list of (header, align); groups: list of (title or None, rows);
    a row is a list of cells, a cell is a value or an (estimate, ci) pair, or the
    row is a Sub(...) sub-heading."""

    def __init__(self, columns, groups):
        self.columns = columns
        self.groups = groups

    @property
    def n_rows(self):
        return sum(1 for _, rows in self.groups for r in rows if not isinstance(r, Sub))

    def __len__(self):                  # data rows, as len(df) for the classic tables (manifest, log)
        return self.n_rows


def group_title(model, sampler) -> str:
    """Group header text, e.g. 'LR, no resampling' or 'RF, SMOTE'."""
    s = "no resampling" if sampler in ("none", "NA", "baseline") else SAMPLER_NAME.get(sampler, sampler)
    return f"{model}, {s}"


def groups_by_model_sampler(df, row_fn):
    """[(title, rows)] in the order of df (already sorted); row_fn(sub_df) -> rows."""
    out = []
    for (m, s), sub in df.groupby(["model", "sampler"], sort=False):
        out.append((group_title(m, s), row_fn(sub)))
    return out


def two_line_header(text) -> str:
    """Header cell; a '\n' in the text becomes a line break (core LaTeX, no makecell)."""
    if "\n" not in text:
        return text
    return r"\begin{tabular}[b]{@{}c@{}}" + r"\\".join(text.split("\n")) + r"\end{tabular}"


def f4(value) -> str:
    """Four decimals, as the old renderer printed unformatted floats."""
    return fmt_cell(value, "f4")


def render_grouped(t: GroupedTable, spec: dict, notes: list) -> str:
    """LaTeX for a GroupedTable: a float (table + tabular) or a longtable."""
    ncol = len(t.columns)
    # No padding at the outer edges (@{}); the gap between columns is 2 x tabcolsep (spec "tabcolsep",
    # default 6pt = LaTeX's default). Narrowing the gap is how the widest tables fit without scaling.
    align = "@{}" + "".join(a for _, a in t.columns) + "@{}"
    sep = spec.get("tabcolsep", "6pt")
    long = spec.get("long", False)
    nb = r"\\*" if long else r"\\"          # \\* = no page break after this row (longtable)
    header = " & ".join(two_line_header(h) for h, _ in t.columns) + r" \\"

    body = []
    for gi, (title, rows) in enumerate(t.groups):
        if title is not None:
            if gi > 0:
                body.append(r"\midrule")
            body.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\textit{{{tex_escape(title)}}}}} {nb}")
        for row in rows:
            if isinstance(row, Sub):
                body.append(rf"\multicolumn{{{ncol}}}{{l}}{{{row}}} {nb}")
                continue
            est = [c[0] if isinstance(c, tuple) else c for c in row]
            cis = [c[1] if isinstance(c, tuple) else "" for c in row]
            has_ci = any(isinstance(c, tuple) for c in row)
            body.append(" & ".join(str(x) for x in est) + (f" {nb}" if has_ci else r" \\"))
            if has_ci:
                body.append(" & ".join(str(x) for x in cis) + r" \\")
                body.append(r"\addlinespace[2pt]")
    if body and body[-1].startswith(r"\addlinespace"):
        body.pop()

    head = [f"% AUTO-GENERATED by export_results_to_thesis.py on {datetime.now():%Y-%m-%d %H:%M}"]
    for src in spec["sources"]:
        if src.exists():
            head.append(f"% source: {rel(src)} (modified {datetime.fromtimestamp(src.stat().st_mtime):%Y-%m-%d %H:%M})")
    head.append("% Do not edit by hand: re-run the script after the results change.")
    note_par = (r"\par\vspace{3pt}{\footnotesize\raggedright " + " ".join(notes) + r"\par}") if notes else ""

    if not long:
        lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
                 rf"\caption{{{spec['caption']}}}", rf"\label{{{spec['label']}}}",
                 rf"{{\footnotesize\setlength{{\tabcolsep}}{{{sep}}}", rf"\begin{{tabular}}{{{align}}}",
                 r"\toprule", header, r"\midrule",
                 *body, r"\bottomrule", r"\end{tabular}", r"\par}"]
        if note_par:
            lines.append(note_par)
        lines.append(r"\end{table}")
    else:
        # longtable: caption + label on the first page; header repeated on every page.
        lines = [rf"\begingroup\footnotesize\setlength{{\LTpost}}{{0pt}}\setlength{{\tabcolsep}}{{{sep}}}",
                 rf"\begin{{longtable}}{{{align}}}",
                 rf"\caption{{{spec['caption']}}}\label{{{spec['label']}}} \\",
                 r"\toprule", header, r"\midrule", r"\endfirsthead",
                 rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\textit{{Table \thetable\ (continued)}}}} \\",
                 r"\toprule", header, r"\midrule", r"\endhead",
                 r"\midrule", rf"\multicolumn{{{ncol}}}{{r@{{}}}}{{\textit{{continued on next page}}}} \\",
                 r"\endfoot", r"\bottomrule", r"\endlastfoot",
                 *body, r"\end{longtable}"]
        if note_par:
            lines.append(note_par)
        lines.append(r"\endgroup")
    return "\n".join(head + lines) + "\n"


def build_resolved_population(spec):
    (src,) = spec["sources"]
    df = read_csv(src)
    # Population, then the primary split, then the sensitivity split (configured, not run).
    label = {("population", "all"): "All loans", ("split_primary", "train"): "Train",
             ("split_primary", "test"): "Test",
             ("split_sensitivity_not_run", "train"): "Sensitivity train (not run)",
             ("split_sensitivity_not_run", "test"): "Sensitivity test (not run)"}
    order = list(label)
    df["_key"] = list(zip(df["level"], df["group"]))
    df = df[df["_key"].isin(order)].copy()
    df["_rank"] = df["_key"].map(order.index)
    df = df.sort_values("_rank").reset_index(drop=True)
    notes = ["36-month loans issued up to the derived cutoff (2013-11) that had reached a final status "
             "by the April 2017 snapshot. Early default: charged off within 12 months of issue (150-day bound)."]
    # Grouped layout (the flat one did not fit the text width unscaled): the population row, then the
    # primary and the sensitivity split as groups with Train / Test rows.
    group_of = {"population": None, "split_primary": "Primary split",
                "split_sensitivity_not_run": "Sensitivity split (configured, not run)"}
    row_label = {"all": "All loans", "train": "Train", "test": "Test"}
    groups = []
    for level, sub in df.groupby("level", sort=False):
        rows = [[row_label.get(r["group"], r["group"]), f"{r['first_month']} to {r['last_month']}",
                 fmt_cell(r["n_issue_months"], "int"), fmt_cell(r["n_loans"], "int"),
                 fmt_cell(r["n_defaults"], "int"),
                 f"{100 * r['default_rate']:.2f}",                    # two-decimal percentages, as before
                 fmt_cell(r["n_early12"], "int"), f"{100 * r['early12_rate']:.2f}"]
                for _, r in sub.iterrows()]
        groups.append((group_of.get(level, level), rows))
    cols = [("Sample", "l"), ("Issue months", "l"), ("Months", "r"), ("Loans", "r"), ("Defaults", "r"),
            ("Default\nrate (\\%)", "r"), ("Early\ndefaults", "r"), ("Early\nrate (\\%)", "r")]
    return GroupedTable(cols, groups), notes


def build_resolved_cutoff_check(spec):
    (src,) = spec["sources"]
    df = read_csv(src)
    df = df[(df["issue_month"] >= "2013-06") & (df["issue_month"] <= "2014-08")].copy()
    df["share_pct"] = 100 * df["share_resolved"]
    df["in_sample"] = ["Yes" if m <= "2013-11" else "No" for m in df["issue_month"]]
    notes = ["All 36-month loans in the raw LoanStats files by issue month (credit-policy loans excluded). "
             "Resolved: Fully Paid or Charged Off at the April 2017 snapshot. Cutoff = snapshot $-$ 36 months "
             "$-$ 5 months (150-day charge-off rule) = 2013-11."]
    out = df[["issue_month", "n_issued", "n_fully_paid", "n_charged_off", "n_resolved", "share_pct", "in_sample"]]
    out.columns = ["Issue month", "Issued", "Fully paid", "Charged off", "Resolved", "Resolved (\\%)", "In sample"]
    return out, notes


def build_resolved_composition(spec):
    (src,) = spec["sources"]
    df = read_csv(src)
    df = df[(df["population"] == "main") & df["series"].isin(RES_COMP_SERIES) & df["mev"].isin(list(RES_COMP_MEV))]
    # One group per series; one row per regressor; levels and first differences side by side,
    # each coefficient with its 95% CI on the line below.
    groups = []
    for series in RES_COMP_SERIES:
        rows, label = [], None
        for mev in RES_COMP_MEV:
            lv = df[(df["series"] == series) & (df["mev"] == mev) & (df["spec"] == "levels_spline_trend")]
            fd = df[(df["series"] == series) & (df["mev"] == mev) & (df["spec"] == "first_differences")]
            if lv.empty or fd.empty:
                continue
            lv, fd = lv.iloc[0], fd.iloc[0]
            label = lv["series_label"]
            rows.append([tex_escape(RES_COMP_MEV[mev]),
                         (sig_cell(lv["b"]), Raw(f"[{sig_cell(lv['ci_low'])}, {sig_cell(lv['ci_high'])}]")),
                         p_cell(lv["p_bh"]),
                         (sig_cell(fd["b"]), Raw(f"[{sig_cell(fd['ci_low'])}, {sig_cell(fd['ci_high'])}]")),
                         p_cell(fd["p_bh"])])
        if rows:
            groups.append((label, rows))
    # Counts of BH-significant results over all 210 tests per specification (main population).
    allm = read_csv(src)
    allm = allm[allm["population"] == "main"]
    n_lv = int(((allm["spec"] == "levels_spline_trend") & (allm["p_bh"] < 0.05)).sum())
    n_fd = int(((allm["spec"] == "first_differences") & (allm["p_bh"] < 0.05)).sum())
    n_tests = int((allm["spec"] == "levels_spline_trend").sum())
    # R2 of the unemployment-rate level on the spline trend (same for every series; read, not typed).
    r2_un = float(allm[(allm["spec"] == "levels_spline_trend") & (allm["mev"] == "UNRATE_level")]
                  ["r2_mev_on_trend"].iloc[0])
    notes = [f"OLS of each monthly composition series on one MEV (latest value published by the issue month), 2010-01 to 2016-12 (84 months); "
             "levels with a natural cubic spline trend (3 df), and first differences; Newey--West 95\\% CIs (6 lags). "
             f"BH $p$: Benjamini--Hochberg within each specification ({n_tests} tests). "
             f"BH-significant at 5\\%: {n_lv} of {n_tests} in levels, {n_fd} of {n_tests} in first differences. "
             "The unemployment-rate level is almost collinear with the trend over 2010--2016 "
             f"($R^2 = {r2_un:.2f}$ on the spline trend), so its levels coefficients are unstable. "
             "Credit-policy loans excluded. All series and MEVs: rq2\\_composition/regressions.csv."]
    cols = [("MEV", "l"), ("Levels $b$\n(95\\% CI)", "c"), ("BH $p$", "c"),
            ("First diff. $b$\n(95\\% CI)", "c"), ("BH $p$", "c")]
    return GroupedTable(cols, groups), notes


def build_resolved_rq4_summary(spec):
    (src,) = spec["sources"]
    run = src.parent.parent
    df = main_only(read_csv(src), spec)
    df = sort_by(df, [("model", MODEL_ORDER), ("sampler", SAMPLER_ORDER), ("arm", list(RES_ARM_NAME))])
    note = grid_note(df, run)
    n, rate = int(df["n"].iloc[0]), 100 * float(df["event_rate"].iloc[0])
    notes = [note, f"Target: default. Test set: {n:,} loans issued 2013-01 to 2013-11 ({rate:.2f}\\% default). "
             "95\\% CI: bootstrap clustered by issue month (1,000 resamples). CITL: mean prediction minus "
             "observed rate. LR standardised (scaler, then sampler, then LR) in this design only."] + main_note(spec)

    def rows(sub):
        return [[tex_escape(RES_ARM_NAME.get(r["arm"], r["arm"])),
                 (f4(r["auroc"]), ci_cell(r["auroc_ci_low"], r["auroc_ci_high"], sign=False)),
                 f4(r["pr_auc"]), f4(r["brier"]), f4(r["logloss"]), signed_n(r["citl"], 4),
                 f4(r["cal_slope"]), f4(r["ece"])] for _, r in sub.iterrows()]

    cols = [("Arm", "l"), ("AUROC\n(95\\% CI)", "c"), ("PR-AUC", "c"), ("Brier", "c"), ("Log loss", "c"),
            ("CITL", "c"), ("Cal. slope", "c"), ("ECE", "c")]
    return GroupedTable(cols, groups_by_model_sampler(df, rows)), notes


def build_resolved_rq4_hyperparams(spec):
    """Selected hyperparameters per model, sampler and arm (the former 'Tuned' column)."""
    (src,) = spec["sources"]
    run = src.parent.parent
    df = read_csv(src)
    df = sort_by(df, [("model", MODEL_ORDER), ("sampler", SAMPLER_ORDER), ("arm", list(RES_ARM_NAME))])
    notes = [grid_note(df, run), "Target: default. LR and RF: GridSearchCV over Mizzi's grids with TimeSeriesSplit "
             "(3 folds, AUROC); XGBoost and LightGBM: Optuna (100 trials) on the last 12 training months; MLP: "
             "Mizzi's fixed architecture. Pipeline prefixes (clf\\_\\_, smt\\_\\_) removed; full values in the "
             "run's best\\_params/ folder."]

    def rows(sub):
        return [[tex_escape(RES_ARM_NAME.get(r["arm"], r["arm"])), tex_escape(lr_params(r["best_params"]))]
                for _, r in sub.iterrows()]

    cols = [("Arm", "l"), ("Selected hyperparameters", r">{\raggedright\arraybackslash}p{8.6cm}")]
    return GroupedTable(cols, groups_by_model_sampler(df, rows)), notes


def build_resolved_rq4_comparisons(spec):
    (src,) = spec["sources"]
    run = src.parent.parent
    df = main_only(read_csv(src), spec)
    if spec.get("main"):
        df = df[df["comparison"].isin(MAIN_RQ4_COMPARISONS)]
    df = sort_by(df, [("model", MODEL_ORDER), ("sampler", SAMPLER_ORDER), ("comparison", RES_COMPARISON_ORDER)])
    note = grid_note(df, run)
    k = int(df["n_clusters"].iloc[0])
    notes = [note, "Target: default. Difference = second arm minus first (positive $\\Delta$ AUROC is better; "
             "positive $\\Delta$ Brier, log loss, $|$CITL$|$ is worse). Paired bootstrap clustered by issue month "
             f"({k} clusters, 1,000 resamples). "
             + ("H4.1: B $-$ A; H4.2: C $-$ B; H4.3: D $-$ A and D $-$ D\\_placebo." if spec.get("main") else
                "H4.1: B $-$ A; H4.2: C $-$ B (primary) and C $-$ A; "
                "H4.3: D $-$ A (primary), D $-$ C, D\\_placebo $-$ A and D $-$ D\\_placebo.")] + main_note(spec)

    def rows(sub):
        out = []
        for _, r in sub.iterrows():
            # Differences are small (1e-5 for B - A), so five decimals.
            row = [cmp_cell(r["comparison"])]
            for m in ["auroc", "brier", "logloss", "abs_citl"]:
                row.append((signed_n(r[f"d_{m}"], 5), ci_cell(r[f"d_{m}_ci_low"], r[f"d_{m}_ci_high"], 5)))
            out.append(row)
        return out

    cols = [("Comparison", "l"), ("$\\Delta$ AUROC", "c"), ("$\\Delta$ Brier", "c"), ("$\\Delta$ log loss", "c"),
            ("$\\Delta$ $|$CITL$|$", "c")]
    return GroupedTable(cols, groups_by_model_sampler(df, rows)), notes


def build_resolved_rq5_early_late(spec):
    auroc_csv, gains_csv = spec["sources"]
    run = auroc_csv.parent.parent
    au = main_only(read_csv(auroc_csv), spec)
    g = main_only(read_csv(gains_csv), spec)
    # Primary (150-day) bound and the 120-day sensitivity bound; the "150day" rows repeat the primary.
    # The main-text table shows the primary bound only.
    g = g[g["bound"].isin(["primary"] if spec.get("main") else ["primary", "120day"])].copy()
    g = sort_by(g, [("model", MODEL_ORDER), ("sampler", SAMPLER_ORDER), ("bound", ["primary", "120day"]),
                    ("comparison", ["C - A", "C - B", "B - A"])])
    note = grid_note(g, run)
    bound_name = {"primary": "150-day (primary)", "120day": "120-day"}
    # Group AUROCs (primary bound) and group sizes go in the note.
    ap = au[au["bound"] == "primary"]
    parts = []
    for (m, s), sub in ap.groupby(["model", "sampler"], sort=False):
        by_arm = sub.pivot_table(index="arm", columns="group", values="auroc", aggfunc="first")
        txt = "; ".join(f"{a} {by_arm.loc[a, 'early']:.3f} / {by_arm.loc[a, 'late']:.3f}" for a in by_arm.index)
        parts.append(f"{m}/{SAMPLER_NAME.get(s, s)}: {txt}")
    p0 = ap.iloc[0]
    n_late = int(ap[ap["group"] == "late"]["n_defaulters"].iloc[0])
    n_early = int(ap[ap["group"] == "early"]["n_defaulters"].iloc[0])
    n_e120 = int(au[(au["bound"] == "120day") & (au["group"] == "early")]["n_defaulters"].iloc[0])
    notes = [note, "Models trained on the default target (no new fits). Gain = AUROC of the second arm minus the "
             "first, computed separately for early defaulters (charged off within 12 months) and late defaulters, "
             f"each against the same {int(p0['n_non_defaulters']):,} non-defaulters; test set {n_early:,} early "
             f"({n_e120:,} with the 120-day bound) and {n_late:,} late defaulters. H5.1 expects early $-$ late $>0$ "
             "for the MEV comparisons. Paired bootstrap clustered by issue month. "
             "Group AUROC early / late (150-day bound): " + tex_escape("; ".join(parts)) + "."] + main_note(spec)

    def rows(sub):
        out = []
        for bound, bsub in sub.groupby("bound", sort=False):
            if not spec.get("main"):
                out.append(Sub(f"Bound: {bound_name.get(bound, bound)}"))   # bound as a sub-group row
            for _, r in bsub.iterrows():
                row = [cmp_cell(r["comparison"])]
                for c in ["gain_early", "gain_late", "early_minus_late"]:
                    # Five decimals: several bounds lie within 0.00005 of zero.
                    row.append((signed_n(r[c], 5), ci_cell(r[f"{c}_ci_low"], r[f"{c}_ci_high"], 5)))
                out.append(row)
        return out

    cols = [("Comparison", "l"), ("Gain early", "c"), ("Gain late", "c"), ("Early $-$ late", "c")]
    return GroupedTable(cols, groups_by_model_sampler(g, rows)), notes


def build_resolved_rq5_early_model(spec):
    """(a) Dedicated early-default model: metrics by arm."""
    summary_csv = spec["sources"][0]
    run = summary_csv.parent.parent
    df = main_only(read_csv(summary_csv), spec)
    df = sort_by(df, [("model", MODEL_ORDER), ("sampler", SAMPLER_ORDER), ("arm", list(RES_ARM_NAME))])
    note = grid_note(df, run)
    n, rate = int(df["n"].iloc[0]), 100 * float(df["event_rate"].iloc[0])
    # The main-text (a) points to the main-text (b); the full (a) to the full (b).
    vs_label = "tab:resolved-rq5-early-vs-general" + ("-main" if spec.get("main") else "")
    notes = [note, f"Dedicated model: trained on the early-default target (charged off within 12 months); test set "
             f"{n:,} loans, {rate:.2f}\\% early defaults. Dedicated versus general model and the arm differences: "
             f"Table~\\ref{{{vs_label}}}."] + main_note(spec)

    def rows(sub):
        return [[tex_escape(RES_ARM_NAME.get(r["arm"], r["arm"])),
                 (f4(r["auroc"]), ci_cell(r["auroc_ci_low"], r["auroc_ci_high"], sign=False)),
                 f4(r["pr_auc"]), f4(r["brier"]), signed_n(r["citl"], 4), f4(r["cal_slope"])]
                for _, r in sub.iterrows()]

    cols = [("Arm", "l"), ("AUROC\n(95\\% CI)", "c"), ("PR-AUC", "c"), ("Brier", "c"), ("CITL", "c"),
            ("Cal. slope", "c")]
    return GroupedTable(cols, groups_by_model_sampler(df, rows)), notes


def build_resolved_rq5_early_vs_general(spec):
    """(b) Dedicated minus general model on early defaults, and the dedicated model's arm differences."""
    dvg_csv, comp_csv = spec["sources"]
    run = dvg_csv.parent.parent
    d = main_only(read_csv(dvg_csv), spec)
    c = main_only(read_csv(comp_csv), spec)
    if spec.get("main"):
        c = c[c["comparison"].isin(MAIN_RQ5_COMPARISONS)]
    d = sort_by(d, [("model", MODEL_ORDER), ("sampler", SAMPLER_ORDER), ("arm", list(RES_ARM_NAME))])
    c = sort_by(c, [("model", MODEL_ORDER), ("sampler", SAMPLER_ORDER), ("comparison", RES_COMPARISON_ORDER)])
    notes = [grid_note(d, run), "Dedicated vs general: both scored against the early-default target on the same "
             "loans, general = the default-target model of the same arm (H5.2 expects $\\Delta>0$). Arm differences "
             "of the dedicated model: second arm minus first. Paired bootstrap clustered by issue month."] + main_note(spec)

    def rows(key_df):
        m, s = key_df["model"].iloc[0], key_df["sampler"].iloc[0]
        out = [Sub("Dedicated $-$ general model")]
        for _, r in key_df.iterrows():
            out.append([f"Arm {tex_escape(r['arm'])}", f4(r["auroc_general"]),
                        (signed_n(r["d_auroc"], 4), ci_cell(r["d_auroc_ci_low"], r["d_auroc_ci_high"])),
                        (signed_n(r["d_pr_auc"], 4), ci_cell(r["d_pr_auc_ci_low"], r["d_pr_auc_ci_high"]))])
        cc = c[(c["model"] == m) & (c["sampler"] == s)]
        if len(cc):
            out.append(Sub("Dedicated model, arm differences"))
            for _, r in cc.iterrows():
                out.append([cmp_cell(r["comparison"]), "--",
                            (signed_n(r["d_auroc"], 5), ci_cell(r["d_auroc_ci_low"], r["d_auroc_ci_high"], 5)),
                            "--"])
        return out

    cols = [("Contrast", "l"), ("General AUROC", "c"), ("$\\Delta$ AUROC", "c"), ("$\\Delta$ PR-AUC", "c")]
    return GroupedTable(cols, groups_by_model_sampler(d, rows)), notes


def build_calibration_mev_comparisons(spec):
    (src,) = spec["sources"]
    df = read_csv(src)
    # No-resampling rows only. Exp01 rows (source "exp01") are left out: Exp01 is superseded by the
    # resolved holdout (CONTEXT.md Section 18) and its outputs are not reused.
    df = df[(df["sampler"] == "none") & (df["source"] != "exp01")].copy()
    df = sort_by(df, [("model", MODEL_ORDER)])
    notes = ["Dynamic design, no resampling, 35 test windows. Difference = MEV run minus reference run "
             "(positive = worse for Brier, log loss and $|$CITL$|$). 95\\% CI: paired bootstrap clustered by "
             "test window. LR/RF: per-loan national MEVs, state MEVs and the state placebo against the no-MEV run; "
             "MLP: Steps 3 and 4a against Step 2."]
    groups = []
    for model, sub in df.groupby("model", sort=False):
        rows = []
        for _, r in sub.iterrows():
            # Labels such as "step 4a (state_plus_dummies) vs step 2" may break after an underscore.
            row = [Raw(tex_escape(r["comparison"]).replace(r"\_", r"\_\allowbreak{}"))]
            for m in ["brier", "logloss", "abs_citl"]:
                row.append((signed_n(r[f"d_{m}"], 5), ci_cell(r[f"d_{m}_ci_low"], r[f"d_{m}_ci_high"], 5)))
            row.append(signed_n(r["d_auroc"], 4))
            rows.append(row)
        groups.append((model, rows))
    cols = [("Comparison", r">{\raggedright\arraybackslash}p{2.8cm}"), ("$\\Delta$ Brier", "c"),
            ("$\\Delta$ log loss", "c"), ("$\\Delta$ $|$CITL$|$", "c"), ("$\\Delta$ AUROC", "c")]
    return GroupedTable(cols, groups), notes


# ---------------------------------------------------------------------------
# 4c. H3.3 AND THE AUROC TESTS (H1.5, H1.6, H3.1, H3.2), added 2026-12-16
# ---------------------------------------------------------------------------

H33_METRIC = {"abs_citl": Raw("$|$CITL$|$"), "abs_slope_minus_1": Raw("$|$slope $-$ 1$|$"), "brier": "Brier"}
H33_METRIC_ORDER = ["abs_citl", "abs_slope_minus_1", "brier"]
H33_GROUPING = {"size": "size, small minus large states",
                "conditions": "economic conditions, weakest minus strongest unemployment improvement"}
TESTS_BOOT_NOTE = ("Paired cluster bootstrap over the 35 test windows (1,000 resamples, seed 935, one draw matrix "
                   "shared by all tests); 95\\% percentile intervals in brackets.")
TESTS_EXPLORATORY_NOTE = ("Test rules set on 16 December 2026, after the point estimates had been seen, so these "
                          "tests are exploratory.")


def _yes_no(v) -> str:
    return "Yes" if str(v).strip().lower() in ("true", "1", "yes") else "No"


def _est_ci(r, est="estimate", lo="ci_low", hi="ci_high", digits=4):
    return (signed_n(r[est], digits), ci_cell(r[lo], r[hi], digits))


def build_h3_3_decision(spec):
    """H3.3 support per grouping and model (decision 50)."""
    (src,) = spec["sources"]
    df = read_csv(src)
    df = sort_by(df, [("grouping", ["size", "conditions"]), ("model", MODEL_ORDER)])
    out = pd.DataFrame({
        "Grouping": df["grouping"].map({"size": "Size", "conditions": "Conditions"}).astype(str),
        "Model": df["model"],
        "State $q<0.05$": [f"{int(n)} of {int(t)}" for n, t in zip(df["state_significant"], df["n_state_tests"])],
        "Directions": [tex_escape(str(d).replace(",", ", ")) if int(n) else "--"
                       for d, n in zip(df["state_significant_directions"].fillna(""), df["state_significant"])],
        "Placebo $q<0.05$": [f"{int(n)} of {int(t)}" for n, t in zip(df["placebo_significant"], df["n_placebo_tests"])],
        "Supported": df["supported"].map(_yes_no)})
    notes = ["Supported if at least one state-MEV difference in calibration gain has $q<0.05$ (either direction) "
             "and none of the 18 placebo differences of the same grouping and model has $q<0.05$. "
             "Benjamini--Hochberg over the 216 headline tests. " + TESTS_BOOT_NOTE]
    return out, notes


def build_h3_3_headline(spec):
    """H3.3 headline tests: difference in calibration gain between contrasted groups, state MEVs and placebo."""
    (src,) = spec["sources"]
    df = read_csv(src)
    groups = []
    for model in [m for m in MODEL_ORDER if m in set(df["model"])]:
        for grouping in ["size", "conditions"]:
            sub = df[(df["model"] == model) & (df["grouping"] == grouping)]
            rows = []
            for s in [x for x in SAMPLER_ORDER if x in set(sub["sampler"])]:
                for m in H33_METRIC_ORDER:
                    st = sub[(sub["sampler"] == s) & (sub["metric"] == m) & (sub["run"] == "state")].iloc[0]
                    pl = sub[(sub["sampler"] == s) & (sub["metric"] == m) & (sub["run"] == "placebo")].iloc[0]
                    rows.append([SAMPLER_NAME.get(s, s), H33_METRIC[m],
                                 _est_ci(st, "diff_gain"), p_cell(st["q_bh"]),
                                 _est_ci(pl, "diff_gain"), p_cell(pl["q_bh"])])
            groups.append((f"{model}, {H33_GROUPING[grouping]}", rows))
    cols = [("Sampling", "l"), ("Metric", "l"), ("State MEVs", "c"), ("$q$", "r"), ("Placebo", "c"), ("$q$", "r")]
    notes = ["Gain = metric of the no-MEV run minus metric of the MEV run (positive = better calibration). "
             "Each cell is the difference in gain between the two contrasted groups; a positive value is the "
             "direction expected in advance (larger gain in small states and in the weakest-improvement group). "
             "$q$: Benjamini--Hochberg over the 216 headline tests. " + TESTS_BOOT_NOTE]
    return GroupedTable(cols, groups), notes


def build_auroc_tests_decision(spec):
    """Support for H1.5, H1.6, H3.1 and H3.2 under the rules of 16 December 2026."""
    (src,) = spec["sources"]
    df = read_csv(src)
    order = {"H1.5": 0, "H1.6": 1, "H3.1": 2, "H3.2": 3}
    df["model"] = df["model"].fillna("").replace({"nan": ""})
    df["_h"] = df["hypothesis"].map(order)
    df["_m"] = df["model"].map(lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else -1)
    df = df.sort_values(["_h", "_m"])

    def n_or_dash(v):
        return "--" if pd.isna(v) or str(v) in ("", "nan") else str(int(float(v)))
    out = pd.DataFrame({
        "Hypothesis": df["hypothesis"].replace(THESIS_HYP), "Model": [m if m else "MLP" for m in df["model"]],
        "Tests": df["n_tests"].astype(int).astype(str),
        "Significant gains": df["n_sig_gain"].astype(int).astype(str),
        "Significant losses": df["n_sig_loss"].astype(int).astype(str),
        "Placebo gains": [n_or_dash(v) for v in df["n_placebo_sig_gain"]],
        "Supported": df["supported"].map(_yes_no)})
    notes = ["Significant: $q<0.05$ within the hypothesis's Benjamini--Hochberg family (H1.2: 12 tests; H1.3: 7; "
             "H3.1: 18; H3.2: 36). For H3.2 the tests column counts the state-MEV and placebo tests of each model; "
             "gains and losses are those of the state MEVs. H1.2 also requires the lower 95\\% bound of the AUROC "
             "difference to be above $-0.005$. " + TESTS_EXPLORATORY_NOTE]
    return out, notes


def build_auroc_tests_h3(spec):
    """H3.1 and H3.2: pooled AUROC difference from the no-MEV run, with interval and q."""
    (src,) = spec["sources"]
    df = read_csv(src)
    groups = []
    for model in [m for m in MODEL_ORDER if m in set(df["model"])]:
        rows = []
        for s in [x for x in SAMPLER_ORDER if x in set(df["sampler"])]:
            row = [SAMPLER_NAME.get(s, s)]
            for v in ("national", "state", "placebo"):
                r = df[(df["model"] == model) & (df["sampler"] == s) & (df["variant"] == v)].iloc[0]
                row += [_est_ci(r), p_cell(r["q_bh"])]
            rows.append(row)
        groups.append((model, rows))
    cols = [("Sampling", "l"), ("National MEVs", "c"), ("$q$", "r"), ("State MEVs", "c"), ("$q$", "r"),
            ("Placebo", "c"), ("$q$", "r")]
    notes = ["$\\Delta$ pooled AUROC (all 173,500 test predictions) of the MEV run minus the no-MEV run of the same "
             "model and sampler. $q$: Benjamini--Hochberg within H3.1 (the 18 national-MEV tests) and within H3.2 "
             "(the 36 state-MEV and placebo tests). MLP: Step 2 is the no-MEV run. " + TESTS_BOOT_NOTE + " "
             + TESTS_EXPLORATORY_NOTE]
    return GroupedTable(cols, groups), notes


def build_h4_3_tests(spec):
    """H4.3: pooled AUROC of arm D against arms A and C, and of the placebo against arm A (resolved holdout)."""
    (src,) = spec["sources"]
    df = read_csv(src)
    rows = []
    for model in [m for m in MODEL_ORDER if m in set(df["model"])]:
        row = [model]
        for c in ("D - A", "D - C", "D_placebo - A"):
            r = df[(df["model"] == model) & (df["comparison"] == c)].iloc[0]
            # Five decimals, as in the other resolved-holdout comparisons (some bounds are near zero).
            row += [(signed_n(r["estimate"], 5), ci_cell(r["ci_low"], r["ci_high"], 5)), p_cell(r["q_bh"])]
        rows.append(row)
    cols = [("Model", "l"), ("D $-$ A", "c"), ("$q$", "r"), ("D $-$ C", "c"), ("$q$", "r"),
            ("D placebo $-$ A", "c"), ("$q$", "r")]
    notes = ["$\\Delta$ AUROC on the 89,331 test loans, no resampling, target: default. A: borrower features; C: A + "
             "national MEVs; D: A + state MEVs; D placebo: A + permuted state MEVs. $q$: Benjamini--Hochberg over the "
             "15 tests. Paired bootstrap clustered by issue month (11 clusters, 1,000 resamples, seed 935); 95\\% "
             "percentile intervals in brackets. Test rule set on 16 December 2026, before any result of arm D."]
    return GroupedTable(cols, [(None, rows)]), notes


def build_auroc_tests_h3_secondary(spec):
    """Secondary H3.1/H3.2 results (unadjusted): mean per-window AUROC difference, and state minus placebo."""
    (src,) = spec["sources"]
    df = read_csv(src)
    groups = []
    for model in [m for m in MODEL_ORDER if m in set(df["model"])]:
        rows = []
        for s in [x for x in SAMPLER_ORDER if x in set(df["sampler"])]:
            row = [SAMPLER_NAME.get(s, s)]
            for kind, v in (("mean_per_window_auroc", "national"), ("mean_per_window_auroc", "state"),
                            ("mean_per_window_auroc", "placebo"), ("state_minus_placebo_pooled_auroc", "state-placebo")):
                r = df[(df["kind"] == kind) & (df["model"] == model) & (df["sampler"] == s) & (df["variant"] == v)].iloc[0]
                row += [_est_ci(r), p_cell(r["p_unadjusted"])]
            rows.append(row)
        groups.append((model, rows))
    cols = [("Sampling", "l"), ("Window mean,\nnational", "c"), ("$p$", "r"), ("Window mean,\nstate", "c"),
            ("$p$", "r"), ("Window mean,\nplacebo", "c"), ("$p$", "r"), ("Pooled,\nstate $-$ placebo", "c"),
            ("$p$", "r")]
    notes = ["Secondary results, not deciding support; $p$ unadjusted. Window mean: difference in the mean of the "
             "35 per-window AUROCs, MEV run minus no-MEV run. Pooled, state $-$ placebo: pooled AUROC of the "
             "state-MEV run minus that of the placebo run. " + TESTS_BOOT_NOTE]
    return GroupedTable(cols, groups), notes


def build_h1_5_tests(spec):
    """H1.5: each MLP Step 1 configuration minus the Step 1 baseline, recall at 0.5, PR-AUC, AUROC margin."""
    tests_csv, auc_csv = spec["sources"]
    t, a = read_csv(tests_csv), read_csv(auc_csv)
    rows = []
    for arm in [x for x in SAMPLER_ORDER if x in set(t["arm"])]:
        rc = t[(t["arm"] == arm) & (t["metric"] == "recall_at_0.5")].iloc[0]
        pr = t[(t["arm"] == arm) & (t["metric"] == "pr_auc")].iloc[0]
        au = a[a["arm"] == arm].iloc[0]
        rows.append([SAMPLER_NAME.get(arm, arm), _est_ci(rc), p_cell(rc["q_bh"]), _est_ci(pr), p_cell(pr["q_bh"]),
                     _est_ci(au)])
    cols = [("Sampling", "l"), ("$\\Delta$ recall at 0.5", "c"), ("$q$", "r"), ("$\\Delta$ PR-AUC", "c"),
            ("$q$", "r"), ("$\\Delta$ AUROC", "c")]
    notes = ["MLP Step 1 (Mizzi's architecture), rerun on one machine (\\texttt{gpu2026}): each configuration minus "
             "the Step 1 run without class-imbalance handling, on the pooled predictions of the 35 test windows. "
             "Recall at the 0.5 threshold ($p \\ge 0.5$); PR-AUC as average precision. $q$: Benjamini--Hochberg "
             "over the 12 recall and PR-AUC tests. $\\Delta$ AUROC is not tested; its lower 95\\% bound must be "
             "above $-0.005$. " + TESTS_BOOT_NOTE + " " + TESTS_EXPLORATORY_NOTE]
    return GroupedTable(cols, [(None, rows)]), notes


def build_h1_6_tests(spec):
    """H1.6: MLP Step 2 (Optuna) minus Step 1 of the same configuration, pooled AUROC."""
    (src,) = spec["sources"]
    t = read_csv(src)
    rows = []
    for arm in [x for x in SAMPLER_ORDER if x in set(t["arm"])]:
        r = t[t["arm"] == arm].iloc[0]
        rows.append([SAMPLER_NAME.get(arm, arm), _est_ci(r), p_cell(r["p_boot"]), p_cell(r["q_bh"])])
    cols = [("Sampling", "l"), ("$\\Delta$ AUROC", "c"), ("$p$", "r"), ("$q$", "r")]
    notes = ["MLP Step 2 (Optuna-tuned architecture and resampling parameters) minus Step 1 (Mizzi's architecture) "
             "of the same configuration, both rerun on one machine (\\texttt{gpu2026}); pooled AUROC of the 35 test "
             "windows. $q$: Benjamini--Hochberg over the 7 tests. " + TESTS_BOOT_NOTE + " " + TESTS_EXPLORATORY_NOTE]
    return GroupedTable(cols, [(None, rows)]), notes


# ---------------------------------------------------------------------------
# 5. TABLE LIST: edit captions here
# ---------------------------------------------------------------------------

# --- Chapter 3 / Appendix D tables added 2026-12-05 ---

STATUS_GROUPS = [
    ("Kept (0)", ["Fully Paid"]),
    ("Kept (1)", ["Charged Off"]),
    ("Unresolved", ["Current", "In Grace Period", "Late (16-30 days)",
                                              "Late (31-120 days)", "Default"]),
    ("Credit policy",
     ["Does not meet the credit policy. Status:Fully Paid", "Does not meet the credit policy. Status:Charged Off"]),
]


def build_target_status(spec):
    """Raw LoanStats status of every loan issued 2007-2016, grouped into kept / excluded."""
    (src,) = spec["sources"]
    df = read_csv(src)
    counts = dict(zip(df["raw_loan_status"], df["n_loans"]))
    total = int(sum(counts.values()))
    rows = []
    for group, statuses in STATUS_GROUPS:
        for st in statuses:
            label = st.replace("Does not meet the credit policy. Status:", "Credit policy: ")
            rows.append([group, Raw(r"\emph{" + tex_escape(label) + "}"), int(counts[st]),
                         f"{100 * counts[st] / total:.1f}"])
        sub = sum(counts[st] for st in statuses)
        if len(statuses) > 1:
            rows.append([group, Raw(r"\textit{Subtotal}"), int(sub), f"{100 * sub / total:.1f}"])
    rows.append(["Total issued", Raw(""), total, "100.0"])
    unknown = set(counts) - {st for _, sts in STATUS_GROUPS for st in sts}
    if unknown:
        raise ValueError(f"unmapped status values: {sorted(unknown)}")
    notes = ["Raw LoanStats status at the April 2017 snapshot of all loans issued June 2007 to December 2016. "
             "Kept (0) and Kept (1): the two groups that form the dataset of Ferreira et al. and Mizzi "
             "(578{,}331 loans), with the value of \\texttt{loan\\_status}. Unresolved: excluded, loan not ended at the "
             "snapshot. Credit policy: excluded, labelled as not meeting LendingClub's credit policy (issued "
             "2007--2010)."]
    out = pd.DataFrame(rows, columns=["Group", "LendingClub status", "Loans", "Share (\\%)"])
    return out, notes


def build_vintage_incidence(spec):
    """Per issue quarter 2012Q1-2016Q4: loans issued, observed default rate, cumulative incidence at 9/12/24 m."""
    (src,) = spec["sources"]
    df = read_csv(src)
    df = df[(df["issue_quarter"] >= "2012Q1") & (df["issue_quarter"] <= "2016Q4")].copy()

    def cif(row, h):
        flag_edge = str(row[f"edge_affected_{h}m"]).strip().lower() == "true"
        val = row[f"cif_chargeoff_{h}m"]
        if row[f"n_at_risk_{h}m"] < 100 or val == "" or pd.isna(val):
            return "i"                                   # insufficient: < 100 loans at risk
        if flag_edge:
            return "e"                                   # affected by the snapshot edge
        return f"{100 * float(val):.2f}"

    out = pd.DataFrame({
        "Quarter": df["issue_quarter"],
        "Loans issued": df["n_vintage"].astype(int),
        "Default rate": [f"{100 * v:.1f}" for v in df["existing_default_rate_full"]],
        "CI 9 m": [cif(r, 9) for _, r in df.iterrows()],
        "CI 12 m": [cif(r, 12) for _, r in df.iterrows()],
        "CI 24 m": [cif(r, 24) for _, r in df.iterrows()],
    })
    notes = ["Loans issued: all loans issued in the quarter (1{,}319{,}098 in total, credit-policy loans excluded), "
             "the population of the cumulative-incidence estimates. Default rate: observed Charged Off share of the "
             "578{,}331 resolved loans of the dataset. CI $h$ m: Aalen--Johansen cumulative incidence of charge-off "
             "within $h$ months of issue, full repayment as a competing event, loans still running censored at "
             "April 2017 (150-day charge-off convention). Rates and incidences in \\%. e: affected by the snapshot edge; i: fewer than 100 loans "
             "still at risk at $h$ months."]
    return out, notes


def _vif_cell(v: float) -> Raw:
    if v >= 1000:
        mant, exp = f"{v:.2e}".split("e")
        return Raw(f"${mant}\\times10^{{{int(exp)}}}$")
    return Raw(f"{v:.1f}")


def build_vif_full(spec):
    """VIF of the 23 numeric features and the grade/sub-grade decodings, with each column's strongest
    Spearman partner (full dataset)."""
    vif_src, rho_src = spec["sources"]
    vif = read_csv(vif_src).sort_values("vif", ascending=False, kind="stable")
    rho = pd.read_csv(rho_src, index_col=0)
    rows = []
    for _, r in vif.iterrows():
        f = r["feature"]
        others = rho.loc[f].drop(f)
        partner = others.abs().idxmax()
        rows.append([Raw(r"\texttt{" + tex_escape(f) + "}"), _vif_cell(float(r["vif"])),
                     Raw(r"\texttt{" + tex_escape(partner) + "}"), Raw(f"${others[partner]:+.2f}$")])
    notes = ["All 578{,}331 loans of the full dataset, filled values included. VIF from an OLS of each column "
             "on the other 24 with a constant. Partner: the column with the largest absolute Spearman correlation "
             "with the row's column."]
    out = pd.DataFrame(rows, columns=["Column", "VIF", "Strongest partner", "Spearman $\\rho$"])
    return out, notes


def table_specs():
    run = resolved_run_dir()           # latest complete resolved-holdout run (Parts 2-3)
    specs = [
        dict(name="replication_static_lrrf", formats={"Target": "f2"}, build=build_static_lrrf, group="Model",
             sources=[LRRF / "static" / "results_refactar" / "auroc_summary.csv",
                      LRRF / "static" / "results" / "auroc_summary.csv"],
             caption="Static LR and RF replication against Mizzi's Table 3.7 (concatenated AUROC).",
             label="tab:repl-static-lrrf"),
        dict(name="replication_dynamic_lrrf", build=build_dynamic_lrrf, group="Model", resize=True,
             formats={"Target": "f2", "Window mean": "f3", "Window IQR": "f3", "Window 34": "f3"},
             sources=[LRRF / "dynamic" / "results" / "auroc_summary.csv",
                      LRRF / "dynamic" / "results" / "per_window_summary.csv"],
             caption="Dynamic LR and RF replication against Mizzi's Table 4.11.",
             label="tab:repl-dynamic-lrrf"),
        dict(name="replication_mlp", build=build_mlp_replication, formats={"Target": "f2", "C.1 row": "int"}, resize=True,
             sources=[REPL / "table_4_11_4_12_comparison.csv"],
             caption="Dynamic MLP replication: the architectures of Mizzi's Table 4.12.",
             label="tab:repl-mlp"),
        dict(name="replication_boosting_dynamic", build=build_boosting_dynamic, group="Model", resize=True,
             formats={"Target": "f2", "Window mean": "f3", "Window IQR": "f3", "Window 34": "f3"},
             sources=[BOOST / "boosting_replication_summary.csv"],
             caption="Dynamic XGBoost and LightGBM replication against Mizzi's Tables 4.15 and 4.18.",
             label="tab:repl-boosting-dynamic"),
        dict(name="replication_boosting_static", build=build_boosting_static, group="Model", resize=True,
             formats={"Window mean": "f3", "Window IQR": "f3", "Window 34": "f3"},
             sources=[BOOST / "boosting_replication_summary.csv"],
             caption="Static XGBoost and LightGBM replication (concatenated AUROC).",
             label="tab:repl-boosting-static"),
        dict(name="replication_boosting_appendixB", resize=True, build=build_boosting_appendix_b, group="Model",
             formats={"Max $|\\Delta|$": "f3", "Corr.": "f3"},
             sources=[BOOST / "appendixB_summary.csv"],
             caption="XGBoost and LightGBM per-window AUROC compared with Mizzi's Appendix B.",
             label="tab:repl-boosting-appendixB"),
        dict(name="extension_mev_dynamic_lrrf", build=build_mev_dynamic_lrrf, group="Model", resize=True,
             sources=[LRRF / "dynamic" / "results" / "auroc_summary.csv",
                      LRRF / "dynamic" / "results" / "per_window_summary.csv",
                      # publication-timed MEV reruns (aggregate_results.py dynamic --out-dir results_mev_pub)
                      LRRF / "dynamic" / "results_mev_pub" / "auroc_summary.csv"],
             caption="H3.1: dynamic LR, RF and MLP with national MEVs, all samplers: change in AUROC from the no-MEV run.",
             label="tab:ext-mev-dynamic-lrrf"),
        dict(name="extension_state_dynamic_lrrf", build=build_state_dynamic_lrrf, group="Model", resize=True,
             sources=[LRRF / "dynamic" / "results" / "auroc_summary.csv",
                      LRRF / "dynamic" / "results" / "per_window_summary.csv",
                      LRRF / "dynamic" / "results_mev_pub" / "auroc_summary.csv"],
             caption="H3.2: dynamic LR, RF and MLP with state MEVs and the placebo, all samplers: change in AUROC from the no-MEV run.",
             label="tab:ext-state-dynamic-lrrf"),
        dict(name="comparison_models_auroc", build=build_model_comparison, resize=True, align="l" + "r" * 9,
             sources=[LRRF / "static" / "results_refactar" / "auroc_summary.csv",
                      LRRF / "dynamic" / "results" / "auroc_summary.csv",
                      LRRF / "dynamic" / "results" / "per_window_summary.csv",
                      BOOST / "boosting_replication_summary.csv",
                      MLP_GPU / "summary" / "all_runs_summary.csv"],
             caption="Concatenated AUROC of every model by sampler, static (S) and dynamic (D) designs.",
             label="tab:comparison-models"),
        # Exp01 (extension_exp01_summary / extension_exp01_bootstrap) retired 2026-11-15: superseded by the
        # resolved holdout below (CONTEXT.md Section 18). Their old .tex files in the thesis repo are left in
        # place; build_exp01_* stay above only for the record.
        dict(name="extension_mlp_steps", resize=True, build=build_mlp_steps, group="Step",
             formats={"Brier": "f4"},
             sources=[MLP_GPU / "summary" / "all_runs_summary.csv"],
             caption="MLP extension: results of Steps 1, 2, 3 (national MEVs), 4a (state MEVs) and the placebo by sampling arm.",
             label="tab:ext-mlp-steps"),
        dict(name="extension_mlp_deltas", build=build_mlp_deltas,
             sources=[MLP_GPU / "summary" / "all_runs_summary.csv"],
             caption="MLP extension: AUROC change from Step 2 when national MEVs, state MEVs or the placebo are added.",
             label="tab:ext-mlp-deltas"),
        dict(name="extension_mlp_hyperparameters", build=build_mlp_hparams, group="Step", resize=True,
             formats={"Batch": "int", "Ratio": "f3", "$k$": "int", "Val. AUROC": "f4"},
             sources=[MLP_GPU / "summary" / "all_runs_summary.csv"],
             caption="MLP extension: winning Optuna hyperparameters (Step 2, national MEVs, state MEVs and placebo).",
             label="tab:ext-mlp-hyperparameters"),
        # --- Resolved temporal holdout (CONTEXT.md Section 18) ---
        # Layout (2026-11-15): no \resizebox; grouped tables (GroupedTable) put model/sampler in group rows
        # and each CI under its estimate, body \footnotesize; long=True -> longtable (can exceed ~35 rows
        # with the full grid).
        dict(name="resolved_population", build=build_resolved_population,
             sources=[RES_POP / "population_summary.csv"],
             caption="Resolved temporal holdout: population and split (36-month loans issued up to 2013-11).",
             label="tab:resolved-population"),
        dict(name="resolved_cutoff_check", build=build_resolved_cutoff_check,
             formats={"Resolved (\\%)": "f3"},
             sources=[RES_POP / "resolved_share_by_issue_month_36m.csv"],
             caption="Share of 36-month loans resolved at the April 2017 snapshot, by issue month (2013-06 to 2014-08).",
             label="tab:resolved-cutoff-check"),
        dict(name="resolved_composition", build=build_resolved_composition,
             sources=[RES_COMP / "regressions.csv"],
             caption="H2.3: borrower composition at origination regressed on the unemployment rate and house-price growth.",
             label="tab:resolved-composition"),
        dict(name="resolved_rq4_summary", build=build_resolved_rq4_summary, long=True, tabcolsep="4pt",
             sources=[run / "rq4" / "summary.csv"],
             caption="RQ4: test-set discrimination and calibration by model, sampler and arm (target: default).",
             label="tab:resolved-rq4-summary"),
        dict(name="resolved_rq4_hyperparams", build=build_resolved_rq4_hyperparams, long=True,
             sources=[run / "rq4" / "summary.csv"],
             caption="RQ4: selected hyperparameters by model, sampler and arm (target: default).",
             label="tab:resolved-rq4-hyperparams"),
        dict(name="resolved_rq4_comparisons", build=build_resolved_rq4_comparisons, long=True, tabcolsep="3pt",
             sources=[run / "rq4" / "comparisons.csv"],
             caption="RQ4 (H4.1 to H4.3): paired differences between arms (target: default).",
             label="tab:resolved-rq4-comparisons"),
        dict(name="resolved_rq5_early_late", build=build_resolved_rq5_early_late, long=True,
             sources=[run / "rq5" / "early_late_auroc.csv", run / "rq5" / "early_late_gains.csv"],
             caption="H5.1: AUROC gain from the issue-month counter and the MEVs, early versus late defaulters.",
             label="tab:resolved-rq5-early-late"),
        # H5.2 split into (a) the dedicated model's metrics and (b) dedicated vs general + arm differences:
        # one table with both does not fit the text width at \footnotesize.
        dict(name="resolved_rq5_early_model", build=build_resolved_rq5_early_model, long=True,
             sources=[run / "rq5" / "early_model_summary.csv"],
             caption="H5.2: dedicated early-default model by arm (target: default within 12 months).",
             label="tab:resolved-rq5-early-model"),
        dict(name="resolved_rq5_early_vs_general", build=build_resolved_rq5_early_vs_general, long=True,
             sources=[run / "rq5" / "dedicated_vs_general.csv", run / "rq5" / "early_model_comparisons.csv"],
             caption="H5.2: dedicated versus general model on early defaults, and arm differences of the dedicated model.",
             label="tab:resolved-rq5-early-vs-general"),
        # --- Calibration of the existing dynamic runs ---
        dict(name="calibration_mev_comparisons", build=build_calibration_mev_comparisons, tabcolsep="4pt",
             sources=[CALIB / "mev_comparisons.csv"],
             caption="Calibration: change in Brier score, log loss and calibration-in-the-large when MEVs are "
                     "added (dynamic design, no resampling).",
             label="tab:calibration-mev-comparisons"),
        # --- H3.3 and the AUROC tests (added 2026-12-16) ---
        dict(name="extension_h3_3_decision", build=build_h3_3_decision, align="llllll",
             sources=[H33 / "decision.csv"],
             caption="H3.3: support by grouping and model (calibration gain from state MEVs by groups of states).",
             label="tab:ext-h3-3-decision"),
        dict(name="extension_h3_3_headline", build=build_h3_3_headline, long=True, tabcolsep="4pt",
             sources=[H33 / "headline.csv"],
             caption="H3.3: difference in calibration gain between groups of states, state MEVs and placebo.",
             label="tab:ext-h3-3-headline"),
        dict(name="extension_auroc_tests_decision", build=build_auroc_tests_decision, align="lllllll",
             sources=[AUROC_TESTS / "decision.csv"],
             caption="H1.2, H1.3, H3.1 and H3.2: support under the test rules.",
             label="tab:ext-auroc-tests-decision"),
        dict(name="extension_auroc_tests_h3", build=build_auroc_tests_h3, tabcolsep="3pt",
             sources=[AUROC_TESTS / "h3_1_h3_2_tests.csv"],
             caption="H3.1 and H3.2: change in pooled AUROC from the no-MEV run, with intervals and adjusted $q$.",
             label="tab:ext-auroc-tests-h3"),
        dict(name="extension_auroc_tests_h3_secondary", build=build_auroc_tests_h3_secondary, tabcolsep="2pt",
             sources=[AUROC_TESTS / "h3_secondary.csv"],
             caption="H3.1 and H3.2, secondary results: change in mean per-window AUROC, and state MEVs minus placebo.",
             label="tab:ext-auroc-tests-h3-secondary"),
        dict(name="resolved_h4_3_tests", build=build_h4_3_tests, tabcolsep="4pt",
             sources=[AUROC_TESTS / "h4_3_tests.csv"],
             caption="H4.3: change in AUROC from the state MEVs and the placebo, with intervals and adjusted $q$.",
             label="tab:resolved-h4-3-tests"),
        dict(name="extension_h1_5_tests", build=build_h1_5_tests, tabcolsep="4pt",
             sources=[AUROC_TESTS / "h1_5_tests.csv", AUROC_TESTS / "h1_5_auroc_margin.csv"],
             caption="H1.2: class-imbalance handling in the MLP, change in recall, PR-AUC and AUROC from Step 1 "
                     "without resampling.",
             label="tab:ext-h1-5-tests"),
        dict(name="extension_h1_6_tests", build=build_h1_6_tests,
             sources=[AUROC_TESTS / "h1_6_tests.csv"],
             caption="H1.3: Optuna tuning of the MLP, change in pooled AUROC from Step 1 to Step 2.",
             label="tab:ext-h1-6-tests"),
    ]
    # Main-text variants (no resampling only, one block per model, arms A-C): same builders and layout
    # rules as the full tables, which stay unchanged for Appendix C; name and label get a "main" suffix.
    # long: with the five arms every table is too tall for a float, so all are longtables.
    main_variants = {
        "resolved_rq4_summary": dict(
            long=True,
            caption="RQ4: test-set discrimination and calibration by model and arm (no resampling), target: default."),
        "resolved_rq4_comparisons": dict(
            long=True,
            caption="RQ4 (H4.1 to H4.3): paired differences between arms (no resampling), target: default."),
        "resolved_rq5_early_late": dict(
            long=True,
            caption="H5.1: AUROC gain from the issue-month counter and the MEVs, early versus late defaulters "
                    "(no resampling)."),
        "resolved_rq5_early_model": dict(
            long=True,
            caption="H5.2: dedicated early-default model by arm (no resampling), target: default within 12 months."),
        "resolved_rq5_early_vs_general": dict(
            long=True,
            caption="H5.2: dedicated versus general model on early defaults, and arm differences of the dedicated "
                    "model (no resampling)."),
    }
    # --- Chapter 3 / Appendix D tables added 2026-12-05 ---
    specs += [
        dict(name="eda_target_status", build=build_target_status, group="Group", align="llrr",
             sources=[STA / "02_target_check" / "raw_status_counts.csv"],
             caption="LendingClub status at the snapshot of all loans issued 2007--2016, and the loans kept as the "
                     "dataset.",
             label="tab:eda-target-status"),
        dict(name="eda_vintage_incidence", build=build_vintage_incidence, align="lrrrrr",
             sources=[STA / "05_vintage" / "km_horizon_by_quarter.csv"],
             caption="Observed default rate and cumulative incidence of charge-off within 9, 12 and 24 months, by "
                     "issue quarter, 2012Q1--2016Q4.",
             label="tab:eda-vintage-incidence"),
        dict(name="eda_vif_full", build=build_vif_full, align="lrlr",
             sources=[EDA / "01_dataset" / "full" / "vif_full.csv", EDA / "01_dataset" / "full" / "spearman_full.csv"],
             caption="Variance inflation factors of the numeric borrower features and the ordinal grade and "
                     "sub-grade, full dataset.",
             label="tab:eda-vif-full"),
    ]
    by_name = {s["name"]: s for s in specs}
    for name, extra in main_variants.items():
        full = by_name[name]
        specs.append({**full, **extra, "name": f"{name}_main", "label": f"{full['label']}-main",
                      "main": True, "full_label": full["label"]})
    return specs


# Figures: one dict per source folder. name: used by --only; src: source folder; dest: sub-folder of
# <thesis>/figures; patterns: file globs; recurse: keep sub-folders (rglob) or copy flat;
# exclude: globs (on the file name) left out.
def figure_specs():
    run = resolved_run_dir()
    specs = [dict(name="eda", src=EDA, dest="eda", patterns=["*.png", "*.pdf"], recurse=True)]
    # The October steps 3, 4a and 4b are superseded (not reported since 2026-12-08): no figures (2026-12-16).
    superseded = {"step3_national_mev", "step4a_state_mev", "step4b_state_covariates"}
    for step_dir in sorted(MLP.glob("step*")):
        if step_dir.is_dir() and step_dir.name not in superseded:
            # Only the arm-level curves, not the thousands of per-window plots.
            specs.append(dict(name=f"mlp_{step_dir.name}", src=step_dir, dest=f"mlp/{step_dir.name}",
                              patterns=["*/*_pr_curve.png", "*/*_calibration.png"], recurse=False))
    # Resolved holdout: all into figures/resolved_holdout/ (file names do not clash).
    specs += [
        dict(name="resolved_cutoff_figure", src=RES_POP, dest="resolved_holdout",
             patterns=["resolved_share_by_issue_month.png"], recurse=False),
        dict(name="resolved_composition_figures", src=RES_COMP, dest="resolved_holdout",
             patterns=["*.png"], recurse=False),
        dict(name="resolved_rq4_figures", src=run / "rq4", dest="resolved_holdout",
             patterns=["*.png"], recurse=False),
        # Redrawn versions (replot_thesis_figures.py); listed after rq4 so that they replace the same file names.
        dict(name="resolved_thesis_figures", src=run / "thesis_figures", dest="resolved_holdout",
             patterns=["*.png"], recurse=False),
        dict(name="resolved_rq5_figures", src=run / "rq5", dest="resolved_holdout",
             patterns=["*.png"], recurse=False),
        # Reliability diagrams of the existing runs; the Exp01 ones (temporal_holdout) are superseded.
        dict(name="calibration_figures", src=CALIB / "figures", dest="calibration",
             patterns=["*.png"], recurse=False, exclude=["*temporal_holdout*"]),
        # H3.3 forest plots of the per-state calibration gains (appendix), added 2026-12-16.
        dict(name="h3_3_forest_figures", src=H33, dest="h3_3", patterns=["forest_*.png"], recurse=False),
    ]
    return specs


# ---------------------------------------------------------------------------
# 6. WRITING
# ---------------------------------------------------------------------------

def render_table(df: pd.DataFrame, spec: dict, notes: list) -> str:
    """Build the LaTeX text of one booktabs table."""
    formats = spec.get("formats", {})
    cols = list(df.columns)
    kinds = {c: formats.get(c) or infer_kind(df[c]) for c in cols}
    def is_numeric_text(c):
        # Signed differences and CIs are pre-formatted (Raw) but still numbers.
        vals = [v for v in df[c] if not (isinstance(v, str) and v in ("", "--"))]
        # Unsigned CIs ("[0.66, 0.67]") and pre-formatted numbers ("12.48") count as numeric too.
        return bool(vals) and all(isinstance(v, Raw) and (str(v).lstrip("[").startswith("$")
                                                          or str(v).lstrip("[")[:1].isdigit()) for v in vals)
    align = spec.get("align") or "".join("r" if kinds[c] != "text" or is_numeric_text(c) else "l" for c in cols)
    group = spec.get("group")

    lines = [r"\toprule", " & ".join(cols) + r" \\", r"\midrule"]
    previous = None
    for i, (_, row) in enumerate(df.iterrows()):
        cells = []
        for c in cols:
            if c == group and i > 0 and row[c] == previous:
                cells.append("")                      # show the group name once
            else:
                cells.append(fmt_cell(row[c], kinds[c]))
        if group is not None and i > 0 and row[group] != previous:
            lines.append(r"\midrule")                 # rule between groups
        previous = row[group] if group is not None else None
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")

    tabular = "\n".join([rf"\begin{{tabular}}{{{align}}}"] + lines + [r"\end{tabular}"])
    if spec.get("resize"):
        tabular = r"\resizebox{\textwidth}{!}{%" + "\n" + tabular + "%\n}"

    header = [f"% AUTO-GENERATED by export_results_to_thesis.py on {datetime.now():%Y-%m-%d %H:%M}"]
    for src in spec["sources"]:
        if src.exists():
            header.append(f"% source: {rel(src)} (modified {datetime.fromtimestamp(src.stat().st_mtime):%Y-%m-%d %H:%M})")
    header.append("% Do not edit by hand: re-run the script after the results change.")

    body = [r"\begin{table}[htbp]", r"\centering", r"\small",
            rf"\caption{{{spec['caption']}}}", rf"\label{{{spec['label']}}}", tabular]
    if notes:
        body.append(r"\par\vspace{3pt}{\footnotesize\raggedright " + " ".join(notes) + r"\par}")
    body.append(r"\end{table}")
    return "\n".join(header + body) + "\n"


def export_tables(tables_out: Path, only, dry: bool):
    manifest, failed = [], []
    for spec in table_specs():
        if only and spec["name"] not in only:
            continue
        needed = spec["sources"][: spec.get("required", len(spec["sources"]))]
        missing = [s for s in needed if not s.exists()]
        if missing:
            print(f"[SKIP]   {spec['name']}: missing {', '.join(rel(m) for m in missing)}")
            continue
        try:
            df, notes = spec["build"](spec)
            # Grouped tables (resolved holdout, calibration) have their own renderer.
            text = render_grouped(df, spec, notes) if isinstance(df, GroupedTable) else render_table(df, spec, notes)
        except Exception as exc:                       # keep going with the other tables
            print(f"[ERROR]  {spec['name']}: {type(exc).__name__}: {exc}")
            failed.append(spec["name"])
            continue
        out = tables_out / f"{spec['name']}.tex"
        if not dry:
            out.write_text(text, encoding="utf-8")
        print(f"[TABLE]  {spec['name']}.tex  ({len(df)} rows)")
        manifest.append({"output": f"tables/{out.name}", "rows": len(df), "label": spec["label"],
                         "sources": "; ".join(rel(s) for s in spec["sources"] if s.exists())})
    return manifest, failed


def export_figures(figures_out: Path, only, dry: bool):
    count = 0
    for spec in figure_specs():
        if only and spec["name"] not in only:          # --only selects figure groups by name too
            continue
        src_dir, dest, patterns, recurse = spec["src"], spec["dest"], spec["patterns"], spec["recurse"]
        if not src_dir.exists():
            print(f"[SKIP]   figures from {rel(src_dir)} (folder missing)")
            continue
        files = []
        for pat in patterns:
            files += list(src_dir.rglob(pat) if recurse else src_dir.glob(pat))
        # Drop excluded file names (e.g. the superseded Exp01 reliability diagrams).
        files = [f for f in files if not any(f.match(x) for x in spec.get("exclude", []))]
        for f in sorted(set(files)):
            # EDA keeps its sub-folders; MLP curves go flat into one folder per step.
            target = figures_out / dest / (f.relative_to(src_dir) if recurse else f.name)
            if not dry:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)                # copy2 keeps the timestamp
            count += 1
        print(f"[FIGURE] {len(set(files)):3d} files  {rel(src_dir)} -> figures/{dest}  ({spec['name']})")
    return count


RQ4_FIGURES = ["per_month_auroc_citl", "reliability_by_arm"]
RQ5_FIGURES = ["early_model_per_month", "early_model_reliability_by_arm"]


def check_inputs(run: Path, grid: str) -> int:
    """--check-inputs: list every expected input of a resolved-holdout run folder (and the fixed Part 0/1
    and calibration inputs) that is missing or empty, and check that the result CSVs cover every
    model x sampler x arm of the grid. Reads only; writes nothing. Returns the number of problems."""
    import yaml
    problems, warnings = [], []

    def need(p: Path, why: str):
        if not p.exists():
            problems.append(f"MISSING  {rel(p)}  ({why})")
        elif p.is_file() and p.stat().st_size == 0:
            problems.append(f"EMPTY    {rel(p)}  ({why})")
        elif p.is_dir() and not any(p.iterdir()):
            problems.append(f"EMPTY    {rel(p)}/  ({why})")

    run = run.resolve()
    print(f"Checking run folder {rel(run)} against the '{grid}' grid\n")
    if not run.is_dir():
        print(f"[STOP] not a folder: {run}")
        return 1
    need(run / "config.yaml", "run configuration, defines the grid")
    need(run / "MANIFEST.json", "written last by finalize; the export only picks runs that have it")
    if not (run / "run_info.json").exists():
        warnings.append("run_info.json absent (runs prepared before 2026-11-15 record versions in MANIFEST.json only)")
    if run != resolved_run_dir().resolve():
        warnings.append(f"the export would read {rel(resolved_run_dir())} (latest folder with MANIFEST.json), "
                        "not this folder")
    if not (run / "config.yaml").exists():
        return len(problems)
    g = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))["run_grid"][grid]
    combos = [(m, s) for m in g["models"] for s in g["samplers"]]
    arms = list(g["arms"])
    targets = list(g["targets"])

    # Per fit: best_params (written last by run.py, so it marks a complete fit); predictions only warned
    # about (untracked, not read by the export, but needed to re-run finalize).
    for t in targets:
        for m, s in combos:
            for a in arms:
                need(run / "best_params" / t / f"{m}_{s}_{a}.json", f"fit {t} {m} {s} {a}")
                if not (run / "predictions" / t / f"{m}_{s}_{a}.csv").exists():
                    warnings.append(f"predictions/{t}/{m}_{s}_{a}.csv absent (only needed to re-run finalize)")

    # Evaluation outputs (finalize). The export reads the CSVs marked * and copies every .png.
    rq4 = ["summary.csv*", "comparisons.csv*", "per_month.csv", "model_free.csv", "default_rate_by_issue_month.csv",
           "reliability_bins.csv", "README.md"]
    rq5 = ["early_late_auroc.csv*", "early_late_gains.csv*", "early_late_groups.csv", "early_model_summary.csv*",
           "early_model_comparisons.csv*", "early_model_per_month.csv", "dedicated_vs_general.csv*",
           "early_model_reliability_bins.csv", "README.md"]
    for sub, names in (("rq4", rq4), ("rq5", rq5)):
        for n in names:
            need(run / sub / n.rstrip("*"), "read by the export" if n.endswith("*") else "finalize output")
    for sub, stems, tgt in (("rq4", RQ4_FIGURES, "default"), ("rq5", RQ5_FIGURES, "early12")):
        if tgt not in targets:
            continue
        for stem in stems:
            need(run / sub / f"{stem}.png", "figure (reference combination, used by the chapters)")
            if len(combos) > 1:
                for m, s in combos:
                    need(run / sub / f"{stem}__{m}_{s}.png", "figure per model/sampler")

    # Row coverage of the result CSVs: every combination must be present.
    def cover(path: Path, keys, expected, what):
        if not path.exists() or path.stat().st_size == 0:
            return
        df = pd.read_csv(path, keep_default_na=False)
        have = set(map(tuple, df[keys].astype(str).values.tolist()))
        miss = [e for e in expected if tuple(map(str, e)) not in have]
        if miss:
            problems.append(f"ROWS     {rel(path)}: {len(miss)} of {len(expected)} {what} missing, e.g. {miss[:3]}")

    msa = [(m, s, a) for m, s in combos for a in arms]
    if "default" in targets:
        cover(run / "rq4" / "summary.csv", ["model", "sampler", "arm"], msa, "model/sampler/arm rows")
        cover(run / "rq4" / "comparisons.csv", ["model", "sampler", "comparison"],
              [(m, s, c) for m, s in combos for c in RES_COMPARISON_ORDER], "comparisons")
        cover(run / "rq5" / "early_late_gains.csv", ["model", "sampler", "bound", "comparison"],
              [(m, s, b, c) for m, s in combos for b in ("primary", "120day") for c in ("C - A", "C - B", "B - A")],
              "H5.1 gain rows")
        cover(run / "rq5" / "early_late_auroc.csv", ["model", "sampler", "arm"], msa, "H5.1 AUROC rows")
    if "early12" in targets:
        cover(run / "rq5" / "early_model_summary.csv", ["model", "sampler", "arm"], msa, "H5.2 rows")
        cover(run / "rq5" / "early_model_comparisons.csv", ["model", "sampler", "comparison"],
              [(m, s, c) for m, s in combos for c in RES_COMPARISON_ORDER], "H5.2 comparisons")
        if "default" in targets:
            cover(run / "rq5" / "dedicated_vs_general.csv", ["model", "sampler", "arm"], msa,
                  "dedicated-vs-general rows")

    # Fixed inputs outside the run folder (Parts 0-1, calibration) used by the same export.
    for spec in table_specs():
        if spec["name"].startswith(("resolved_", "calibration_")):
            for src in spec["sources"]:
                if run.name not in src.parts and resolved_run_dir().name not in src.parts:
                    need(src, f"table {spec['name']}")
    for spec in figure_specs():
        if spec["name"].startswith(("resolved_cutoff", "resolved_composition", "calibration")):
            need(spec["src"], f"figures {spec['name']}")

    for w in warnings[:10]:
        print(f"[WARN]   {w}")
    if len(warnings) > 10:
        print(f"[WARN]   ... and {len(warnings) - 10} more warnings")
    for p in problems:
        print(f"[FAIL]   {p}")
    n_fits = len(targets) * len(msa)
    print(f"\n{len(problems)} problem(s); grid '{grid}': {len(combos)} model/sampler combination(s), "
          f"{len(arms)} arms, targets {targets} ({n_fits} fits). Nothing was written.")
    return len(problems)


def main():
    ap = argparse.ArgumentParser(description="Export results to the thesis repository.")
    ap.add_argument("--thesis-root", type=Path, default=DEFAULT_THESIS_ROOT)
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    ap.add_argument("--only", nargs="*",
                    help="table and/or figure-group names to export (default: all); with --only, figure "
                         "groups not named are not copied")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--check-inputs", type=Path, metavar="RUN_DIR",
                    help="check a resolved-holdout run folder (and the other inputs) for missing or empty "
                         "files; writes nothing, exit code 1 if anything is missing")
    ap.add_argument("--grid", choices=["full", "pilot"], default="full",
                    help="with --check-inputs: the grid the run should cover (default full)")
    args = ap.parse_args()

    if args.check_inputs:                     # read-only check; never touches the thesis repo
        sys.exit(1 if check_inputs(args.check_inputs, args.grid) else 0)

    thesis = args.thesis_root
    if not (thesis / ".git").exists():
        print(f"[STOP] No git repository found at {thesis}. Clone the thesis repo there or use --thesis-root.")
        sys.exit(1)

    tables_out, figures_out = thesis / "tables", thesis / "figures"
    if not args.dry_run:
        tables_out.mkdir(parents=True, exist_ok=True)
        figures_out.mkdir(parents=True, exist_ok=True)
    print(f"Repo:   {REPO_ROOT}\nThesis: {thesis}{'   (DRY RUN)' if args.dry_run else ''}\n")

    # Names given to --only that match no table and no figure group (likely a typo).
    if args.only:
        known = {s["name"] for s in table_specs()} | {s["name"] for s in figure_specs()}
        unknown = [n for n in args.only if n not in known]
        if unknown:
            print(f"[WARN]   --only names not found: {', '.join(unknown)}")

    manifest, failed = export_tables(tables_out, args.only, args.dry_run)
    n_fig = 0 if args.no_figures else export_figures(figures_out, args.only, args.dry_run)

    # Record what was exported from where, for traceability. With --only, the rows of the other
    # tables already in the manifest are kept (otherwise a partial export would drop them).
    if manifest and not args.dry_run:
        new = pd.DataFrame(manifest)
        old_path = tables_out / "EXPORT_MANIFEST.csv"
        if args.only and old_path.exists():
            old = pd.read_csv(old_path, dtype=str, keep_default_na=False)
            new = pd.concat([old[~old["output"].isin(new["output"])], new.astype(str)], ignore_index=True)
        new.to_csv(old_path, index=False)

    print(f"\n{len(manifest)} tables, {n_fig} figures{' (not written: dry run)' if args.dry_run else ''}.")
    if failed:
        print(f"Failed: {', '.join(failed)}")
        sys.exit(1)
    print("Next steps:")
    print(f"  cd {thesis}")
    print('  git add tables figures && git commit -m "Update results" && git push')
    print("  Then in Overleaf: Menu > GitHub > Pull GitHub changes into Overleaf")


if __name__ == "__main__":
    main()
