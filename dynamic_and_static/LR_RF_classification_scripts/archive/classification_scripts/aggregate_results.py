"""
Mode-aware replacement for static/aggregate_auroc.py (which only ever read
static/predictions and had static-only Table 3.7 targets hardcoded). This
version works for both static/predictions and dynamic/predictions and
compares against config.BERNARD_TARGETS[mode].

Predictions filename pattern (written by imbalance/classifyCrossValidation.py,
unchanged): {train_set}_{test_set}_{classifier_name}_{technique}_predictions.csv
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix

from config import BERNARD_TARGETS, CLASSIFIERS

KNOWN_CLASSIFIERS = list(CLASSIFIERS)


def parse_filename(filepath):
    name = filepath.stem
    if not name.endswith("_predictions"):
        return None
    name = name[: -len("_predictions")]

    for clf_name in KNOWN_CLASSIFIERS:
        idx = name.find(clf_name)
        if idx != -1:
            after = name[idx + len(clf_name):]
            technique = after.lstrip("_")
            if technique:
                return clf_name, technique
    return None


def compute_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    n = len(y_true)
    accuracy = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    auroc = roc_auc_score(y_true, y_prob)
    return dict(auroc=auroc, accuracy=accuracy, precision=precision, recall=recall, f1=f1,
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))


def collect_results(mode, source_dir="predictions_refactar"):
    # Default reads run_experiment.py's own output (predictions_refactar/),
    # never Bernard's original raw predictions -- see run_experiment.py's
    # _load_imbalance() docstring. Pass source_dir="predictions" to instead
    # aggregate the original, untouched per-config scripts' output (e.g.
    # after re-running lr_baseline.py / baseline_p2p_all_way_forward.py to
    # regenerate files that were accidentally overwritten).
    predictions_dir = Path(mode) / source_dir
    targets = BERNARD_TARGETS[mode]

    groups = {}
    for pred_file in predictions_dir.glob("*_predictions.csv"):
        parsed = parse_filename(pred_file)
        if parsed is None:
            print(f"SKIPPED — could not parse: {pred_file.name}")
            continue
        groups.setdefault(parsed, []).append(pred_file)

    summary_rows = []
    for (clf_name, technique), files in sorted(groups.items()):
        all_true, all_pred, all_prob = [], [], []
        for f in sorted(files):
            df = pd.read_csv(f)
            all_true.append(df["test"])
            all_pred.append(df["pred_labels"])
            all_prob.append(df["pred_prob"])

        y_true = pd.concat(all_true, ignore_index=True)
        y_pred = pd.concat(all_pred, ignore_index=True)
        y_prob = pd.concat(all_prob, ignore_index=True)

        m = compute_metrics(y_true, y_pred, y_prob)

        # technique may carry a "_mev" suffix (e.g. "SM_BL_2_mev") -- strip
        # it only for the target lookup, not for the reported label.
        base_technique = technique[:-4] if technique.endswith("_mev") else technique
        target = targets.get((clf_name, base_technique))
        diff = round(abs(m["auroc"] - target), 4) if target is not None else None

        summary_rows.append({
            "classifier": clf_name,
            "technique": technique,
            "n_windows": len(files),
            "n_predictions": len(y_true),
            "auroc": round(m["auroc"], 4),
            "bernard_target": target,
            "difference": diff,
            "accuracy": round(m["accuracy"], 4),
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "f1": round(m["f1"], 4),
            "tp": m["tp"], "fp": m["fp"], "tn": m["tn"], "fn": m["fn"],
        })

        target_str = f"{target}" if target is not None else "—"
        print(f"{clf_name:25s} {technique:15s} | AUROC={m['auroc']:.4f} (target={target_str}) | "
              f"Acc={m['accuracy']:.4f} Prec={m['precision']:.4f} Rec={m['recall']:.4f} F1={m['f1']:.4f}")

    return pd.DataFrame(summary_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["static", "dynamic"])
    parser.add_argument("--source-dir", default="predictions_refactar",
                         help="Subfolder under <mode>/ to read *_predictions.csv from")
    parser.add_argument("--out-dir", default="results_refactar",
                         help="Subfolder under <mode>/ to write auroc_summary.csv to")
    args = parser.parse_args()

    summary = collect_results(args.mode, source_dir=args.source_dir)
    out_dir = Path(args.mode) / args.out_dir
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "auroc_summary.csv"
    summary.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path} ({len(summary)} combinations)")
