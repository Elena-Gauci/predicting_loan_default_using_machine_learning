import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix
from pathlib import Path

predictions_dir = Path("./predictions")

# Bernard's Table 3.7 targets. Technique labels match the techiqueLabel values
# written by each script (case-sensitive). RO and SM_BL_1 are not in Table 3.7.
KNOWN_TARGETS = {
    ("Logistic Regression", "baseline"): 0.71,
    ("Logistic Regression", "RU"):       0.71,
    ("Logistic Regression", "SM"):       0.71,
    ("Logistic Regression", "SM_BL_1"):  None,   # not in Table 3.7
    ("Logistic Regression", "SM_BL_2"):  0.71,
    ("Logistic Regression", "RO"):       None,   # not in Table 3.7

    ("Random Forest",       "baseline"): 0.71,
    ("Random Forest",       "RU"):       0.71,
    ("Random Forest",       "SM"):       0.70,
    ("Random Forest",       "SM_BL_1"):  None,   # not in Table 3.7
    ("Random Forest",       "SM_BL_2"):  0.70,
    ("Random Forest",       "RO"):       None,   # not in Table 3.7
}

KNOWN_CLASSIFIERS = [
    "Logistic Regression",
    "Random Forest",
    "Decision Tree",
    "Naive Bayes",
    "Bagging",
    "AdaBoost",
]

def parse_filename(filepath):
    """
    Extract (classifier_name, technique) from a predictions filename.
    Pattern: {train_set}_{test_set}_{classifier_name}_{technique}_predictions.csv

    Classifier names may contain spaces; technique names may contain underscores
    (e.g. SM_BL_1). Strategy: find the known classifier name by string search,
    then extract everything after it as the technique.
    """
    name = filepath.stem
    if not name.endswith('_predictions'):
        return None
    name = name[:-len('_predictions')]

    for clf_name in KNOWN_CLASSIFIERS:
        idx = name.find(clf_name)
        if idx != -1:
            # Everything after "{clf_name}_" is the technique
            after = name[idx + len(clf_name):]
            technique = after.lstrip('_')
            if technique:
                return clf_name, technique
    return None

def compute_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    n = len(y_true)
    accuracy  = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    auroc     = roc_auc_score(y_true, y_prob)
    return dict(auroc=auroc, accuracy=accuracy, precision=precision,
                recall=recall, f1=f1, tp=int(tp), fp=int(fp),
                tn=int(tn), fn=int(fn))

def collect_results():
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
            all_true.append(df['test'])
            all_pred.append(df['pred_labels'])
            all_prob.append(df['pred_prob'])

        y_true = pd.concat(all_true, ignore_index=True)
        y_pred = pd.concat(all_pred, ignore_index=True)
        y_prob = pd.concat(all_prob, ignore_index=True)

        m = compute_metrics(y_true, y_pred, y_prob)

        target = KNOWN_TARGETS.get((clf_name, technique), None)
        diff   = round(abs(m['auroc'] - target), 4) if target is not None else None

        summary_rows.append({
            "classifier":     clf_name,
            "technique":      technique,
            "n_windows":      len(files),
            "n_predictions":  len(y_true),
            "auroc":          round(m['auroc'],     4),
            "bernard_target": target,
            "difference":     diff,
            "accuracy":       round(m['accuracy'],  4),
            "precision":      round(m['precision'], 4),
            "recall":         round(m['recall'],    4),
            "f1":             round(m['f1'],        4),
            "tp":             m['tp'],
            "fp":             m['fp'],
            "tn":             m['tn'],
            "fn":             m['fn'],
        })

        target_str = f"{target}" if target is not None else "—"
        print(
            f"{clf_name:25s} {technique:10s} | "
            f"AUROC={m['auroc']:.4f} (target={target_str}) | "
            f"Acc={m['accuracy']:.4f} Prec={m['precision']:.4f} "
            f"Rec={m['recall']:.4f} F1={m['f1']:.4f} | "
            f"TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']}"
        )

    return pd.DataFrame(summary_rows)

if __name__ == '__main__':
    summary = collect_results()
    summary.to_csv("results/auroc_summary.csv", index=False)
    print(f"\nSaved to results/auroc_summary.csv ({len(summary)} combinations)")
