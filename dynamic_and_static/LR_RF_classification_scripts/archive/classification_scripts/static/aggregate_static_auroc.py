# aggregate_static_auroc.py
# Computes Bernard's standard AUROC for the static LR baseline:
# ONE score from concatenated true labels and predicted probabilities
# across ALL 35 test windows — NOT an average of per-window AUROCs.
# This matches Bernard Mizzi (2022), Section 3.2.5 / Table 3.7 methodology.

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from pathlib import Path

predictions_dir = Path("./predictions")

all_true_labels = []
all_pred_probs = []

# Collect every prediction file belonging to the LR baseline run
# (filename pattern confirmed from the FileNotFoundError trace earlier:
#  '..._test_N_Logistic Regression_baseline_predictions.csv')
pattern = "*Logistic Regression_baseline_predictions.csv"
matched_files = sorted(predictions_dir.glob(pattern))

print(f"Found {len(matched_files)} prediction files matching pattern")

for pred_file in matched_files:
    df = pd.read_csv(pred_file)
    all_true_labels.append(df['test'])        # true label column
    all_pred_probs.append(df['pred_prob'])    # predicted probability column

if len(matched_files) != 35:
    print(f"WARNING: expected 35 windows, found {len(matched_files)} — "
          f"AUROC below will not be comparable to Bernard's Table 3.7 until all 35 are present")

# Concatenate every window's predictions into one combined evaluation set
y_true = pd.concat(all_true_labels, ignore_index=True)
y_prob = pd.concat(all_pred_probs, ignore_index=True)

print(f"Total concatenated predictions: {len(y_true)}")

# This is the number directly comparable to Bernard's Table 3.7 (~0.71 target)
final_auroc = roc_auc_score(y_true, y_prob)

print(f"\nConcatenated AUROC (probability-based): {final_auroc:.4f}")
print(f"Bernard's target (Table 3.7, static LR baseline): 0.71")
print(f"Difference: {abs(final_auroc - 0.71):.4f}")