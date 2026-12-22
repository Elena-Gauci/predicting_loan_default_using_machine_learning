"""
pooled_auroc correctness tests. Run with:
    python experiments/tests/test_metrics.py
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiments.common.metrics import pooled_auroc, label_based_auroc


def test_pooled_auroc_matches_sklearn_on_concatenated_arrays():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=500)
    y_proba = rng.random(500)

    expected = roc_auc_score(y_true, y_proba)
    got = pooled_auroc(y_true, y_proba)
    assert got == expected, f"pooled_auroc {got} != sklearn roc_auc_score {expected}"

    # Also with 2D predict_proba-shaped input.
    proba_2d = np.column_stack([1 - y_proba, y_proba])
    got2 = pooled_auroc(y_true, proba_2d)
    assert got2 == expected, f"pooled_auroc(2D) {got2} != sklearn roc_auc_score {expected}"

    print("test_pooled_auroc_matches_sklearn_on_concatenated_arrays: PASS")


def test_pooled_auroc_differs_from_label_based_auroc():
    # Construct a case where probability ranking is fine-grained but a 0.5
    # threshold collapses most of it -- pooled (probability) AUROC and
    # label-based (thresholded) AUROC should diverge.
    y_true = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1])
    # Probabilities that rank-order correctly but sit mostly above/below 0.5
    # in a way that a 3-point ROC curve from binary labels loses resolution.
    y_proba = np.array([0.05, 0.51, 0.52, 0.53, 0.54, 0.95, 0.50, 0.49, 0.48, 0.99])

    prob_auc = pooled_auroc(y_true, y_proba)
    label_auc = label_based_auroc(y_true, y_proba, threshold=0.5)

    assert prob_auc != label_auc, (
        f"expected pooled (prob) AUROC {prob_auc} to differ from label-based AUROC {label_auc} "
        "on this synthetic example"
    )
    print(f"test_pooled_auroc_differs_from_label_based_auroc: PASS (prob={prob_auc:.4f}, label={label_auc:.4f})")


if __name__ == "__main__":
    test_pooled_auroc_matches_sklearn_on_concatenated_arrays()
    test_pooled_auroc_differs_from_label_based_auroc()
    print("ALL PASS: test_metrics.py")
