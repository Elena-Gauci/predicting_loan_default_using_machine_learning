"""
Bootstrap reproducibility test: same seed -> identical CI output across two
calls. Run with:
    python experiments/tests/test_bootstrap.py
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiments.common.bootstrap import cluster_bootstrap_ci


def test_bootstrap_reproducible_under_fixed_seed():
    rng = np.random.default_rng(42)
    n = 2000
    y_true = rng.integers(0, 2, size=n)
    proba_a = np.clip(y_true * 0.5 + rng.normal(0, 0.3, size=n), 0, 1)
    proba_b = np.clip(y_true * 0.6 + rng.normal(0, 0.3, size=n), 0, 1)
    cluster_ids = rng.integers(0, 24, size=n).astype(str)  # 24 "months"

    result1 = cluster_bootstrap_ci(y_true, proba_a, proba_b, cluster_ids, n_resamples=200, seed=7)
    result2 = cluster_bootstrap_ci(y_true, proba_a, proba_b, cluster_ids, n_resamples=200, seed=7)

    assert result1 == result2, f"bootstrap results differ under the same seed:\n{result1}\nvs\n{result2}"

    # Sanity: a different seed should (almost certainly) give a different result.
    result3 = cluster_bootstrap_ci(y_true, proba_a, proba_b, cluster_ids, n_resamples=200, seed=8)
    assert result1 != result3, "bootstrap results identical across different seeds (suspicious)"

    print("test_bootstrap_reproducible_under_fixed_seed: PASS")


if __name__ == "__main__":
    test_bootstrap_reproducible_under_fixed_seed()
    print("ALL PASS: test_bootstrap.py")
