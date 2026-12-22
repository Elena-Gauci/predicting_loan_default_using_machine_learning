"""Run all experiments/tests/ scripts (pytest not installed in this env)."""

import subprocess
import sys
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
TEST_FILES = [
    "test_data_loading.py",
    "test_metrics.py",
    "test_bootstrap.py",
    "test_short_term_leakage.py",  # needs experiments/Short term analysis/ Part 1 copies
    "test_resolved_population.py",  # needs experiments/resolved_holdout/part0_population.py output
    "test_resolved_leakage.py",
    "test_resolved_grid.py",        # fits every model x sampler on tiny synthetic data
    "test_mlp_rq3_inputs.py",       # MLP RQ3 inputs identical to the LR/RF windows (needs inputs/ and dynamic/ folders)
    "test_mlp_rerun_config.py",     # gpu2026 rerun: no batch size 1, October configuration unchanged (added 2026-12-09)
    "test_h3_3_state_calibration.py",  # H3.3 groupings and tests on synthetic predictions (added 2026-12-11; ~8 min)
    "test_auroc_tests.py",          # H1.5/H1.6/H3.1/H3.2 tests: synthetic + point estimates vs sklearn on real predictions (added 2026-12-16; ~2 min)
    "test_mev_leakage.py",  # last: hits the network (FRED/Yahoo)
]


def main():
    failures = []
    for name in TEST_FILES:
        print(f"\n----- {name} -----")
        result = subprocess.run([sys.executable, str(TEST_DIR / name)])
        if result.returncode != 0:
            failures.append(name)
    if failures:
        print(f"\nFAILED: {failures}")
        sys.exit(1)
    print("\nALL TEST FILES PASSED")


if __name__ == "__main__":
    main()
