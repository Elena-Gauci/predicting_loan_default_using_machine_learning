"""
STEP 3pub -- Step 2 + the 13 national MEVs, publication timing (RQ3 H3.1).

Identical to Step 2 (fresh Optuna study per arm on window 0, winner applied
unchanged to all 35 windows), except that before scaling every loan gets
the 13 national MEVs of the shared table (CSUSHPISA M-2, GDPC1 latest published quarter, the other eleven M-1), the same values as the dynamic LR/RF runs (data_mev_per_loan_pub).
The network input grows from 133 to 146 columns; the new columns are standardised
by the same train-only scaler as the other numeric features.

Same design as the dynamic LR/RF runs (decided 2026-12-08): per-loan merge,
the six samplers baseline, RU, RO, SM, SM_BL_1, SM_BL_2 (default arms; add
--arms class_weight to run that arm as well). Only the tuning method differs.

REQUIRES inputs/issue_d/ (prepare_state_mev_inputs.py, already built) and
inputs/national_mev_pub_by_issue_month.csv (python prepare_shared_mev_inputs.py), and the full repo clone
(experiments/common/state_mev.py).

Outputs under mlp_experiments/step3_national_mev_pub/<arm>/ (same files as Step 2);
logs in mlp_experiments/logs/step3pub_<arm>.log.

Examples:
    python run_step3_national_mev_pub.py --smoke-test
    python run_step3_national_mev_pub.py --batch-sizes 32 64 128
    python run_step3_national_mev_pub.py --tag gpu2026   # rerun on the MLP VM (added 2026-12-09), see VM_RUN_MLP.md
"""

from mlp_pipeline.drivers import run_optuna_step

if __name__ == "__main__":
    run_optuna_step("3pub", __doc__)
