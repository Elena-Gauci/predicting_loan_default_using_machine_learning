"""
STEP 3 -- Step 2 + national-level MEV analogues of the two state MEVs.

Identical to Step 2 (fresh Optuna study per arm on window 0, winner applied
unchanged to all 35 windows), except that before scaling every loan gets
two extra columns for its issue month:
    national_ur_diff_lag1  UNRATE monthly change, 1-month lag
                           (national twin of state_ur_diff_lag1)
    national_hpi_pct_pub   CSUSHPISA monthly % change of the latest month
                           published by the issue month (2-month lag,
                           measured from ALFRED) -- national twin of
                           state_sthpi_pct_pub
so the network input grows from 133 to 135 (read from the data). Nothing is
removed: the 50 addr_state dummies stay, exactly as in Step 2.

Why a fresh Optuna study: a new input feature can shift what architecture
works best, so reusing Step 2's winner would confound "new features" with
"hyperparameters tuned for other features". Every step from 2 on tunes the
same search space, with the same trial count, on the same window 0.

Step 3 vs Step 4a is the "national vs state-specific macro signal"
comparison: same transforms, same timing rules, only the geography differs.

REQUIRES inputs/national_mev_by_issue_month.csv (prepare_national_mev_inputs.py)
and inputs/issue_d/ (prepare_state_mev_inputs.py).

Outputs under mlp_experiments/step3_national_mev/<arm>/ (same files as
Step 2); logs in mlp_experiments/logs/step3_<arm>.log.

Examples:
    python run_step3_national_mev.py --smoke-test
    python run_step3_national_mev.py
    python run_step3_national_mev.py --arms baseline RU --batch-sizes 32 64 128
"""

from mlp_pipeline.drivers import run_optuna_step

if __name__ == "__main__":
    run_optuna_step(3, __doc__)
