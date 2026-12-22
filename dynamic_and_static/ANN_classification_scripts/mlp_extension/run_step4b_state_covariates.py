"""
STEP 4b -- Step 2 with the 50 addr_state dummies REPLACED by six continuous
state covariates.

Builds on Step 2 (NOT on Step 3 or 4a -- no national MEVs here). For every
window and split, before scaling:
  1. merge_state_mevs            + state_ur_diff_lag1, state_sthpi_pct_pub
                                   (identical to Step 4a's two columns)
  2. merge_demographic_covariates + log_state_population
                                   + log_state_median_hh_income
                                   + state_rep_vote_share
                                   + state_believe_in_god_share
  3. drop_state_dummies          - the 50 addr_state_XX columns
Input width: 133 - 50 + 6 = 89 (read from the data at run time, never
hard-coded; the dropped count is logged for every split).

Why the dummies are dropped LAST, not first: both merges identify each
loan's state FROM the dummies (all-zero row = WY), so they must still be
present while the covariates are attached. The end result is exactly
"dummies replaced by covariates". Order is fixed in
config.MEV_MERGE_REGISTRY["state_covariates"].

What 4b isolates: does describing each state by a few continuous,
economically meaningful numbers (which let the network share information
between similar states) beat 50 sparse per-state indicators? Compare with
Step 2 (same everything, dummies kept) and Step 4a (dummies + the same two
state MEVs, nothing else) -- summarize_all_runs.py writes that three-way
table.

Fresh Optuna study per arm on window 0, same search space and trial count
as Steps 2/3/4a (the input space changed, so the best architecture may too);
no new sampling-technique parameters.

REQUIRES in inputs/: issue_d/, state_mev_by_issue_month.csv
(prepare_state_mev_inputs.py) and state_covariates_by_issue_month.csv
(prepare_state_covariate_inputs.py).

Outputs under mlp_experiments/step4b_state_covariates/<arm>/ (same files as
Step 2); logs in mlp_experiments/logs/step4b_<arm>.log.

Examples:
    python run_step4b_state_covariates.py --smoke-test
    python run_step4b_state_covariates.py
"""

from mlp_pipeline.drivers import run_optuna_step

if __name__ == "__main__":
    run_optuna_step("4b", __doc__)
