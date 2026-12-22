"""
STEP 4a -- Step 2 + state-level MEVs, ADDED ALONGSIDE the addr_state dummies.

(Renamed from run_step3_mev.py when national MEVs became Step 3; the logic
is unchanged.)

Identical to Step 2 (fresh Optuna study per arm on window 0, winner applied
unchanged to all 35 windows), except that before scaling every loan gets
two extra columns for its own state and issue month:
    state_ur_diff_lag1   {STATE}UR monthly change, 1-month lag
    state_sthpi_pct_pub  {STATE}STHPI quarterly % change, latest quarter
                         published by the issue month
so the network input grows from 133 to 135 (read from the data, not
hard-coded). The two columns are standardised by the same train-only scaler
as the other numeric features. The state is rebuilt from the addr_state_XX
dummies (all-zero row = WY, the OHE reference category), and the 50 dummies
STAY in the model.

What 4a isolates: does genuinely time-varying state economic data help ON
TOP of the per-state dummies? (Step 4b instead REPLACES the dummies.)

REQUIRES the inputs/ folder produced by prepare_state_mev_inputs.py
(issue-month files aligned to every window file + the state MEV table).

Outputs under mlp_experiments/step4a_state_mev/<arm>/ (same files as Step 2);
logs in mlp_experiments/logs/step4a_<arm>.log.

Examples:
    python run_step4a_state_mev.py --smoke-test
    python run_step4a_state_mev.py
    python run_step4a_state_mev.py --mev-inputs-dir /path/to/inputs
"""

from mlp_pipeline.drivers import run_optuna_step

if __name__ == "__main__":
    run_optuna_step("4a", __doc__)
