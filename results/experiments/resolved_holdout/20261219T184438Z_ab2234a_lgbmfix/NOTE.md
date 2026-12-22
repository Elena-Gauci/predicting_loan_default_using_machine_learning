# LightGBM refit, early stopping on AUROC only (2026-12-19)

- 30 LightGBM fits (3 samplers x 5 arms x 2 targets). Other models: run `20261209T094002Z_5b50f98`. Same config, same cached input arrays.
- Code: `experiments/resolved_holdout/models.py`, uncommitted on top of `ab2234a` (SHA-256 in `run_info.json`).
- Environment: pinned versions; AVX-512 switched off in numpy (`NPY_DISABLE_CPU_FEATURES`). With it off, the unfixed code reproduces the
  old fit none / arm A / default exactly (35 trees, AUROC 0.668110); with it on, it gives 93 trees and 0.670116. 4 and 16 threads agree.
  This setting was chosen to match the old run, before this refit was seen. A first test of the
  correction (status report of 19 December, AVX-512 on) was already known, including its effect on H4.3.
- **Sensitivity:** with the fix and AVX-512 ON, default target, no resampling: arm A 0.671231 (71 trees) instead of 0.668110 (35 trees);
  the other nine models without resampling (both targets) are unchanged. H4.3 for LightGBM is supported by the rule
  with AVX-512 off and not supported with it on (D - A -0.0009, q 0.270). Fits, predictions and tests: `sensitivity_avx512_on/`.
- Reported outcome (Elena, 2026-12-19): supported by the rule, but not robust to the computing environment.
- The thesis tables read the folder `..._lgbmfix_combined` (LightGBM from here, other models from the old run).
- `h4_3/`: H4.3 tests, rule unchanged, all five models (15 tests). Copied to `results/experiments/auroc_tests/` on 2026-12-19 for the export; the
  earlier tables are in `20261209T094002Z_5b50f98/h4_3_reported_2026-12-17/`.
- Evaluation: functions of `evaluate.py`; AUROC and PR-AUC in the bootstrap computed from ranks (checked against the original: difference
  below 1e-15). Scripts in `rerun_scripts/` (they ran from a temporary folder, so paths need adapting).
- This file, `h4_3/`, `sensitivity_avx512_on/` and `rerun_scripts/` were added after `MANIFEST.json` and are not listed in it.
