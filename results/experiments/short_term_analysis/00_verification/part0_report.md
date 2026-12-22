# Part 0: verification (short-term analysis)

Generated 2026-11-07 by `experiments/Short term analysis/part0_verify.py` (read-only; no source file modified).
Result: **all hard gates passed** (`part0_summary.json`, `hard_stops: []`).

## 1. Source datasets (`source_inventory.csv`)

| Group | Folder | Files | Rows per file | Cols |
|---|---|---|---|---|
| static_train | `LR_RF.../static/data/` | `ohe_sorted_by_issue_d_and_then_id_train_data_20461_20240.csv` | 20,240 | 134 |
| static_test | `LR_RF.../static/data/` | `test_0..34` | 5,000 (test_34: 3,500) | 134 |
| dynamic | `LR_RF.../dynamic/data/` | `train_0..34`, `test_0..34` | 20,240 / 5,000 (test_34: 3,500) | 134 |
| windows_with_issue_d | `dissertation/data/mev_issue_d_recovery/windows_with_issue_d/` | 70 | same as dynamic | 136 (+id, issue_d) |
| validation (XGB/LGBM) | `dynamic_and_static/data/` | `validation_0..34`, `validation.csv`, `ohe_validation.csv` | see below | |
| validation (MLP handoff) | `.../p2p-mlp-handoff/p2p-mlp-handoff/data/` | same 37 names | byte-identical to the XGB folder (37/37) | |

Byte-identity (`byte_identity_checks.csv`): static `test_k` = dynamic `test_k` 35/35; `validation_k` = `test_{k-1}` 34/34 (k = 1..34) in both folders.

Validation files that are not byte copies of a test window (`validation_fingerprint_location.csv`):
- `validation_0.csv`: 5,000 loans, exact 134-column match, all in the 70% partition, all issued Mar-2015 (the 5,000 loans just before `test_0`).
- `ohe_validation.csv`: 173,500 loans, exact match, all in the 70% partition, issued Feb-2014 to Mar-2015 (the last 173,500 loans of the 70% partition). Used only by XGBoost rows 0-23 (early tests, not in any table).
- `validation.csv`: 173,498 rows, 32 columns, pre-OHE schema (raw `grade`, `addr_state`, ...). Placed on its 24 shared numeric columns only (unique match for every row, Feb-2014 to Mar-2015); not used by any hyperparameter row of the replication; **not copied/used for ids** because the match is not on the full schema.

No other validation sets exist.

## 2. Source of the new columns (`source_columns_all.csv`, `source_columns_presence.csv`)
All of `term`, `last_pymnt_d`, `purpose`, `funded_amnt`, `total_pymnt`, `total_rec_prncp`, `out_prncp`, `recoveries`, `last_pymnt_amnt`, `installment`, `loan_status` exist in `p2p_lendingclub_clean.csv` (93 cols, 578,331 rows, ids unique) and in every raw LoanStats file (128 cols). Everything is taken from the clean file; raw files are needed only for raw status strings (Part 2b).

`LoanStats3d_securev1.csv` (2015 issues) was never extracted into `raw/extracted/`; it was extracted from the spanned archive `raw/dataset_subparts.zip` (+`.z01..z08`) into `experiments/Short term analysis/data/raw/` (untracked, 345,533,948 bytes = archive entry size). Non-loan rows dropped from raw files (footers, 3a "does not meet the credit policy" separator): 2-3 per file.

## 3. Snapshot (`snapshot.csv`)
`SNAPSHOT_MONTH` = max `last_pymnt_d` = **2017-04** (clean file and raw all-status files agree; max `last_credit_pull_d` also 2017-04). Raw files dated 2017-05-01, clean file 2017-05-05.

## 4. id recovery (`id_recovery_check.csv`)
- Dynamic: 70/70 positional joins with `windows_with_issue_d/`, checked cell by cell on all 134 columns (0 differing cells).
- Static train: exact 134-column fingerprint, 20,240/20,240 matched, 0 ambiguous, 20,240 unique ids.
- Static test: byte-identical to dynamic test -> same ids.

## 5. Join check (`join_check.csv`)
2,350,971 file rows checked: 0 unmatched ids, 0 ids matching >1 clean record, 0 issue_d disagreements. Full population: 0 loan_status disagreements. Every row has `term`; missing `last_pymnt_d` only for charged-off loans with no payment.

## 6. Term and payment checks (`term_and_payment_checks.csv`)

| Population | Loans | Defaults | 36m share | 60m share | Defaults, no payment | Defaults, last pay after maturity | Fully Paid, last pay after maturity |
|---|---|---|---|---|---|---|---|
| full | 578,331 | 117,324 | 76.1% | 23.9% | 1,132 | 113 | 19,329 |
| static_train | 20,240 | 3,881 | 77.9% | 22.1% | 17 | 5 | 953 |
| static_test | 173,500 | 41,016 | 72.1% | 27.9% | 725 | 0 | 0 |
| dynamic (unique) | 198,740 | 47,556 | 72.0% | 28.0% | 750 | 0 | 0 |

Maturity = `issue_d + term_months` (month of the last scheduled instalment). Fully Paid loans with no `last_pymnt_d`: 0 in every population.
