# Short-term analysis: time to charge-off (EDA only)

Generated 2026-11-07. Code: `experiments/Short term analysis/` (`part0_verify.py` ... `part5_vintage.py`,
shared `short_term_common.py`, `st_plot.py`). **No model was fitted, re-fitted or re-scored.**
Every derived date is a month (from monthly `last_pymnt_d`), accurate to about +/-1 month.
`SNAPSHOT_MONTH` = 2017-04 (max `last_pymnt_d`, derived from the data).

**Populations, never pooled:** full (578,331), static_train (20,240), static_test (173,500),
dynamic (198,740 unique loans in the 70 window files), and, in Part 5.7 only, all_issued (full + 740,767
non-terminal loans = 1,319,098).

## Headline
1. **Defaults happen early.** Median months on book at charge-off: 18 (full; IQR 13-25), 22 (static_train),
   14 (static_test, dynamic; censored). In the full population 22% of charge-offs fall within 12 months of
   issue and 74% within 24 months.
2. **The existing target is a terminal-only, censored outcome.** Only loans that were Charged Off or Fully
   Paid by 2017-04 are included; their share of issued loans falls from ~100% (2012Q1) to 46% (2015Q1) and
   6% (2016Q4). Every included Fully Paid loan in static_test and dynamic is a prepayment.
3. **Early-default risk did not change across vintages.** The share of a vintage charged off within 9 / 12 /
   24 months (survival analysis with non-terminal loans censored) is flat: 9m 0.5-1.0% (2014Q1-2016Q2), 12m
   1.5-2.6% (2012Q1-2016Q1), 24m 7.5-9.8% (2012Q1-2015Q1). Over the same vintages the existing target rises
   from 16.5% to 27% and falls back to 20.5%: selection and maturity censoring, not risk. 2016Q3-Q4 (existing
   target 12% and 2.9%) cannot be measured cleanly (snapshot edge).
4. **Origination MEVs are stale by charge-off time.** About 19 months pass between the MEV the models see
   (issue_d - 1) and charge-off; for 8 of 13 transformed series, 23-46% of charge-offs see a change larger
   than one SD of the monthly series.

## Part 0: verification (`00_verification/`, see `part0_report.md`)
All hard gates passed. Static test_k = dynamic test_k (35/35); validation_k = test_{k-1} (34/34, XGB and MLP
folders, which are byte-identical). validation_0 = the 5,000 Mar-2015 loans before test_0; ohe_validation =
last 173,500 loans of the 70% partition. ids: 70/70 positional (cell by cell), static train 20,240/20,240
fingerprint. Join to `p2p_lendingclub_clean.csv`: 0 unmatched in 2,350,971 rows. 60-month share: 23.9% full,
22.1% static_train, 27.9% static_test, 28.0% dynamic. 1,132 defaults without payment; 113 paid after maturity.
LoanStats3d (2015) extracted from the spanned archive into the untracked data folder.
Files: `source_inventory.csv`, `byte_identity_checks.csv`, `validation_byte_twins.csv`,
`validation_fingerprint_location.csv`, `source_columns_all.csv`, `source_columns_presence.csv`,
`snapshot.csv`, `id_recovery_check.csv`, `join_check.csv`, `term_and_payment_checks.csv`, `part0_summary.json`.

## Part 1: copy and merge (`01_copy_merge/`)
142 files copied to `experiments/Short term analysis/data/{static,dynamic,validation}/` (70 dynamic, 36
static, 36 validation: validation_0..34 + ohe_validation; validation.csv not copied, pre-OHE schema). Each copy
checksum-verified before modification; columns appended as text (original bytes preserved per line, row
order and ids checked, sources unchanged). Appended: `id, issue_d, term_months, purpose, post_last_pymnt_d,
post_last_pymnt_amnt, post_funded_amnt, post_total_rec_prncp, post_recoveries, post_out_prncp,
post_total_pymnt, post_raw_loan_status`. `non_feature_cols.py` drops id/issue_d and every `post_*` column
(prefix rule); the static test-side loader got the guard it lacked. Test
`experiments/tests/test_short_term_leakage.py`: 4/4 pass. Files: `copy_merge_log.csv`.

## Part 2: target check (`02_target_check/`, see `default_definition.md`, `part2_report.md`)
LendingClub policy (10-Q Q3-2016, Note 5, quoted): charge-off after 120 and no later than 150 days past due,
earlier on bankruptcy notification. Ferreira's cell-8 relabelling **never fired** (both strings match 0 raw
values): all 2,749 "Does not meet the credit policy" loans were dropped. Target = raw "Charged Off" vs "Fully
Paid". Reconstruction from repaid principal agrees on **100%** of 578,331 loans (tolerance $0.5-$1; one flip at
$5). 3,761 charge-offs (3.2%, all recent) fail the 120-day timing check.
Files: `raw_status_counts.csv`, `raw_vs_ferreira_crosstab.csv`, `cell8_replacement_check.csv`,
`target_reconstruction_confusion.csv`, `target_agreement_by_issue_year.csv`, `target_mismatches.csv` (empty),
`mismatch_categories.csv` (empty), `chargeoff_timing_check.csv`, `chargeoff_timing_gap_detail.csv`.

## Part 3: charge-off date (`03_chargeoff_date/`, see `README.md`)
charge-off month = last payment + 1 + 5 months (150-day bound; 120-day bound as sensitivity), capped at
2017-04 and flagged when later (9,298 capped; 3,761 timing-inconsistent). Median mob at charge-off: full 18,
static_train 22, static_test 14, dynamic 14; the two bounds move medians by <= 1 month.
Files: `chargeoff_dates.csv`, `mob_at_chargeoff_summary.csv`, `chargeoff_bound_sensitivity.csv`,
`flags_summary.csv`, `mob_at_chargeoff_hist_{full,static_train,static_test,dynamic}.png`.

## Part 4: term EDA (`04_term_eda/`, see `README.md`)
60-month share by quarter (none before 2010Q2; 33-38% in 2010Q3-2011Q4; 15-20% 2012-13; 25-30% 2014Q2-2015Q4).
60-month loans are under-represented among included loans from 2012Q2 (2014Q1: 18.8% vs 28.1% issued).
60-month share and default rate rise with grade (A: 2.4% / 6.5%; G: 87% / 49%) and loan size. Charge-offs within
12 / 24 months (full): 36m 23% / 75%, 60m 20% / 72%. **2015-16 by-quarter results are censored vintages.**
Files: `term_share_by_quarter.csv/.png`, `fp_life_by_quarter_term.csv/.png`,
`prepay_share_by_quarter_term.csv/.png`, `by_loan_type.csv`, `default_rate_by_grade_term.png`,
`chargeoff_rate_by_quarter_term.csv/.png`, `chargeoff_timing_by_term.csv`.

## Part 5: vintage analysis (`05_vintage/`, see `README.md`)
Vintage curves: with all issued loans as denominator, late vintages charge off at the same speed but are cut
off. Fixed horizons (last eligible issue month 6m 2016-05, 12m 2015-11, 24m 2014-11; 6m uninformative by
construction). Early-payoff selection by quarter. Calendar-time charge-offs vs the 13 MEVs (descriptive).
MEV gap origination -> charge-off. 740,767 non-terminal loans; survival analysis (Kaplan-Meier and
cumulative incidence with payoff as competing event) on all_issued, snapshot-edge values flagged.
Files: `vintage_curves.csv/.png`, `fixed_horizon_by_quarter.csv/.png`, `fixed_horizon_by_month.csv`,
`early_payoff_selection.csv/.png`, `calendar_chargeoffs.csv`, `calendar_chargeoffs_vs_mev_{raw,transformed}.png`,
`mev_gap_summary.csv`, `non_terminal_by_quarter.csv`, `km_cif_by_vintage.csv`, `km_cif_curves.png`,
`km_horizon_by_quarter.csv/.png`.

## Limitations
- Monthly dates (+/-1 month); charge-off month is estimated from the last payment, not observed.
- Bankruptcies (charged off earlier) cannot be identified; payments made while delinquent push the estimate late.
- Capping at the snapshot biases the most recent vintages' early rates upward (flagged, not corrected).
- MEVs are a live FRED/Yahoo fetch (subject to revisions, e.g. NFCI, CONTEXT.md 14.1); cached copy in
  `experiments/Short term analysis/data/derived/`.

## References
[1] Ferreira et al. (2017), ICTAI; code: github.com/jpbarddal/resampling-p2p-lending.
[2] Mizzi (2022), dissertation.
[3] LendingClub Corp., Form 10-Q, quarter ended 30 Sep 2016, Note 5
    (https://www.sec.gov/Archives/edgar/data/1409970/000140997016002922/q31610q.htm).
[5] Kaplan, E. L., Meier, P. (1958), JASA 53(282), 457-481.
