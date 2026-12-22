# Part 3: charge-off date and time-to-charge-off

Generated 2026-11-07 by `experiments/Short term analysis/part3_chargeoff_date.py`. EDA only, no model.

**Date accuracy: every date here is a month derived from `last_pymnt_d` (monthly), accurate to about
+/-1 month.** `SNAPSHOT_MONTH` = 2017-04 (derived from the data).

## Definitions (LendingClub 10-Q Q3-2016 Note 5 [3]; see `../02_target_check/default_definition.md`)

| Constant | Value | Meaning |
|---|---|---|
| `DEFAULT_STATUS_MONTHS` | 4 | "Default" status at 121+ days past due |
| `CHARGEOFF_MONTHS_RANGE` | (4, 5) | charged off at 120 to 150 days past due |
| `CHARGEOFF_MONTHS_PRIMARY` | 5 | primary estimate = policy upper bound (150 days); so `max` = `primary` |

- `first_missed_due_month` = `last_pymnt_d` + 1; `issue_d` + 1 for the 1,132 charge-offs with no payment.
- `chargeoff_month` = `first_missed_due_month` + 5 (min: + 4). `mob_at_chargeoff` = `chargeoff_month` - `issue_d`.
- **Capping (decision 2026-11-07):** any derived month after `SNAPSHOT_MONTH` is capped at it and flagged,
  never dropped. `flag_timing_inconsistent` = even the 120-day bound is after the snapshot (3,761 loans,
  the Part 2 timing failures); `flag_capped_primary` = the primary estimate was capped (9,298 loans).
- Bankruptcies are charged off earlier [3] and cannot be identified: for them the estimate is too late.
- Fully Paid: `actual_life_months` = `last_pymnt_d` - `issue_d`; `prepaid` = life < term - 1.
  Per-loan file kept untracked at `experiments/Short term analysis/data/derived/fully_paid_life.csv`.

## Key numbers (`mob_at_chargeoff_summary.csv`, `flags_summary.csv`; populations never pooled)

Months on book at charge-off, primary estimate:

| Population | Charge-offs | Median | IQR (p25-p75) | p10-p90 | 36m median | 60m median | Capped |
|---|---|---|---|---|---|---|---|
| full | 117,324 | 18 | 13-25 | 10-32 | 18 | 18 | 9,298 |
| static_train | 3,881 | 22 | 15-28 | 11-34 | 21 | 23 | 125 |
| static_test | 41,016 | 14 | 11-18 | 9-21 | 14 | 14 | 6,645 |
| dynamic | 47,556 | 14 | 11-18 | 9-22 | 14 | 15 | 7,135 |

- **Bound sensitivity** (`chargeoff_bound_sensitivity.csv`): medians move by at most 1 month between the
  120-day and 150-day bounds, in every population and term.
- **Censoring:** static_test and dynamic loans were issued 2015-2016 and observed for at most ~2 years, so
  only early charge-offs can appear; their lower medians (14) are mostly maturity censoring, not faster
  default. By issue year (full): median 22-24 months for 2010-2014 issues, 16 for 2015, 11 for 2016.
  The 60-month median equal to the 36-month one is also censoring: few 60-month loans have been observed
  long enough to default late. Part 5's vintage curves handle this properly.
- **Flags** (kept, reported separately): 113 charge-offs with last payment after maturity; 2,193
  charge-offs whose estimated charge-off month is after contractual maturity (full; 96 of them in
  static_train, none in static_test or dynamic); 0 rows with an impossible value (last payment before issue, or
  months on book <= 0). Fully Paid with last payment after maturity: 19,329 (full).
- **Every Fully Paid loan in static_test (132,484) and dynamic (151,184) is a prepayment**
  (life < term - 1): issued 2015-2016, they could only reach "Fully Paid" by the 2017-04 snapshot by
  paying early. Full population: 380,196 of 461,007 (82.5%) prepaid.

## Files
`chargeoff_dates.csv` (117,324 charge-offs, all derived columns, booleans 0/1),
`mob_at_chargeoff_summary.csv` (median, IQR, deciles by population x all/term/issue year x bound),
`chargeoff_bound_sensitivity.csv`, `flags_summary.csv`,
`mob_at_chargeoff_hist_{full,static_train,static_test,dynamic}.png`, `part3_chargeoff_date.log`.
