# Part 2: target check (short-term analysis)

Generated 2026-11-07 by `experiments/Short term analysis/part2_target_check.py`. EDA only, no model.
Population: full, 578,331 loans. `SNAPSHOT_MONTH` = 2017-04 (derived).

## 2a. Definition
See `default_definition.md` (LendingClub 10-Q charge-off policy quoted verbatim; Ferreira's target).

## 2b. Ferreira's relabelling
The cell-8 replacement strings match **0** raw values, so the relabelling never happened. All 761
"Does not meet the credit policy. Status:Charged Off" and 1,988 "...Status:Fully Paid" loans were
dropped (none of them is among the 578,331). The 578,331 are exactly the raw "Charged Off" (117,324)
and "Fully Paid" (461,007) loans issued 2007-2016. 743,516 raw loans were excluded, including 159 in
"Default" status and 22,588 late loans.

## 2c. Reconstruction from repayment amounts
Rule: fully paid if `total_rec_prncp >= funded_amnt - tol`; charged off if there is a principal
shortfall and `out_prncp == 0`.

| Tolerance | Agreement | Disagreements |
|---|---|---|
| $0.5 | 100.0000% | 0 |
| **$1 (primary)** | **100.0000%** | **0** |
| $5 | 99.9998% | 1 |

- The two classes separate cleanly: the largest principal shortfall among Fully Paid loans is $0.45;
  the smallest among Charged Off loans is $2.19 (id 5425613, issued Jun-2013, $0.42 recovered). Any
  tolerance from $0.45 up to $2.19 reproduces the target exactly; at $5 that one loan flips.
- `out_prncp` is 0 for every loan (both classes), so the "unresolved" category is empty.
- Recoveries are not a usable requirement: 47,138 charged-off loans (40.2%) have `recoveries == 0`.
- The 113 defaults with last payment after contractual maturity all reconstruct as charged off.
- Agreement is 100% in every issue year (`target_agreement_by_issue_year.csv`).
- `target_mismatches.csv` is therefore empty (header only) at the primary tolerance.

**Timing consistency** (`chargeoff_timing_check.csv`, `chargeoff_timing_gap_detail.csv`): a charge-off
fits the 120-day earliest charge-off rule if `last_pymnt_d + 1 + 4 months <= 2017-04`. 113,563 of
117,324 (96.8%) pass; **3,761 (3.2%) fail**, all recent:
- 2,034 last paid in Dec-2016 (one month short of the rule; within the +/-1-month error of monthly dates);
- 1,724 last paid Jan-Apr 2017 (2-5 months short): charged off earlier than 120 days after the
  apparent first missed payment. These are consistent with (a) bankruptcy charge-offs, which the policy
  allows earlier [3], and/or (b) a partial payment received while already delinquent, which makes
  `last_pymnt_d + 1` later than the true first missed instalment. Supporting evidence for (b): 23% of
  failing loans have a last payment below the instalment, against 6% of all charge-offs. Their
  recoveries share is low (7% vs 60%), as expected for very recent charge-offs;
- 3 had no payment and were issued too recently for the rule.
By issue year: 2012: 15, 2013: 109, 2014: 722, 2015: 1,663, 2016: 1,252.

**Implication for Part 3:** `last_pymnt_d + 1` is a lower bound on the start of delinquency only if no
payment was made while delinquent. Where a payment was received while late, the derived charge-off
month comes out too late. For these 3,761 loans the derived `chargeoff_month` would fall after
`SNAPSHOT_MONTH`, which is impossible. Part 3 should flag them and cap `chargeoff_month` at
`SNAPSHOT_MONTH` (or report them separately), rather than drop them.
