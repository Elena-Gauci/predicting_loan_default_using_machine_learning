# Part 4: EDA on the term variable

Generated 2026-11-07 by `experiments/Short term analysis/part4_term_eda.py`. EDA only, no model.
Populations reported separately, never pooled. Quarters are the primary grain; quarters with < 100 loans
are kept (`below_min_loans`) and drawn hollow/grey. Dates monthly, +/-1 month.

**Censoring label.** By-quarter results for 2015-2016 issues carry `censored_vintage = True` and are
shaded: only loans terminal by 2017-04 are included, so they are biased toward early events. **The
selection starts earlier than 2015** (`term_share_by_quarter.csv`, full): included loans as a share of
all issued loans fall from ~100% (2012Q1) to 88% (2014Q1), 46% (2015Q1) and 6% (2016Q4).

## 1. Contractual term over time (`term_share_by_quarter.csv/.png`)
- 60-month share (included loans): full 23.9%, static_train 22.1%, static_test 27.9%, dynamic 28.0%.
  None before 2010Q2 (60-month loans introduced 2010); 33-38% in 2010Q3-2011Q4; 15-20% in 2012-2013;
  25-30% in 2014Q2-2015Q4; 22-27% in 2016.
- Against ALL issued loans (raw, any status; full only): 60-month loans are under-represented among
  included loans from 2012Q2, most of all in 2013Q2-2014Q1 (e.g. 2014Q1: 18.8% included vs 28.1%
  issued), because 60-month loans issued then had not matured by 2017-04 unless they prepaid or defaulted.

## 2. Actual loan life, Fully Paid (`fp_life_by_quarter_term.csv/.png`, `prepay_share_by_quarter_term.csv/.png`)
- Median actual life falls with vintage for both terms (2010-11 36m loans: ~33 months; 2014Q1: 28);
  2015-16 vintages are short by construction (censored).
- Prepayment share (life < term - 1) is 100% of Fully Paid loans in static_test and dynamic, 82.5% in full.

## 3. By loan type (`by_loan_type.csv`, `default_rate_by_grade_term.png`)
Full population, all terms (quintile edges of `loan_amnt` from full: 6,725 / 10,000 / 15,000 / 20,875):

| Grade | Loans | 60m share | Default rate | FP median life | FP prepaid |
|---|---|---|---|---|---|
| A | 93,690 | 2.4% | 6.5% | 19 | 79% |
| B | 168,460 | 10.4% | 12.9% | 19 | 79% |
| C | 156,365 | 25.2% | 22.0% | 16 | 85% |
| D | 92,109 | 35.6% | 29.8% | 16 | 85% |
| E | 46,253 | 63.0% | 38.5% | 14 | 91% |
| F | 17,098 | 78.0% | 44.6% | 13 | 93% |
| G | 4,356 | 87.3% | 49.2% | 12 | 96% |

60-month share rises with loan size (Q1 2.2% to Q5 48.3%), and so does the default rate (16.5% to 23.5%).
`purpose` is mostly debt_consolidation (342,188 loans, 21.4% default) and credit_card (122,881, 17.3%).
Term, grade and amount are strongly correlated; per-term splits are in the csv.

## 4. Charge-off by term (`chargeoff_rate_by_quarter_term.csv/.png`, `chargeoff_timing_by_term.csv`)

| Population | Term | Charge-offs | Median mob | Share within 12m | Share within 24m |
|---|---|---|---|---|---|
| full | 36 | 71,705 | 18 | 23.0% | 75.4% |
| full | 60 | 45,619 | 18 | 20.3% | 72.3% |
| static_train | 36 | 2,418 | 21 | 14.6% | 63.0% |
| static_train | 60 | 1,463 | 23 | 12.6% | 57.6% |
| static_test | 36 | 24,963 | 14 | 39.5% | 99.7% |
| static_test | 60 | 16,053 | 14 | 34.8% | 99.8% |
| dynamic | 36 | 28,782 | 14 | 36.6% | 97.3% |
| dynamic | 60 | 18,774 | 15 | 32.4% | 97.3% |

Shares are among charge-offs (primary 150-day estimate; the 120-day bound adds ~4-7 points within 12m).
The static_test/dynamic shares near 100% within 24 months are censoring: those vintages could not yet
show later charge-offs. 60-month charge-off rates are higher than 36-month in every population and quarter
with >= 100 loans per term, except 2016Q4 (full / static_test / dynamic: 2.4% vs 3.1%, a censored vintage).
