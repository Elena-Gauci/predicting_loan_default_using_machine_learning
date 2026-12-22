# Part 5: vintage analysis using charge-off dates

Generated 2026-11-07 by `experiments/Short term analysis/part5_vintage.py`. EDA only, no model.
Populations never pooled. Dates monthly, +/-1 month; charge-off month = last payment + 1 + 5 months,
capped at SNAPSHOT_MONTH 2017-04.

[5] Kaplan, E. L., Meier, P. (1958). Nonparametric estimation from incomplete observations. Journal of
the American Statistical Association 53(282), 457-481.

**Two denominators.** "included" = the loans in the population (terminal by 2017-04, a selected
sample). "issued" (full only) = all loans issued in the quarter, any status (raw files). All charge-offs
up to the snapshot are in the data, so the issued denominator removes the terminal-only selection
(2007-2010 caveat: 2,749 "does not meet the credit policy" loans are in the raw counts, Part 2b).

## 1. Vintage curves (`vintage_curves.csv/.png`)
Cumulative share charged off by months on book 3..60 per issue quarter, cut at the last fully observable
month on book (charge-off month includes the 5-month lag). With the **included** denominator the late
vintages appear to charge off far faster (2015Q1 reaches ~21-25% by month 24). With the **issued**
denominator the curves overlap closely over the first 24 months; 2007-2011 vintages end lower.
**Late vintages charge off at about the same speed but are cut off.** The apparent speed-up is the
terminal-only selection.

## 2. Fixed-horizon charge-off rate (`fixed_horizon_by_quarter.csv/.png`, `fixed_horizon_by_month.csv`)
Eligible if issue month + horizon + 5 <= 2017-04: **last eligible issue month 2016-05 (6m), 2015-11 (12m),
2014-11 (24m).** The 6m horizon (added 2026-11-07 on request) is **uninformative by construction**: under the
150-day convention no charge-off can fall before month 6 on book (issue + 1 + 5), so the 1,255 charge-offs
within 6 months are the 1,132 never-paid loans plus 163 capped ones (the two groups overlap).
Use item 7's 9m cumulative incidence instead.

| Full, issue quarter | Existing target | Within 12m (included) | Within 12m (issued) | Within 24m (issued) |
|---|---|---|---|---|
| 2012Q1 | 16.1% | 2.3% | 2.3% | 8.6% |
| 2013Q1 | 15.5% | 1.9% | 1.8% | 7.8% |
| 2014Q1 | 16.5% | 1.9% | 1.7% | 8.0% |
| 2014Q3 | 23.7% | 3.2% | 1.9% | 8.9% |
| 2015Q1 | 26.2% | 4.7% | 2.1% | n/a |
| 2015Q3 | 26.8% | 6.2% | 2.1% | n/a |
| 2016Q4 | 2.9% | n/a | n/a | n/a |

- **With the issued denominator, the 12-month rate is flat at 1.5-2.4% from 2012Q1 to 2015Q3, and the
  24-month rate is flat at ~7.5-9.4% to 2014Q3.** No change in early-default risk across these vintages.
- The existing target **rises** from 16.5% (2014Q1) to 27% (2015Q2-Q3). The included-denominator 12m rate
  also rises (1.9% to 6.2%). Both rises come from the shrinking denominator (fewer non-defaulted loans have
  reached a terminal status), not from risk.
- The existing target's **fall** (static_test monthly: 27.8% Mar-2015 to 0.5% Dec-2016) lies almost
  entirely in 2016 issues, which no 12-month horizon can cover by 2017-04 (last eligible: Nov-2015). Over
  the eligible static_test months (Mar-Nov 2015) the existing rate is flat-to-falling (27.8% to 24.9%)
  while the 12m included rate rises (4.8% to 7.9%). The fall itself cannot be tested with a 12m horizon;
  together with the flat issued-denominator rates it is consistent with maturity censoring, not risk
  change. Item 7 (survival analysis) extends the test into 2016.

## 3. Selection by early payoff (`early_payoff_selection.csv/.png`)
Composition of included loans per quarter: prepaid Fully Paid / Fully Paid at term / Charged Off, and
(full) included / issued. For 2015-2016 vintages every included Fully Paid loan is a prepayment, with
median life falling with vintage. This is the mechanism behind the gradient: the later the vintage, the
more the included non-defaults are early payoffs and the fewer loans are included at all.

## 4. Calendar-time charge-offs (`calendar_chargeoffs.csv`, `calendar_chargeoffs_vs_mev_{raw,transformed}.png`)
Charge-offs by estimated calendar charge-off month per population (loans capped at 2017-04 excluded from
the plot, counted in the csv), next to the 13 monthly MEVs (live FRED/Yahoo fetch via `merge_mevs.py`,
cached to `experiments/Short term analysis/data/derived/`). Descriptive only: counts follow origination
volume and the selection, not a hazard.

## 5. Origination MEV vs charge-off-time MEV (`mev_gap_summary.csv`)
Change = MEV(charge-off month) - MEV(issue_d - 1, the value the models see). Full population
(117,324 charge-offs, no missing MEV values):

| Series | Median abs change (raw) | Share > 1 SD (raw) | Median abs change (transformed) | Share > 1 SD (transformed) |
|---|---|---|---|---|
| UNRATE | 1.0 pt | 19.5% | 0.10 | 45.8% |
| GDPC1 | 649.5 | 24.4% | 0.0027 | 39.7% |
| USEPUINDXM | 23.5 | 29.0% | 0.17 | 38.1% |
| VIX | 2.7 | 11.7% | 0.14 | 34.2% |
| INDPRO | 2.36 | 7.5% | 0.0053 | 33.1% |
| UMCSENT | 6.9 | 23.6% | 0.034 | 29.0% |
| RUSSELL2000 | 142.6 | 19.9% | 0.031 | 25.8% |
| SP500 | 263.6 | 21.1% | 0.021 | 23.6% |
| CPIAUCSL | 4.93 | 2.0% | 0.0017 | 22.9% |
| CSUSHPISA | 14.0 | 40.3% | 0.0015 | 6.8% |
| TB3MS | 0.25 pt | 0.2% | 0.03 | 5.4% |
| NFCI | 0.18 | 0.4% | 0.035 | 1.1% |
| FEDFUNDS | 0.28 pt | 0.2% | 0.28 (level) | 0.2% |

SD = SD of the monthly series 2007-01 to 2017-04. Median time from issue to charge-off is about 19 months
(mob 18 + the 1-month lag). For the transformed (monthly change) series the charge-off-time value often
differs by more than one SD from the origination value (23-46% for 8 of 13 series): the origination MEV
says little about conditions at charge-off. Per-population values are in the csv.

## 6. Non-terminal loans (`non_terminal_by_quarter.csv`)
Raw loans issued 2007-2016 that were Current / In Grace Period / Late / Default at the snapshot: **740,767**
(2012: 1,572; 2013: 11,278; 2014: 81,134; 2015: 272,924; 2016: 373,859; none before 2012).
740,767 + 2,749 credit-policy loans = the 743,516 raw loans excluded from the 578,331 (Part 2b).

## 7. Survival analysis per vintage (`km_cif_by_vintage.csv`, `km_cif_curves.png`, `km_horizon_by_quarter.csv/.png`)
Approved 2026-11-07. Population **all_issued** (its own population, never pooled): the 578,331 terminal
loans + the 740,767 non-terminal loans censored at 2017-04 = 1,319,098 loans (the 2,749 credit-policy loans
are excluded, as in Ferreira's dataset). Time = months on book; event = charge-off (Part 3 primary month);
Fully Paid = payoff. Two estimators per issue quarter, each value reported only while >= 100 loans are at risk:
- **Cumulative incidence** (Aalen-Johansen; payoff as a competing event) = share of the vintage charged off
  by month t. This is the main measure.
- **Kaplan-Meier** 1 - S(t) with payoffs censored [5] = net charge-off risk if nobody prepaid; higher than the
  cumulative incidence (e.g. 2015Q1 at 24m: 12.3% vs 9.8%) because 82% of Fully Paid loans prepay.

**Check:** for every vintage from 2011 on, the cumulative incidence at 6/12/24 months equals the issued-
denominator fixed-horizon rate of item 2 exactly (the 2007-2010 gaps, up to 0.067, come only from the
credit-policy loans inside the issued counts).

**Snapshot-edge flag.** Capped charge-offs (Part 3) sit at each issue month's last observable month, where
few loans remain at risk, so any capped charge-off inside a horizon inflates the estimate (`edge_affected_*`,
drawn hollow). Unaffected values exist to: 9m 2016Q2, 12m 2016Q1, 24m 2015Q1.

| Issue quarter | Existing target (full) | Charged off within 9m | within 12m | within 24m |
|---|---|---|---|---|
| 2013Q1 | 15.5% | 0.6% | 1.8% | 7.8% |
| 2014Q1 | 16.5% | 0.5% | 1.7% | 8.0% |
| 2015Q1 | 26.2% | 0.7% | 2.1% | 9.8% |
| 2015Q3 | 26.8% | 0.8% | 2.1% | (edge) |
| 2016Q1 | 23.6% | 0.8% | 2.6% | (edge) |
| 2016Q2 | 20.5% | 1.0% | (edge) | (edge) |
| 2016Q3 | 12.0% | (edge) | (edge) | (edge) |
| 2016Q4 | 2.9% | (edge) | (edge) | (edge) |

**Reading.** Across every vintage that can be measured cleanly, the share charged off within 9 / 12 months
is flat or slightly rising (9m: 0.5-1.0% from 2014Q1 to 2016Q2; 12m: 1.5-2.6% to 2016Q1), while the existing
target first rises (to 27%) and then falls (23.6% in 2016Q1, 20.5% in 2016Q2). **The existing target's
movements over 2014-2016Q2 are therefore not changes in early-default risk; they come from the terminal-only
selection and maturity censoring.** 2016Q3-Q4, where the existing target collapses to 12% and 2.9%, cannot be
measured cleanly with these monthly dates (every estimate there is edge-affected).
