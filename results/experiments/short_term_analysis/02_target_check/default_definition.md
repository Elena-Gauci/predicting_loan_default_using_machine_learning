# Default definition used in this dataset

Written 2026-11-07 for the short-term (time-to-charge-off) analysis. Numbers are from
`part2_target_check.py` (files in this folder).

## LendingClub's loan statuses and charge-off policy

**Charge-off policy (verbatim, LendingClub 10-Q [3], Note 5 "Loans, Loans Held For Sale, Notes and
Certificates, and Loan Servicing Rights"):**

> "For all standard and custom personal loan products, the Company's charge-off policy is to charge off
> loans after 120 days and no later than 150 days past due, or earlier in the event of notification of
> borrower bankruptcy."

The same note states: "The Company places all loans for all loan products that are contractually past
due by 120 days or more on non-accrual status." [3]

EDGAR full-text search also finds the phrase "150 days past due" in the Q2-2016 10-Q and the FY2016 10-K
(filed 2017-02-28, the filing in force at the May-2017 data snapshot); only the Q3-2016 10-Q wording
above was read and checked word for word.

**"Default" status.** LendingClub's investor-facing status definitions describe a loan as in *Default*
when it has not been current for 121 days or more, and *Charged Off* when there is no longer a
reasonable expectation of further payments, which generally happens no later than 30 days after Default
status is reached (i.e. no later than 150 days past due) [3b]. This page could not be retrieved on
2026-11-07 (the old lendingclub.com URL now redirects to a different domain), so this sentence is a
paraphrase, **not a verified quotation**; the 10-Q sentence above is the authoritative source for the
timing.

Implication used in Part 3: the charge-off month lies 4 to 5 months after the first missed instalment
(120 to 150 days), earlier for bankruptcies. Bankruptcies cannot be identified in this dataset.

## Ferreira et al.'s target [1], inherited unchanged by Mizzi [2]

`dataset_aggregator.ipynb` cell 8 [1]:
1. tries to relabel "Does not meet the credit policy. Status:Charged Off" to "Charged Off" and
   "Does not meet the credit policy. Status:Fully Paid" to "Fully Paid";
2. keeps only `loan_status` in {"Charged Off", "Fully Paid"};
3. binarises: Charged Off = 1, Fully Paid = 0.

Every non-terminal loan is excluded: Current, In Grace Period, Late (16-30 / 31-120 days) and
**Default** (in Default status but not yet charged off at the snapshot).

**The relabelling in step 1 never fired** (`cell8_replacement_check.csv`). `pandas.Series.replace`
with a string does exact matching, and both replacement strings contain literal single quotes that are
not in the data (the Charged Off one also has a trailing `'Current'`). They match 0 raw values. So all
2,749 "Does not meet the credit policy" loans (761 Status:Charged Off and 1,988 Status:Fully Paid, all
from LoanStats3a, issued Jun-2007 to Dec-2010) were **dropped**, not relabelled. None of them is among the 578,331
loans. The Fully Paid string is malformed too, not only the Charged Off one.

So the target is: **1 = raw "Charged Off", 0 = raw "Fully Paid"**, for loans issued 2007-2016 that had
reached one of these two terminal statuses by the snapshot (last payment month 2017-04, files dated
2017-05-01).

## Raw status counts, 2007-2016 issues (`raw_status_counts.csv`, `raw_vs_ferreira_crosstab.csv`)

| Raw `loan_status` | Loans | In the 578,331 |
|---|---|---|
| Fully Paid | 461,007 | all (target 0) |
| Charged Off | 117,324 | all (target 1) |
| Current | 707,753 | none |
| Late (31-120 days) | 18,586 | none |
| In Grace Period | 10,267 | none |
| Late (16-30 days) | 4,002 | none |
| Does not meet the credit policy. Status:Fully Paid | 1,988 | none |
| Does not meet the credit policy. Status:Charged Off | 761 | none |
| Default | 159 | none |
| **Total** | **1,321,847** | 578,331 |

## References

[1] Ferreira, L. E. B., Barddal, J. P., Gomes, H. M., Enembreck, F. (2017). Improving credit risk
prediction in online peer-to-peer (P2P) lending using imbalanced learning techniques. ICTAI 2017. Code:
https://github.com/jpbarddal/resampling-p2p-lending (`dataset_aggregator.ipynb`, copy in
`dissertation/data/mev_issue_d_recovery/raw/ferreira_repo/`).

[2] Mizzi, B. (2022). Dissertation replicating and extending [1] (see CONTEXT.md Section 1).

[3] LendingClub Corporation, Form 10-Q for the quarter ended 30 September 2016, filed 2016-11-09,
Note 5. https://www.sec.gov/Archives/edgar/data/1409970/000140997016002922/q31610q.htm

[3b] LendingClub, "Collection of Monthly Payments" (investor help page,
https://www.lendingclub.com/info/collections-process.action). Not retrievable on 2026-11-07; cited for
the status names only, not quoted.
