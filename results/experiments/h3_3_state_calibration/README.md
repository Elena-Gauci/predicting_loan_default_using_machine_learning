# H3.3: calibration gain by groups of states (design of 11 December 2026, commit 8640e04)

Test loans: 173,500 (35 dynamic test windows). Bootstrap: 1000 resamples of the windows, seed 935, one draw matrix shared by all tests. BH family: 216 headline tests (216 when every run is present). MLP predictions from `mlp_experiments_gpu2026/`.

Conditions rule: terciles, cut-points [-1.0, -0.7].
Size thirds: small: AK, DC, DE, HI, ID, ME, MS, MT, ND, NE, NH, NM, RI, SD, VT, WV, WY; medium: AL, AR, CT, IN, KS, KY, LA, MN, MO, NV, OK, OR, SC, TN, UT, WA, WI; large: AZ, CA, CO, FL, GA, IL, MA, MD, MI, NC, NJ, NY, OH, PA, TX, VA

Gain = metric(no-MEV) - metric(run), positive = better. Headline = difference in gain between the contrasted groups; expected direction positive.

Decision 50 (supported = some state-MEV difference with q < 0.05, either direction, and no placebo difference of that grouping and model with q < 0.05):

  grouping model  n_state_tests  n_placebo_tests  state_significant state_significant_directions  placebo_significant  complete  supported
      size    LR             18               18                  4            expected,opposite                    3      True      False
conditions    LR             18               18                  1                     opposite                    2      True      False
      size    RF             18               18                  9            expected,opposite                    6      True      False
conditions    RF             18               18                  4                     opposite                    1      True      False
      size   MLP             18               18                 11            expected,opposite                    6      True      False
conditions   MLP             18               18                  4                     expected                    2      True      False

Secondary (not deciding support): within_group.csv (unadjusted), unit_gains.csv, meta_regression.csv, forest_*.png. Units (>= 100 test defaults): see units.csv.