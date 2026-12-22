# H3.3 input check: 12-month state unemployment change (inputs only)

Design commit 8640e04 (2026-12-11 20:24). Test loans: 173,500; windows 35; states 50; issue months 2015-03 to 2016-12.

Distinct values: 35 (from -2.3 to +1.5).

-2.3       14
-2.1      169
-2.0      866
-1.9     1390
-1.8      674
-1.7      710
-1.6     1166
-1.5      837
-1.4    11400
-1.3    12263
-1.2     7566
-1.1    15449
-1.0    19795
-0.9    13790
-0.8    16148
-0.7    14182
-0.6    10222
-0.5     7245
-0.4     9474
-0.3     5605
-0.2     5830
-0.1     4974
 0.0     4759
 0.1     3531
 0.2     1816
 0.3     2159
 0.4      845
 0.5      139
 0.7      166
 0.8        3
 1.0      200
 1.1       33
 1.2       33
 1.4       24
 1.5       23

Tercile cut-points (inverted CDF): [-1.0, -0.7]; tercile shares {'strongest improvement': 0.4167, 'middle': 0.2543, 'weakest improvement or worsening': 0.329}.
Rule applied: **terciles** (cut-points [-1.0, -0.7]).

  grouping                            group  n_loans    share  n_states  n_windows  min_change  max_change
conditions            strongest improvement    72299 0.416709        29         34        -2.3        -1.0
conditions                           middle    44120 0.254294        37         35        -0.9        -0.7
conditions weakest improvement or worsening    57081 0.328997        47         35        -0.6         1.5
      size                            small     9307 0.053643        17         35        -2.3         1.5
      size                           medium    38067 0.219406        17         35        -2.0         1.1
      size                            large   126126 0.726951        16         35        -2.1         0.4

Conditions group x issue year:

issue_month                         2015   2016     All
conditions                                             
strongest improvement              61060  11239   72299
middle                             26716  17404   44120
weakest improvement or worsening   25176  31905   57081
All                               112952  60548  173500

Size group x issue year:

issue_month    2015   2016     All
size                              
small          5823   3484    9307
medium        24703  13364   38067
large         82426  43700  126126
All          112952  60548  173500

Size thirds: small (17): AK, DC, DE, HI, ID, ME, MS, MT, ND, NE, NH, NM, RI, SD, VT, WV, WY; medium (17): AL, AR, CT, IN, KS, KY, LA, MN, MO, NV, OK, OR, SC, TN, UT, WA, WI; large (16): AZ, CA, CO, FL, GA, IL, MA, MD, MI, NC, NJ, NY, OH, PA, TX, VA

Consistency: max |UR(M-1) - UR(M-2) - state_ur_diff| = 0.00e+00.

Prediction files (header and row count only):

                                                                                                      source                                       run  windows                                            headers rows_match_test_files
                  dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions                    Logistic Regression_RO     35.0                         test,pred_labels,pred_prob                  True
                  dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions                    Logistic Regression_RU     35.0                         test,pred_labels,pred_prob                  True
                  dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions                    Logistic Regression_SM     35.0                         test,pred_labels,pred_prob                  True
                  dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions               Logistic Regression_SM_BL_1     35.0                         test,pred_labels,pred_prob                  True
                  dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions               Logistic Regression_SM_BL_2     35.0                         test,pred_labels,pred_prob                  True
                  dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions              Logistic Regression_baseline     35.0                         test,pred_labels,pred_prob                  True
                  dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions                          Random Forest_RO     35.0                         test,pred_labels,pred_prob                  True
                  dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions                          Random Forest_RU     35.0                         test,pred_labels,pred_prob                  True
                  dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions                          Random Forest_SM     35.0                         test,pred_labels,pred_prob                  True
                  dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions                     Random Forest_SM_BL_1     35.0                         test,pred_labels,pred_prob                  True
                  dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions                     Random Forest_SM_BL_2     35.0                         test,pred_labels,pred_prob                  True
                  dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions                    Random Forest_baseline     35.0                         test,pred_labels,pred_prob                  True
         dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions_refactar                           (folder absent)      NaN                                                NaN                   NaN
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                    Logistic Regression_RO     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                Logistic Regression_RO_mev     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar       Logistic Regression_RO_mev_per_loan     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                    Logistic Regression_RU     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                Logistic Regression_RU_mev     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar       Logistic Regression_RU_mev_per_loan     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                    Logistic Regression_SM     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar               Logistic Regression_SM_BL_1     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar           Logistic Regression_SM_BL_1_mev     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar  Logistic Regression_SM_BL_1_mev_per_loan     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar               Logistic Regression_SM_BL_2     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar           Logistic Regression_SM_BL_2_mev     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar  Logistic Regression_SM_BL_2_mev_per_loan     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                Logistic Regression_SM_mev     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar       Logistic Regression_SM_mev_per_loan     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar              Logistic Regression_baseline     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar          Logistic Regression_baseline_mev     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar Logistic Regression_baseline_mev_per_loan     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                          Random Forest_RO     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                      Random Forest_RO_mev     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar             Random Forest_RO_mev_per_loan     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                          Random Forest_RU     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                      Random Forest_RU_mev     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar             Random Forest_RU_mev_per_loan     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                          Random Forest_SM     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                     Random Forest_SM_BL_1     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                 Random Forest_SM_BL_1_mev     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar        Random Forest_SM_BL_1_mev_per_loan     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                     Random Forest_SM_BL_2     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                 Random Forest_SM_BL_2_mev     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar        Random Forest_SM_BL_2_mev_per_loan     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                      Random Forest_SM_mev     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar             Random Forest_SM_mev_per_loan     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                    Random Forest_baseline     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar                Random Forest_baseline_mev     35.0                         test,pred_labels,pred_prob                  True
dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\_archive\predictions_refactar       Random Forest_baseline_mev_per_loan     35.0                         test,pred_labels,pred_prob                  True
                  dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step1_sampling                                  baseline     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                  dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step1_sampling                              class_weight     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                  dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step1_sampling                                        RO     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                  dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step1_sampling                                        RU     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                  dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step1_sampling                                        SM     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                  dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step1_sampling                                   SM_BL_1     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                  dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step1_sampling                                   SM_BL_2     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                    dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step2_optuna                                  baseline     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                    dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step2_optuna                              class_weight     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                    dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step2_optuna                                        RO     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                    dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step2_optuna                                        RU     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                    dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step2_optuna                                        SM     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                    dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step2_optuna                                   SM_BL_1     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                    dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step2_optuna                                   SM_BL_2     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
              dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step3_national_mev                                  baseline     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
              dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step3_national_mev                              class_weight     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
              dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step3_national_mev                                        RO     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
              dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step3_national_mev                                        RU     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
              dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step3_national_mev                                        SM     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
              dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step3_national_mev                                   SM_BL_1     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
              dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step3_national_mev                                   SM_BL_2     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4a_state_mev                                  baseline     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4a_state_mev                              class_weight     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4a_state_mev                                        RO     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4a_state_mev                                        RU     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4a_state_mev                                        SM     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4a_state_mev                                   SM_BL_1     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
                dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4a_state_mev                                   SM_BL_2     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
         dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4b_state_covariates                                  baseline     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
         dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4b_state_covariates                              class_weight     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
         dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4b_state_covariates                                        RO     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
         dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4b_state_covariates                                        RU     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
         dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4b_state_covariates                                        SM     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
         dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4b_state_covariates                                   SM_BL_1     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True
         dynamic_and_static\ANN_classification_scripts\mlp_extension\mlp_experiments\step4b_state_covariates                                   SM_BL_2     35.0 y_Actual,y_Predicted_probability,y_Predicted_label                  True