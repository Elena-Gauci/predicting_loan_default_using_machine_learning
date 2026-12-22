"""
mlp_pipeline -- shared building blocks for the MLP extension steps.

    Step 1 : Bernard's fixed MLP + class-imbalance handling
    Step 2 : Step 1 + Optuna-tuned architecture and sampling parameters
    Step 3 : Step 2 + national MEVs (UNRATE, CSUSHPISA)
    Step 4a: Step 2 + state MEVs ({STATE}UR, {STATE}STHPI), dummies kept
    Step 4b: Step 2 with the 50 addr_state dummies replaced by 6 continuous
             state covariates (2 state MEVs + population, income,
             Republican vote share, belief in God)

Every module here is a refactor of
    ../p2p-mlp-handoff/p2p-mlp-handoff/src/train_mlp.py
(the validated baseline, block 7 of hyperparameters.csv: 120/60, lr=0.001,
batch=32, dropout 0.5/0.5, patience=20 -> concatenated AUROC 0.7374).
train_mlp.py itself is NOT modified or imported; its logic is re-expressed
here so all steps can share one implementation instead of three
copies of a ~1,100-line script.

Module map:
    config.py         run-config schema (hyperparameters.csv + new columns),
                      step registry, feature-set (MEV_MERGE_REGISTRY) registry
    data.py           window loading, scaling, feature-set merges
                      (national MEVs, state MEVs, state covariates)
    demographic_prep.py  offline alignment of the 4 Step 4b covariates
    imbalance.py      RU / RO / SM / SM_BL_1 / SM_BL_2 / class_weight
    model.py          build_model(hp) -- fixed dict or Optuna trial
    train.py          one-window fit/evaluate (original callback + artifacts)
                      and the 35-window loop with resume logic
    metrics.py        extended metrics on the concatenated test predictions
    optuna_search.py  one Optuna study on window 0, then 35-window retrain
"""
