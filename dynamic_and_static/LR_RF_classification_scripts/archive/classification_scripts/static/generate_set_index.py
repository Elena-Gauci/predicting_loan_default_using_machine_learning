# generate_set_index.py
# Reconstructs train_sets.csv and test_sets.csv for the STATIC LR/RF baseline.
# These index files were not included in the downloaded Drive archive (Bernard, 2022).
# Static model: ONE training set (20,240 loans) tested against all 35 windows,
# confirmed by output filename 'results/baseline_static.csv' in lr_baseline.py.

import pandas as pd

# Single static training set — the 20,240-loan file Bernard describes in his
# static model methodology (sub-sampled from first 50% of sorted data, Section 3.2.4)
train_names = ['ohe_sorted_by_issue_d_and_then_id_train_data_20461_20240']
pd.DataFrame({'train_names': train_names}).to_csv('./data/train_sets.csv', index=False)

# All 35 test windows, each evaluated against the single static model
test_names = [f'test_{i}' for i in range(35)]
pd.DataFrame({'test_names': test_names}).to_csv('./data/test_sets.csv', index=False)

print("Generated train_sets.csv (1 static training set)")
print("Generated test_sets.csv (35 test windows)")