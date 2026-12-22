# generate_dynamic_index.py — updated
# Creates both index files needed by Bernard's dynamic scripts:
# - info.csv          → used by baseline_p2p_all_way_forward.py
#                        and ensemble_p2p_all_way_forward.py
# - sampling_info.csv → used by all sampling_p2p_*_way_forward.py scripts
# Both have identical structure: train_names, test_names columns, 35 rows

import pandas as pd

NUM_WINDOWS = 35
rows = [{'train_names': f'train_{i}', 'test_names': f'test_{i}'}
        for i in range(NUM_WINDOWS)]
df = pd.DataFrame(rows)

df.to_csv('./data/info.csv', index=False)
print(f"Generated info.csv with {NUM_WINDOWS} paired windows")

df.to_csv('./data/sampling_info.csv', index=False)
print(f"Generated sampling_info.csv with {NUM_WINDOWS} paired windows")