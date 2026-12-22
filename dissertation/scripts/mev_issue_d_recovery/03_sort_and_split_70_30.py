"""
Reproduces split_70_30.py's "sorted_by_issue_d_and_then_id" branch on our
own p2p_lendingclub_filtered_with_ids.csv (issue_d/id retained). Sorting
and the 70/30 split are both deterministic (sort by issue_d then id;
train_test_split(shuffle=False) is just a positional slice) -- no
randomness is involved, unlike split_70_30.py's separate shuffled-data
branch (seed 23872), which this script doesn't touch.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

_SCRIPT_DIR = Path(__file__).resolve().parent
_INTERMEDIATE_DIR = _SCRIPT_DIR.parents[1] / "data" / "mev_issue_d_recovery" / "intermediate"


def main():
    df = pd.read_csv(_INTERMEDIATE_DIR / "p2p_lendingclub_filtered_with_ids.csv", low_memory=False)
    print(f"Loaded: {df.shape}")

    sort_key = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df = df.assign(_sort_key=sort_key, _id_sort=df["id"].astype(int))
    df = df.sort_values(["_sort_key", "_id_sort"], kind="stable").drop(columns=["_sort_key", "_id_sort"])
    df = df.reset_index(drop=True)

    print(f"issue_d range after sort: {df['issue_d'].iloc[0]} .. {df['issue_d'].iloc[-1]}")

    y = df["loan_status"]
    X = df.drop(columns=["loan_status"])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, shuffle=False)
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train["loan_status"] = y_train
    X_test["loan_status"] = y_test

    print(f"train: {X_train.shape}, test: {X_test.shape}")

    X_train.to_csv(
        _INTERMEDIATE_DIR / "p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_70_percent_with_ids.csv",
        index=False,
    )
    X_test.to_csv(
        _INTERMEDIATE_DIR / "p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_30_percent_with_ids.csv",
        index=False,
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
