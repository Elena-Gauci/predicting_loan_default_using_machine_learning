"""
Reproduces create_training_and_testing_windows_sorted_by_issue_d_and_then_id_2.py
on our own 70/30 split (issue_d/id retained), with two changes:

1. issue_d and id are KEPT in the output train_N.csv/test_N.csv instead of
   being dropped at the end.
2. train_N's window position is shifted by -1*step relative to what the
   Ferreira repo's script literally computes for train_N in the same loop
   iteration as test_N. This was discovered empirically, not assumed: an
   early version of this script (matching the Ferreira repo's script
   verbatim) reproduced every test_N.csv byte-for-byte, but every train_N.csv
   came out equal to the EXISTING train_(N+1).csv instead. Row-level
   fingerprinting (matching on loan_amnt/int_rate/installment/annual_inc)
   confirmed existing train_0.csv is the 20,240-row training slice that
   would immediately precede test_-1 (i.e. one virtual window before
   test_0) -- NOT train.tail(20240) as the Ferreira repo's script computes
   for its own "index=0" case. So Bernard's actual generation script (not
   identical to what's public in Ferreira's repo) paired train_N with the
   window position belonging to test_(N-1), with train_0 extrapolating
   that pattern one step further back using pure train-set rows (no test
   rows needed, since the virtual index stays comfortably within train).

   Net effect: train_N (for all N) is simply a fixed-width 20,240-row
   window sliding forward by `step` through the concatenated train+test
   set, starting at position len(train) - 20240 - step for N=0. Verified
   against the actual existing dynamic/data/train_N.csv files at N=0, 1,
   4, 5, 9/10 (boundary), 20, 33 -- all exact matches after this fix.

window_size=5000, step=5000, train_percentage=0.05 -- inferred from
CONTEXT.md (34 windows of 5,000 test loans + 1 final window of 3,500;
each training set fixed at 20,240 loans) and confirmed by the resulting
window count (35) matching exactly.
"""

from pathlib import Path
import math

import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
_INTERMEDIATE_DIR = _SCRIPT_DIR.parents[1] / "data" / "mev_issue_d_recovery" / "intermediate"
_OUT_DIR = _SCRIPT_DIR.parents[1] / "data" / "mev_issue_d_recovery" / "windows_with_issue_d"

WINDOW_SIZE = 5000
STEP = 5000
TRAIN_PERCENTAGE = 0.05
NO_OF_TRAINING_RECORDS = 20240


def separate_dates(dataframe, columns):
    for f in columns:
        dataframe[f] = pd.to_datetime(dataframe[f], format="%b-%Y")
        year = dataframe[f].apply(lambda x: x.strftime("%Y") if not pd.isnull(x) else "")
        month = dataframe[f].apply(lambda x: x.strftime("%m") if not pd.isnull(x) else "")
        dataframe[f + "_month"] = pd.to_numeric(month)
        dataframe[f + "_year"] = pd.to_numeric(year)
    return dataframe


def main():
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(
        _INTERMEDIATE_DIR / "p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_70_percent_with_ids.csv"
    ).reset_index(drop=True)
    test = pd.read_csv(
        _INTERMEDIATE_DIR / "p2p_lendingclub_filtered_sorted_by_issue_d_and_then_id_30_percent_with_ids.csv"
    ).reset_index(drop=True)

    num_of_iterations = math.ceil(((len(test.index) - WINDOW_SIZE) / STEP) + 1)
    print(f"We will have {num_of_iterations} windows")

    df_issue_d_freq = pd.DataFrame({"issue_d": test.issue_d.unique()})
    df_issue_d_freq["issue_d_orig"] = df_issue_d_freq["issue_d"]
    df_issue_d_freq = separate_dates(df_issue_d_freq, ["issue_d"])
    df_issue_d_freq = df_issue_d_freq.sort_values(["issue_d_year", "issue_d_month"], ascending=[True, True])

    entire_df = pd.concat([train, test], ignore_index=True)
    train_df_issue_d_freq = pd.DataFrame({"issue_d": entire_df.issue_d.unique()})
    train_df_issue_d_freq["issue_d_orig"] = train_df_issue_d_freq["issue_d"]
    train_df_issue_d_freq = separate_dates(train_df_issue_d_freq, ["issue_d"])
    train_df_issue_d_freq = train_df_issue_d_freq.sort_values(["issue_d_year", "issue_d_month"], ascending=[True, True])

    train_names, test_names = [], []
    df = test
    combined = pd.concat([train, test], ignore_index=True)
    train_len = len(train)

    for i in range(num_of_iterations):
        if len(df.index) >= WINDOW_SIZE:
            to_use = df.head(WINDOW_SIZE)
            if STEP > 0:
                df = df.iloc[STEP:]
        else:
            to_use = df

        df_issue_d_freq["window_" + str(i)] = df_issue_d_freq["issue_d_orig"].map(to_use["issue_d"].value_counts())

        # KEPT (this is the fix): issue_d/id are NOT dropped here, unlike
        # the original script.
        to_use.to_csv(_OUT_DIR / f"test_{i}.csv", index=False)
        test_names.append(f"test_{i}")

        # train_i uses the window position belonging to test_(i-1) -- see
        # module docstring. virtual_index = (i-1)*STEP; the resulting
        # train slice is always exactly NO_OF_TRAINING_RECORDS rows wide.
        virtual_index = (i - 1) * STEP
        start = train_len - NO_OF_TRAINING_RECORDS + virtual_index
        new_train = combined.iloc[start: start + NO_OF_TRAINING_RECORDS]

        train_df_issue_d_freq["window_" + str(i)] = train_df_issue_d_freq["issue_d_orig"].map(
            new_train["issue_d"].value_counts()
        )

        new_train.to_csv(_OUT_DIR / f"train_{i}.csv", index=False)
        train_names.append(f"train_{i}")

        print(f"Finished window {i}")

    df_issue_d_freq = df_issue_d_freq.drop(columns=["issue_d"])
    df_issue_d_freq.to_csv(_OUT_DIR / "test_issue_d_window_freq.csv", index=False)

    train_df_issue_d_freq = train_df_issue_d_freq.drop(columns=["issue_d"])
    train_df_issue_d_freq.to_csv(_OUT_DIR / "train_issue_d_window_freq.csv", index=False)

    info = pd.DataFrame({
        "train_names": train_names, "test_names": test_names,
        "window_no": list(range(num_of_iterations)),
    })
    info.to_csv(_OUT_DIR / "info.csv", index=False)

    print(f"\nDone. Wrote {num_of_iterations} windows to {_OUT_DIR}")


if __name__ == "__main__":
    main()
