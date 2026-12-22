# check_resume_point.py
# Determines the correct START_FROM_WINDOW for dynamic LR SMOTE-variant scripts
# by counting _prob.png plot files written per completed window by
# classifyCrossValidation.py. Each completed window writes exactly one
# _prob.png file, making it a reliable single-file completion marker [3].
#
# Usage: run from the dynamic/ folder before any batch restart to confirm
# resume points across all SMOTE-variant scripts simultaneously.

import os
from pathlib import Path

# Results folder contains all plot files written by classifyCrossValidation.py
results_dir = Path("./results")

def get_resume_point(classifier_prefix: str) -> tuple[int, int]:
    """
    Count completed windows for a given classifier prefix by finding all
    _prob.png files matching the pattern, extracting window numbers,
    and returning the highest complete window and the next window to run.

    Parameters
    ----------
    classifier_prefix : str
        Filename prefix to match, e.g. 'Logistic Regression_SM_train'
        Must NOT match BL1/BL2 variants unless explicitly intended.

    Returns
    -------
    tuple[int, int]
        (last_completed_window, next_window_to_run)
        Returns (-1, 0) if no windows have been completed yet.
    """
    completed = set()

    for f in results_dir.glob(f"{classifier_prefix}*_prob.png"):
        # Extract window number from pattern: ..._train_N_test_N_prob.png
        # Split on '_train_' gives [..., 'N_test_N_prob'], then split on '_test_'
        parts = f.stem.split("_train_")
        if len(parts) == 2:
            try:
                window_num = int(parts[1].split("_test_")[0])
                completed.add(window_num)
            except ValueError:
                # Filename did not match expected pattern — skip silently
                continue

    if not completed:
        return -1, 0  # No windows completed yet

    last_complete = max(completed)
    return last_complete, last_complete + 1


# Define prefix for each LR SMOTE-variant script.
# The prefix must match plot filenames exactly as written by
# classifyCrossValidation.py — check results/ folder if uncertain.
scripts = {
    "LR SMOTE    ": "Logistic Regression_SM_train",       # excludes BL variants
    "LR SMOTE BL1": "Logistic Regression_SM_BL_1_train",
    "LR SMOTE BL2": "Logistic Regression_SM_BL_2_train",
}

print("\n── Resume Point Summary ──────────────────────────────────")
for label, prefix in scripts.items():
    last, resume = get_resume_point(prefix)
    if last == -1:
        print(f"{label}: no windows completed — start from window 0")
    else:
        print(f"{label}: completed through window {last}, resume from window {resume}")
print("──────────────────────────────────────────────────────────\n")