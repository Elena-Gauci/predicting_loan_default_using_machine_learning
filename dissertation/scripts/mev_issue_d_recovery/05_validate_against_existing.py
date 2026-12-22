"""
Validation gate: drops issue_d/id from our rebuilt windows_with_issue_d/
train_N.csv/test_N.csv and diffs them row-for-row against the ACTUAL
existing dynamic/data/train_N.csv/test_N.csv. Only if this passes should
the recovered issue_d column be trusted for a real per-loan MEV merge.

Never writes to dynamic/data/ or dynamic/data_mev/ -- read-only comparison.
"""

from pathlib import Path

import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
_REBUILT_DIR = _SCRIPT_DIR.parents[1] / "data" / "mev_issue_d_recovery" / "windows_with_issue_d"
_EXISTING_DIR = (
    _SCRIPT_DIR.parents[2]
    / "dynamic_and_static" / "LR_RF_classification_scripts" / "classification_scripts"
    / "dynamic" / "data"
)
_OUT_DIR = _SCRIPT_DIR.parents[1] / "data" / "mev_issue_d_recovery" / "validation"


def compare_one(name, rebuilt_path, existing_path):
    rebuilt = pd.read_csv(rebuilt_path, low_memory=False)
    existing = pd.read_csv(existing_path, low_memory=False)

    rebuilt_stripped = rebuilt.drop(columns=["issue_d", "id"], errors="ignore").reset_index(drop=True)
    existing = existing.reset_index(drop=True)

    row = {
        "file": name,
        "rebuilt_rows": rebuilt_stripped.shape[0],
        "existing_rows": existing.shape[0],
        "rows_match": rebuilt_stripped.shape[0] == existing.shape[0],
        "rebuilt_cols": rebuilt_stripped.shape[1],
        "existing_cols": existing.shape[1],
        "col_set_match": set(rebuilt_stripped.columns) == set(existing.columns),
    }

    if not row["col_set_match"]:
        row["extra_in_rebuilt"] = ";".join(sorted(set(rebuilt_stripped.columns) - set(existing.columns)))
        row["extra_in_existing"] = ";".join(sorted(set(existing.columns) - set(rebuilt_stripped.columns)))
        row["n_mismatched_cells"] = None
        row["exact_match"] = False
        return row

    row["extra_in_rebuilt"] = ""
    row["extra_in_existing"] = ""

    if row["rows_match"]:
        common_cols = list(existing.columns)
        rebuilt_aligned = rebuilt_stripped[common_cols]
        existing_aligned = existing[common_cols]

        mismatches = 0
        for col in common_cols:
            a = rebuilt_aligned[col]
            b = existing_aligned[col]
            if a.dtype == bool:
                a = a.astype(int)
            if b.dtype == bool:
                b = b.astype(int)
            if np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number):
                diff = ~np.isclose(a.values, b.values, equal_nan=True, rtol=1e-6, atol=1e-8)
            else:
                diff = (a.astype(str).values != b.astype(str).values)
            mismatches += int(diff.sum())
        row["n_mismatched_cells"] = mismatches
        row["exact_match"] = mismatches == 0
    else:
        row["n_mismatched_cells"] = None
        row["exact_match"] = False

    return row


def main():
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    for i in range(35):
        for kind in ("train", "test"):
            name = f"{kind}_{i}"
            rebuilt_path = _REBUILT_DIR / f"{name}.csv"
            existing_path = _EXISTING_DIR / f"{name}.csv"
            if not rebuilt_path.exists() or not existing_path.exists():
                results.append({"file": name, "error": "missing file"})
                continue
            print(f"Comparing {name}...")
            results.append(compare_one(name, rebuilt_path, existing_path))

    report = pd.DataFrame(results)
    report.to_csv(_OUT_DIR / "diff_report.csv", index=False)

    n_exact = report["exact_match"].sum() if "exact_match" in report else 0
    n_total = len(report)

    summary_lines = [
        "# Validation summary: rebuilt windows_with_issue_d vs. existing dynamic/data",
        "",
        f"Files compared: {n_total}",
        f"Exact match: {n_exact}/{n_total}",
        "",
    ]
    if n_exact < n_total:
        failing = report[~report.get("exact_match", pd.Series([False] * n_total)).fillna(False)]
        summary_lines.append("Failing files:")
        summary_lines.append(failing.to_string(index=False))
    else:
        summary_lines.append("All files match exactly (after dropping issue_d/id from the rebuild).")

    summary_path = _OUT_DIR / "validation_summary.md"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print(f"\n{n_exact}/{n_total} files match exactly.")
    print(f"Report: {_OUT_DIR / 'diff_report.csv'}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
