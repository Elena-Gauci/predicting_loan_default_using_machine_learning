"""
EDA on the raw and transformed monthly MEV table and per-window blended
MEV values -- a design/validation step that precedes merge_mevs.py's write
step (this script never calls merge_mevs.merge_mevs(), and never writes to
dynamic/data_mev/).

Both bugs flagged in the previous EDA session (pandas resample("ME") vs
pandas 2.0.3, and the leading-space FRED_API_KEY) are now fixed directly
in merge_mevs.py, so this script calls it unmodified -- no local
workarounds left here.

INT_RATE x MEV CORRELATION -- METHODOLOGY NOTE (see Part 0 finding)
---------------------------------------------------------------------------
int_rate survives as continuous numeric data in train_N.csv/test_N.csv,
but only at the per-loan level, and per-loan issue_d does not survive
anywhere in this repo (see merge_mevs.py's own docstring) -- so there is
no monthly int_rate series to correlate against the monthly MEV table.
The only level at which int_rate and MEV values coexist is per dynamic
window. So this correlation is computed at window granularity (n=35):
mean int_rate across that window's train+test loans, vs. that window's
blended MEV value averaged across the train-window and test-window blends.
Uses the raw (untransformed) blended MEVs -- correlating a rate against a
growth rate would be a different, also-valid question this doesn't answer.

TRANSFORMED-SERIES ADF PASS (added 2026-08-30)
---------------------------------------------------------------------------
merge_mevs.TRANSFORMATIONS was chosen using this exact check: does the
diff/pct_change series actually reject the unit-root null where the raw
level didn't? adf_stationarity_results_transformed.csv reruns ADF on each
series after applying merge_mevs.TRANSFORMATIONS, so that choice is
verifiable here rather than asserted.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.stattools import adfuller

from merge_mevs import (
    FRED_SERIES,
    TRANSFORMATIONS,
    YAHOO_TICKERS,
    _FREQ_TABLE_DIR,
    _weighted_window_mevs,
    build_monthly_mev_table,
    build_raw_monthly_mev_table,
)

_SCRIPT_DIR = Path(__file__).resolve().parent
_DYNAMIC_DATA_DIR = _SCRIPT_DIR / "dynamic" / "data"
_OUT_DIR = _SCRIPT_DIR / "results" / "eda_mev"
_PLOTS_DIR = _OUT_DIR / "plots"

MEV_SERIES = FRED_SERIES + list(YAHOO_TICKERS.values())


def ensure_dirs():
    _PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def _adf_table(mev_table):
    rows = []
    for col in mev_table.columns:
        s = mev_table[col].dropna()
        stat, pval = adfuller(s, result_object=False)[:2]
        rows.append({
            "series": col,
            "adf_statistic": stat,
            "p_value": pval,
            "stationary_at_5pct": bool(pval < 0.05),
        })
    return pd.DataFrame(rows)


def univariate(mev_raw, mev_transformed):
    for col in mev_raw.columns:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(mev_raw.index.to_timestamp(), mev_raw[col])
        ax.set_title(f"{col}, monthly (raw level), 2007-2017")
        ax.set_xlabel("Date")
        ax.set_ylabel(col)
        fig.tight_layout()
        fig.savefig(_PLOTS_DIR / f"timeseries_{col}.png", dpi=150)
        plt.close(fig)

    stats_rows = []
    for col in mev_raw.columns:
        s = mev_raw[col].dropna()
        stats_rows.append({"series": col, "mean": s.mean(), "std": s.std(), "skew": s.skew()})
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(_OUT_DIR / "summary_stats_mevs.csv", index=False)

    adf_raw_df = _adf_table(mev_raw)
    adf_raw_df.to_csv(_OUT_DIR / "adf_stationarity_results.csv", index=False)

    adf_transformed_df = _adf_table(mev_transformed)
    adf_transformed_df["transform"] = adf_transformed_df["series"].map(TRANSFORMATIONS)
    adf_transformed_df.to_csv(_OUT_DIR / "adf_stationarity_results_transformed.csv", index=False)

    miss_rows = []
    for col in mev_raw.columns:
        mask = mev_raw[col].isna()
        miss_rows.append({
            "series": col,
            "n_missing_months": int(mask.sum()),
            "missing_month_list": ";".join(str(p) for p in mev_raw.index[mask]),
        })
    miss_df = pd.DataFrame(miss_rows)
    miss_df.to_csv(_OUT_DIR / "missingness_summary.csv", index=False)

    return stats_df, adf_raw_df, adf_transformed_df, miss_df


def multivariate(mev_raw):
    corr = mev_raw.corr()  # pairwise-complete
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax)
    ax.set_title("MEV correlation heatmap (raw levels)")
    fig.tight_layout()
    fig.savefig(_PLOTS_DIR / "correlation_heatmap_mevs.png", dpi=150)
    plt.close(fig)

    complete = mev_raw.dropna()
    X = add_constant(complete)
    vif_rows = []
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        vif_rows.append({"series": col, "vif": variance_inflation_factor(X.values, i)})
    vif_df = pd.DataFrame(vif_rows)
    vif_df.to_csv(_OUT_DIR / "vif_mev_block.csv", index=False)

    return corr, vif_df


def int_rate_correlation(train_window_mevs, test_window_mevs):
    rows = []
    for window_idx in range(35):
        train_ir = pd.read_csv(_DYNAMIC_DATA_DIR / f"train_{window_idx}.csv", usecols=["int_rate"])["int_rate"]
        test_ir = pd.read_csv(_DYNAMIC_DATA_DIR / f"test_{window_idx}.csv", usecols=["int_rate"])["int_rate"]
        mean_int_rate = pd.concat([train_ir, test_ir]).mean()

        blended = (train_window_mevs.loc[window_idx] + test_window_mevs.loc[window_idx]) / 2
        row = {"window": window_idx, "int_rate": mean_int_rate}
        row.update(blended.to_dict())
        rows.append(row)

    window_df = pd.DataFrame(rows).set_index("window")

    corr_rows = []
    for col in MEV_SERIES:
        corr_rows.append({"series": col, "correlation": window_df[col].corr(window_df["int_rate"])})
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(_OUT_DIR / "int_rate_mev_correlation.csv", index=False)
    return corr_df, window_df


def window_level(train_window_mevs, test_window_mevs):
    train_freq = pd.read_csv(_FREQ_TABLE_DIR / "train_issue_d_window_freq.csv")
    test_freq = pd.read_csv(_FREQ_TABLE_DIR / "test_issue_d_window_freq.csv")

    print("train_issue_d_window_freq.csv columns:", train_freq.columns.tolist())
    print("test_issue_d_window_freq.csv columns:", test_freq.columns.tolist())

    train_window_cols = [c for c in train_freq.columns if c.startswith("window_")]
    test_window_cols = [c for c in test_freq.columns if c.startswith("window_")]
    assert train_window_cols == test_window_cols, "train/test window_N column sets differ"
    assert {"issue_d_month", "issue_d_year"}.issubset(train_freq.columns)
    assert {"issue_d_month", "issue_d_year"}.issubset(test_freq.columns)
    print(
        f"Confirmed: {len(train_window_cols)} window_N columns present in both files, "
        "matching _weighted_window_mevs()'s assumed schema "
        "(issue_d_month, issue_d_year, window_0..window_34)."
    )

    months_rows = []
    for wc in train_window_cols:
        window_idx = int(wc.split("_")[1])
        months_rows.append({
            "window": window_idx,
            "n_months_train": int(train_freq[wc].dropna().shape[0]),
            "n_months_test": int(test_freq[wc].dropna().shape[0]),
        })
    months_df = pd.DataFrame(months_rows).sort_values("window")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(months_df["window"], months_df["n_months_train"], marker="o", label="train window")
    ax.plot(months_df["window"], months_df["n_months_test"], marker="s", label="test window")
    ax.set_xlabel("Window index")
    ax.set_ylabel("Distinct calendar months contributing")
    ax.set_title("Months contributing per window (train vs test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(_PLOTS_DIR / "months_per_window.png", dpi=150)
    plt.close(fig)

    for col in MEV_SERIES:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(train_window_mevs.index, train_window_mevs[col], marker="o", label="train window blend")
        ax.plot(test_window_mevs.index, test_window_mevs[col], marker="s", label="test window blend")
        ax.set_xlabel("Window index")
        ax.set_ylabel(col)
        ax.set_title(f"Blended per-window {col} (1-month lag, raw level)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(_PLOTS_DIR / f"window_blended_{col}.png", dpi=150)
        plt.close(fig)

    return months_df


def main():
    ensure_dirs()

    print("Building raw monthly MEV table (FRED + Yahoo fetch)...")
    mev_raw = build_raw_monthly_mev_table()
    print(f"MEV monthly table: {mev_raw.shape[0]} months x {mev_raw.shape[1]} series")
    print("Columns:", mev_raw.columns.tolist())

    mev_transformed = build_monthly_mev_table()

    univariate(mev_raw, mev_transformed)
    multivariate(mev_raw)

    # Window-level blending uses raw levels -- see int_rate_correlation()
    # docstring for why raw (not transformed) is the right choice here.
    train_window_mevs = _weighted_window_mevs(_FREQ_TABLE_DIR / "train_issue_d_window_freq.csv", mev_raw)
    test_window_mevs = _weighted_window_mevs(_FREQ_TABLE_DIR / "test_issue_d_window_freq.csv", mev_raw)

    int_rate_correlation(train_window_mevs, test_window_mevs)
    window_level(train_window_mevs, test_window_mevs)

    print(f"\nDone. All EDA outputs written to {_OUT_DIR}")


if __name__ == "__main__":
    main()
