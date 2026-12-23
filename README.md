# Macroeconomic variables in P2P loan default prediction (LendingClub, 2007–2016)

The dissertation replicates **Mizzi (2022)**, who replicated and extended **Ferreira et al. (2017)**.
It then asks whether macroeconomic variables (MEVs) improve default prediction on LendingClub loans.

---

## Where to start

| If you want to... | Go to |
|---|---|
| Research questions and hypotheses | [`dissertation/design/research_design.tex`](dissertation/design/research_design.tex) |
| Code and results behind a thesis table | [Research questions, code and results](#research-questions-code-and-results) |
| Environment setup | [Setup](#setup) |
| Rerun an experiment | [How to reproduce](#how-to-reproduce) |

---

## Research questions, code and results

The primary metric is **AUROC on the concatenated predictions of all test windows** (not a per-window average), as in Mizzi (2022).

| RQ | Question | Outcome | Main code | Main results |
|---|---|---|---|---|
| **RQ1** | Can Mizzi's results be reproduced, and do class-imbalance handling and tuning improve his neural network? | H1.1 replication; H1.2 not supported; H1.3 supported (RU, RO, BL-SMOTE 2) | `dynamic_and_static/LR_RF_classification_scripts/classification_scripts/run_experiment.py` (LR, RF); `dynamic_and_static/XGBoost_LGBM_classification_scripts/` (XGBoost, LightGBM); `dynamic_and_static/ANN_classification_scripts/mlp_extension/` (MLP, Steps 1–2); `experiments/auroc_tests/h1_h3_auroc_tests.py` (tests) | `.../classification_scripts/{static,dynamic}/results/auroc_summary.csv`; `.../mlp_extension/mlp_experiments_gpu2026/summary/` (MLP metrics and selected hyperparameters); `results/experiments/auroc_tests/` |
| **RQ2** | What in the data limits out-of-time evaluation, and what does that mean for MEVs? | H2.1 supported; H2.2 partially supported (74% of observed charge-offs within 24 months, but only 22% within 12); H2.3 at most weak support | `eda/run_eda.py`; `experiments/Short term analysis/`; `experiments/resolved_holdout/part1_composition.py` | `results/eda/` (start with `EDA_SUMMARY.md`); `results/experiments/short_term_analysis/`; `results/experiments/resolved_holdout/rq2_composition/` |
| **RQ3** | Do national and state MEVs improve Mizzi's dynamic design as it stands? | H3.1 LR only, by the rule; H3.2 and H3.3 not supported | `run_experiment.py` (LR, RF with MEV inputs); `mlp_extension/run_step3_national_mev_pub.py`, `run_step4a_state_mev_pub.py`, `run_step4a_state_mev_placebo_pub.py`; `experiments/state_calibration/` (H3.3) | `results/experiments/auroc_tests/`; `results/experiments/h3_3_state_calibration/` |
| **RQ4** | Do MEVs improve prediction in a fully resolved temporal holdout? | H4.1, H4.2 not supported; H4.3 supported by the rule for LightGBM but not robust to the computing environment, not supported for the other models | `experiments/resolved_holdout/` (`run.py`, `models.py`, `evaluate.py`); `experiments/auroc_tests/h4_3_tests.py` | `results/experiments/resolved_holdout/20261219T184438Z_ab2234a_lgbmfix_combined/rq4/` and `h4_3/` |
| **RQ5** | Does the value of MEVs depend on when the default happens? | H5.1, H5.2 not supported | `experiments/resolved_holdout/` (target `early12`) | `.../20261219T184438Z_ab2234a_lgbmfix_combined/rq5/` |

**Reported RQ4/RQ5 results** are in `results/experiments/resolved_holdout/20261219T184438Z_ab2234a_lgbmfix_combined/`.
It takes LightGBM from the corrected refit `..._lgbmfix` (early stopping on AUROC only; see `NOTE.md` there) and the
other models from run `20261209T094002Z_5b50f98`. Earlier run folders are kept as a record and are not reported.

**Reported MLP extension results (RQ1, RQ3)** are the runs tagged `gpu2026`, in
`dynamic_and_static/ANN_classification_scripts/mlp_extension/mlp_experiments_gpu2026/summary/`. The JSON files in `mlp_experiments/`
next to it come from earlier runs with other hyperparameters. They are historical and are not reported.

---

## Repository map

Only the folders needed to follow the thesis are listed.

```
dissertation/
  design/research_design.tex     research questions, hypotheses and test rules
  data/national_mev/, state_mev/ frozen FRED/Yahoo MEV caches used in the thesis
  scripts/                       data reconstruction and MEV table builders
dynamic_and_static/              replication of Mizzi (2022) and the RQ1/RQ3 extensions
  data_preparation/              70/30 split and the 35 train/test windows
  LR_RF_classification_scripts/classification_scripts/   LR and RF (run_experiment.py, config.py)
  XGBoost_LGBM_classification_scripts/                   XGBoost and LightGBM (Optuna)
  ANN_classification_scripts/mlp_extension/              MLP pipeline, Steps 1-4
eda/                             exploratory data analysis (RQ2)
experiments/
  common/                        shared loading, MEV merge, metrics, bootstrap, manifests
  resolved_holdout/              RQ4 and RQ5
  auroc_tests/                   hypothesis tests for H1, H3.1, H3.2 and H4.3
  state_calibration/             H3.3
  Short term analysis/           time to charge-off (RQ2)
  tests/                         unit and leakage tests (python experiments/tests/run_all.py)
results/                         tracked summary outputs (tables, figures, manifests)
export_results_to_thesis.py      writes the thesis tables and figures from results/
```

**Kept for reference (Mizzi's original code)**

- `dynamic_and_static/LR_RF_classification_scripts/archive/`: Mizzi's original per-configuration scripts, replaced by `run_experiment.py`. Kept for reference.
- `data_segmentation/`, `mdp/`, `decision_tree_analysis/`: Mizzi's original files, kept for reference.
- `dynamic_and_static/ANN_classification_scripts/p2p-mlp-handoff/`: Mizzi's original MLP script (`src/train_mlp.py`), which `mlp_extension/` is built on, and the window data and replication outputs for RQ1 (Mizzi's Table 4.12).

---

## Data

The loan data is **not in this repository** because of its size and because it is not the author's to redistribute.
Small, derived tables and the MEV data are tracked; everything below has to be downloaded. 
The one loan-level file is `results/experiments/short_term_analysis/03_chargeoff_date/chargeoff_dates.csv`, a derived table with the IDs and dates of the 117,324 charged-off loans.

### Sources

| Source | What it provides | Used by |
|---|---|---|
| Mizzi's archive: <https://drive.google.com/drive/folders/1M48FHicLG-8Ie4Y9z8QWbATjjAv8Rj2S> | Pre-processed data and scripts of Mizzi (2022): the sorted 70/30 split and the 35 train/test windows | RQ1 and RQ3 (LR, RF, XGBoost, LightGBM, MLP on the 35 windows) |
| Ferreira et al.'s repository: <https://github.com/jpbarddal/resampling-p2p-lending>, `data_preparation/dataset_subparts.zip` and `.z01`–`.z08` | LendingClub loan files: `p2p_lendingclub_clean.csv` (578,331 finished loans, matching Mizzi's total) and the raw `LoanStats` files | Rebuilding the data with `id` and `issue_d` (RQ2–RQ5) |
| FRED and Yahoo Finance | National and state MEVs | Already frozen in `dissertation/data/national_mev/` and `dissertation/data/state_mev/`; no download needed |

### Rebuilding the data with `id` and `issue_d`

Mizzi's window files do not contain `id` or `issue_d` (issue date) as they were removed during preprocessing, so MEVs cannot be joined to loans by issue month.
The data is therefore rebuilt from Ferreira et al.'s archive:

1. Download `dataset_subparts.zip` and `dataset_subparts.z01` to `.z08` into `dissertation/data/mev_issue_d_recovery/raw/`.
2. Extract the split archive (for example with 7-Zip, opening `dataset_subparts.zip`) into `dissertation/data/mev_issue_d_recovery/raw/extracted/`. This step was done by hand; there is no script for it.
3. Copy `LoanStats3d_securev1.csv` (2015) from the archive to `experiments/Short term analysis/data/raw/`.
4. Run the scripts in `dissertation/scripts/mev_issue_d_recovery/` in order:

| Script | What it does |
|---|---|
| `02_rebuild_filtered_dataset.py` | Repeats Ferreira et al.'s preparation of `p2p_lendingclub_clean.csv`, keeping `id` and `issue_d` |
| `03_sort_and_split_70_30.py` | Sorts by `issue_d` then `id` and makes the 70/30 split |
| `04_rebuild_windows.py` | Rebuilds the 35 train/test windows |
| `05_validate_against_existing.py` | Checks that the rebuilt windows, without `id` and `issue_d`, are identical to Mizzi's files |
| `06_merge_mevs_per_loan.py` | Joins the MEVs to each loan by issue month |

The MEV inputs for RQ3 and the resolved holdout for RQ4 and RQ5 are built from this rebuilt data
(see the docstrings in `dissertation/scripts/` and `experiments/resolved_holdout/`).
`MANIFEST.json` files in the result folders record checksums of the input files, so a rebuilt copy can be checked.

Large outputs (predictions, fitted models, data windows) are excluded by `.gitignore`. Small tables, figures and
`MANIFEST.json` files are tracked.

---

## Setup

Python 3.11 with the conda environment in `environment.yml`:

```
conda env create -f environment.yml
conda activate p2p-dissertation
```

- TensorFlow is installed with pip, because conda has no Windows package for TF ≥ 2.11.
- The VM runs used Linux. Each run records its exact Python and package versions, git commit, seeds and input hashes
  in `run_info.json` and `MANIFEST.json` in its run folder.
- `requirements.txt` covers only the original MLP script; use `environment.yml`.

Run scripts from the repository root unless a script's docstring says otherwise. On Windows, pause OneDrive during
runs and git operations to avoid file-lock errors.

---

## How to reproduce

Each script's docstring gives its full options. The main steps are:

```
# Tests (some need the data folders)
python experiments/tests/run_all.py

# RQ2: exploratory data analysis
python eda/run_eda.py

# RQ1/RQ3: LR and RF on the 35 windows, MLP Steps 1-4 (see the docstrings)
python dynamic_and_static/ANN_classification_scripts/mlp_extension/run_step1_sampling.py --tag gpu2026

# RQ4/RQ5: resolved temporal holdout
python experiments/resolved_holdout/run.py --stage prep
python experiments/resolved_holdout/run.py --stage fit --grid full --confirm-full
python experiments/resolved_holdout/run.py --stage finalize

# Hypothesis tests
python experiments/auroc_tests/h1_h3_auroc_tests.py
python experiments/state_calibration/h3_3_calibration_by_state_group.py
python experiments/auroc_tests/h4_3_tests.py --run 20261219T184438Z_ab2234a_lgbmfix_combined

# Thesis tables and figures
python export_results_to_thesis.py --dry-run
```

The full grids took several days on 16-vCPU Google Cloud VMs:

- **RQ3, LR and RF (36 runs):** `run_experiment.py "<classifier>" <sampler> --mode dynamic --use-mev --mev-variant <variant> --n-jobs 16`,
  with variants `data_mev_per_loan_pub` (H3.1), `data_state_mev_pub` (H3.2) and `data_state_mev_placebo_pub` (placebo).
- **MLP (32 runs):** `mlp_extension/run_gpu2026_loop.py`, with TensorFlow 2.21.0 (`requirements-mlp-vm.txt`), not the 2.13.0 of `environment.yml`.
- **RQ4 and RQ5 (150 fits):** `run_resolved_nosmote.sh`. LightGBM was refitted afterwards (see `NOTE.md` in the `..._lgbmfix` folder).

### Known reproducibility limits

- Seeds are fixed (935) wherever the libraries allow.
- Mizzi's logistic regression is unseeded.
- LightGBM results depend on whether numpy uses AVX-512. The reported refit used AVX-512 off; the sensitivity run with it on is in `..._lgbmfix/sensitivity_avx512_on/`.
- Logistic regression results depend slightly on the number of threads. The RQ3 runs used 16 (`--n-jobs 16`, no thread variables set).

---

## References

- Ferreira, L. E. B., Barddal, J. P., Gomes, H. M., & Enembreck, F. (2017). Improving Credit Risk Prediction in Online Peer-to-Peer (P2P) Lending Using Imbalanced Learning Techniques. Proc. IEEE 29th ICTAI, pp. 175–181. doi: 10.1109/ICTAI.2017.00037
- Mizzi, B. (2022). P2P Loan Repayment Prediction with Imbalanced Training Sets. M.Sc. dissertation, University of Malta.
