# P2P Loan Default Prediction — MLP (2-layer, EarlyStopping)

Multilayer Perceptron for P2P loan default prediction on the Lending Club dataset,
part of a larger dissertation replicating and extending Bernard Mizzi (2022) /
Ferreira et al. (2017).

## 1. Setup

```bash
# create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# install dependencies
pip install -r requirements.txt
```

TensorFlow will automatically use an available GPU if one is visible to it —
no code changes needed. The script prints and logs the detected TensorFlow
version and GPU devices as its first action, so you can confirm GPU usage
immediately from the console or the log file in `mlp/logs/`.

## 2. Folder structure

Before running, the repo must look like this (folders in **bold** are not
included in this handoff and need to be added — see Section 3):

```
p2p-mlp-handoff/
├── requirements.txt
├── README.md
├── src/
│   └── train_mlp.py
├── data/                                
│   ├── <train files>.csv
│   ├── <validation files>.csv
│   └── <test files>.csv
└── mlp/
    └── hyperparameters_and_final_results/
        └── hyperparameters.csv           
```

The script creates all other `mlp/...` output subfolders (logs, checkpoints,
predictions, confusion matrices, plots, metrics) automatically at runtime —
nothing else needs to be pre-created.

## 3. Running

From the repo root, with the virtual environment active:

```bash
python src/train_mlp.py
```

The script reads `hyperparameters.csv` and trains a model for every row
where the `run` column is `True`, marking each row `False` once it finishes.
This means:
- You can leave some rows `False` to skip them.
- If a run is interrupted partway, un-run rows will still show `True` and
  will be picked up on the next execution (already-completed rows won't be
  retrained).

## 4. Where to look for results

All outputs are written under `mlp/`, organised per model index (matching
the row number in `hyperparameters.csv`):

- `mlp/logs/` — full run log (timestamped)
- `mlp/epoch_metric_results/model_<n>_metrics.csv` — per-epoch train/val/test metrics
- `mlp/epoch_mlp_models/model_<n>/` — per-epoch model checkpoints (`.keras` format)
- `mlp/final_test_results/model_<n>_results.csv` — final test-set metrics
- `mlp/final_test_predictions/model_<n>_final_predictions.csv` — final predictions
- `mlp/hyperparameters_and_final_results/hyperparameters.csv` — updated in place with all results per row

## 5. Notes on the fixes applied to this script

The original script was written against an older Keras/pandas API. The
following fixes were applied so it runs on current TensorFlow/Keras and
pandas — see the header comment in `src/train_mlp.py` for the full list.
The most relevant one for a different environment: `ModelCheckpoint` now
saves in the native `.keras` format rather than `.hdf5`, which is required
by Keras 3 (bundled with TensorFlow 2.16+, and available as an option from
2.13+).