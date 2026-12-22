# Aggregate the XGBoost / LightGBM replication runs (CONTEXT.md Section 16, Part 3).
#
# For each run folder under results/ and each (design, sampler) block of 35 windows:
#   - concatenate predictions/{row}_test_predictions.csv in window order (173,500 loans expected)
#   - concatenated AUROC on the probabilities (CONTEXT.md 3.1, the number comparable to Mizzi's tables)
#   - confusion matrix at threshold 0.5 (same >= rule as the scripts), accuracy, precision, recall, F1
#   - per-window AUROC: mean, median, IQR; flags for window 34 and windows with < 100 defaults
# Writes results/boosting_replication_summary.csv (one row per model x design x sampler) and
# results/boosting_replication_per_window.csv (one row per window), and prints the comparison with the
# Mizzi Table 4.15 / 4.18 targets (CONTEXT.md 16.7). Static runs have no concatenated target; their
# per-window AUROCs are printed for comparison with Appendix B.3 (XGB) / B.4 (LGBM).
#
# Read-only on the run folders. Usage (from XGBoost_LGBM_classification_scripts, env active):
#   python aggregate_boosting_results.py
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(SCRIPT_DIR, 'results')

# run folder -> model name; the design (static/dynamic) is read from each row's train set name
RUNS = {'lgbm_dynamic': 'LightGBM', 'lgbm_static': 'LightGBM', 'xgb': 'XGBoost'}

SAMPLERS = ['NA', 'RU', 'SM', 'SM_BL_1', 'SM_BL_2', 'RO']
N_WINDOWS = 35
N_TEST_LOANS = 173500
THRESHOLD = 0.5            # prediction_threshold in every replication row (checked below)
TOLERANCE = 0.005          # same as CONTEXT.md Section 12
MIN_DEFAULTS = 100         # flag windows with fewer test defaults than this

# Mizzi Table 4.15 (XGBoost) and Table 4.18 (LightGBM), dynamic design: AUROC, TP, FP, TN, FN (CONTEXT.md 16.7)
TARGETS = {
    ('XGBoost', 'NA'):       (0.73, 7842, 6283, 126201, 33174),
    ('XGBoost', 'RU'):       (0.72, 28611, 49483, 83001, 12405),
    ('XGBoost', 'SM'):       (0.73, 10325, 9362, 123122, 30691),
    ('XGBoost', 'SM_BL_1'):  (0.73, 10252, 9450, 123034, 30764),
    ('XGBoost', 'SM_BL_2'):  (0.72, 9749, 8704, 123780, 31267),
    ('XGBoost', 'RO'):       (0.72, 26873, 43842, 88642, 14143),
    ('LightGBM', 'NA'):      (0.73, 8293, 6739, 125745, 32723),
    ('LightGBM', 'RU'):      (0.72, 28568, 49742, 82742, 12448),
    ('LightGBM', 'SM'):      (0.73, 9765, 8669, 123815, 31251),
    ('LightGBM', 'SM_BL_1'): (0.73, 9672, 8630, 123854, 31344),
    ('LightGBM', 'SM_BL_2'): (0.73, 9274, 7988, 124496, 31742),
    ('LightGBM', 'RO'):      (0.72, 26917, 43653, 88831, 14099),
}


def load_row_map(run):
    """Map every row that has test predictions to (design, sampler, window) using the run's copied hyperparameter file."""
    hp = pd.read_csv(os.path.join(RESULTS, run, 'hyperparameters', 'hyperparameters.csv'), keep_default_na=False)
    pred_dir = os.path.join(RESULTS, run, 'predictions')
    rows = []
    for row in range(len(hp)):
        f = os.path.join(pred_dir, f'{row}_test_predictions.csv')
        if not os.path.isfile(f):
            continue
        r = hp.loc[row]
        if float(r['prediction_threshold']) != THRESHOLD:
            sys.exit(f'{run} row {row}: prediction_threshold {r["prediction_threshold"]} is not {THRESHOLD}')
        # dynamic rows train on train_k; static rows train on the single 20,240-loan static sample
        design = 'dynamic' if str(r['train_set_name']).startswith('train_') else 'static'
        sampler = str(r['sampling_technique']).strip() or 'NA'   # NA is stored as an empty cell
        window = int(str(r['test_set_name']).split('_')[-1])
        rows.append({'row': row, 'design': design, 'sampler': sampler, 'window': window, 'file': f})
    return pd.DataFrame(rows)


def confusion(y, label):
    """TP, FP, TN, FN with default (loan_status = 1) as the positive class."""
    tp = int(((label == 1) & (y == 1)).sum())
    fp = int(((label == 1) & (y == 0)).sum())
    tn = int(((label == 0) & (y == 0)).sum())
    fn = int(((label == 0) & (y == 1)).sum())
    return tp, fp, tn, fn


summary, per_window = [], []
for run, model in RUNS.items():
    if not os.path.isdir(os.path.join(RESULTS, run)):
        print(f'WARNING: run folder {run} not found, skipped')
        continue
    row_map = load_row_map(run)
    for (design, sampler), blk in row_map.groupby(['design', 'sampler'], sort=False):
        blk = blk.sort_values('window')
        # each block must hold windows 0-34 exactly once
        if list(blk['window']) != list(range(N_WINDOWS)):
            sys.exit(f'{run} {design} {sampler}: windows are {list(blk["window"])}, expected 0-34')

        parts = []
        for _, b in blk.iterrows():
            p = pd.read_csv(b['file'])
            y, prob = p['loan_status_test'].astype(int), p['pred_prob_test']
            n_def = int(y.sum())
            per_window.append({'model': model, 'design': design, 'sampler': sampler, 'run': run,
                               'row': b['row'], 'window': b['window'], 'n_loans': len(p), 'n_defaults': n_def,
                               'auroc': roc_auc_score(y, prob),
                               'flag': ';'.join(f for f, c in [('window_34', b['window'] == 34),
                                                               (f'defaults_lt_{MIN_DEFAULTS}', n_def < MIN_DEFAULTS)] if c)})
            parts.append(p)
        cat = pd.concat(parts, ignore_index=True)   # window order
        if len(cat) != N_TEST_LOANS:
            sys.exit(f'{run} {design} {sampler}: {len(cat)} test loans, expected {N_TEST_LOANS}')

        y = cat['loan_status_test'].astype(int).to_numpy()
        prob = cat['pred_prob_test'].to_numpy()
        label = (prob >= THRESHOLD).astype(int)     # same rule as the scripts: 1 if prob >= threshold
        label_mismatch = int((label != cat['pred_label_test'].to_numpy()).sum())
        tp, fp, tn, fn = confusion(y, label)
        precision = tp / (tp + fp) if tp + fp else float('nan')
        recall = tp / (tp + fn) if tp + fn else float('nan')

        w = pd.DataFrame([r for r in per_window if r['run'] == run and r['design'] == design and r['sampler'] == sampler])
        q1, q3 = np.percentile(w['auroc'], [25, 75])
        rec = {'model': model, 'design': design, 'sampler': sampler, 'run': run,
               'rows': f'{blk["row"].min()}-{blk["row"].max()}', 'n_loans': len(cat), 'n_defaults': int(y.sum()),
               'auroc_concat': roc_auc_score(y, prob),
               'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn,
               'accuracy': (tp + tn) / len(cat), 'precision': precision, 'recall': recall,
               'f1': 2 * precision * recall / (precision + recall) if precision + recall else float('nan'),
               'label_mismatch_vs_script': label_mismatch,
               'window_auroc_mean': w['auroc'].mean(), 'window_auroc_median': w['auroc'].median(),
               'window_auroc_q1': q1, 'window_auroc_q3': q3, 'window_auroc_iqr': q3 - q1,
               'window_34_auroc': w.loc[w['window'] == 34, 'auroc'].iloc[0],
               'windows_lt_100_defaults': ','.join(str(x) for x in w.loc[w['n_defaults'] < MIN_DEFAULTS, 'window']) or 'none'}
        # concatenated targets exist only for the dynamic design (Tables 4.15 / 4.18)
        t = TARGETS.get((model, sampler)) if design == 'dynamic' else None
        if t:
            rec.update({'target_auroc': t[0], 'delta': rec['auroc_concat'] - t[0],
                        'within_tol': 'yes' if abs(rec['auroc_concat'] - t[0]) <= TOLERANCE else 'no',
                        'target_TP': t[1], 'target_FP': t[2], 'target_TN': t[3], 'target_FN': t[4]})
        summary.append(rec)

summary = pd.DataFrame(summary)
per_window = pd.DataFrame(per_window)
# order: model, design, sampler as in Mizzi's tables
summary['_s'] = summary['sampler'].map(SAMPLERS.index)
summary = summary.sort_values(['model', 'design', '_s'], ascending=[False, True, True]).drop(columns='_s')
summary.to_csv(os.path.join(RESULTS, 'boosting_replication_summary.csv'), index=False)
per_window.to_csv(os.path.join(RESULTS, 'boosting_replication_per_window.csv'), index=False)

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 40)

# 1) dynamic: comparison with Table 4.15 / 4.18
print('\n=== Dynamic design vs Mizzi Table 4.15 (XGBoost) / 4.18 (LightGBM), concatenated over 35 windows ===')
dyn = summary[summary['design'] == 'dynamic'].copy()
for c in ['TP', 'FP', 'TN', 'FN']:
    dyn[f'd{c}'] = dyn[c] - dyn[f'target_{c}']
print(dyn[['model', 'sampler', 'auroc_concat', 'target_auroc', 'delta', 'within_tol',
           'TP', 'FP', 'TN', 'FN', 'dTP', 'dFP', 'dTN', 'dFN']].to_string(index=False, float_format='%.4f'))

# 2) all blocks: metrics and per-window spread
print('\n=== All blocks: threshold-0.5 metrics and per-window AUROC ===')
print(summary[['model', 'design', 'sampler', 'auroc_concat', 'accuracy', 'precision', 'recall', 'f1',
               'window_auroc_mean', 'window_auroc_median', 'window_auroc_iqr', 'window_34_auroc',
               'windows_lt_100_defaults', 'label_mismatch_vs_script']].to_string(index=False, float_format='%.4f'))

# 3) static: per-window AUROCs (windows x samplers) for Appendix B.3 / B.4
for model, app in [('XGBoost', 'B.3'), ('LightGBM', 'B.4')]:
    s = per_window[(per_window['model'] == model) & (per_window['design'] == 'static')]
    if s.empty:
        continue
    wide = s.pivot(index='window', columns='sampler', values='auroc')[SAMPLERS]
    print(f'\n=== {model} static, per-window test AUROC (compare with Mizzi Appendix {app}) ===')
    print(wide.to_string(float_format='%.4f'))

print('\nWrote', os.path.join(RESULTS, 'boosting_replication_summary.csv'))
print('Wrote', os.path.join(RESULTS, 'boosting_replication_per_window.csv'))
