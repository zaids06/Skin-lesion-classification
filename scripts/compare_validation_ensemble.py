"""Validation-only ensemble of DenseNet121 (300px) and MSFE+CBAM (224px).

Run from E:\\skin_lesion_project:
    python scripts\\compare_validation_ensemble.py

Uses previously saved per-image validation softmax scores. NO training, NO test
images, NO checkpoint changes. The printed validation numbers are exploratory:
the same validation set was used to choose checkpoints and tune thresholds.
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DENSENET = ROOT / 'results_densenet121_300' / 'threshold_tuning' / 'validation_predictions.csv'
MSFE = ROOT / 'results_msfe_cbam_balanced' / 'threshold_tuning' / 'validation_predictions.csv'
OUTPUT_DIR = ROOT / 'results_ensemble_validation'
NAMES = ('Benign', 'Non-melanoma', 'Melanoma')
PROB_COLS = ('prob_benign', 'prob_nonmelanoma', 'prob_melanoma')


def load_checked(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing input: {path}. Run its threshold-tuning script first.')
    df = pd.read_csv(path)
    needed = {'image_id', 'true_label', *PROB_COLS}
    if not needed.issubset(df.columns):
        raise ValueError(f'{path}: missing columns {sorted(needed - set(df.columns))}')
    if df.image_id.isna().any() or df.image_id.duplicated().any():
        raise ValueError(f'{path}: invalid or duplicate image IDs')
    if df['true_label'].isna().any() or not df.true_label.isin([0, 1, 2]).all():
        raise ValueError(f'{path}: invalid labels')
    probs = df[list(PROB_COLS)].to_numpy(dtype=np.float64)
    if not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError(f'{path}: invalid softmax scores')
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError(f'{path}: probabilities do not sum to 1')
    return df


def score(labels, predictions):
    cm = confusion_matrix(labels, predictions, labels=[0, 1, 2])
    recalls = cm.diagonal() / cm.sum(axis=1)
    return {
        'accuracy': float(np.trace(cm) / cm.sum()),
        'bma': float(recalls.mean()),
        'benign_recall': float(recalls[0]),
        'nonmelanoma_recall': float(recalls[1]),
        'melanoma_recall': float(recalls[2]),
        'melanoma_as_benign': int(cm[2, 0]),
        'benign_as_melanoma': int(cm[0, 2]),
        'cm': cm,
    }


def decide(probs, nonmel_boost=1.0, mel_boost=1.0):
    return np.argmax(probs * np.array([1., nonmel_boost, mel_boost]), axis=1)


def show(title, result):
    print(f'\n{title}')
    print(f'Accuracy: {result["accuracy"]:.2%} | BMA: {result["bma"]:.2%} | '
          f'Melanoma recall: {result["melanoma_recall"]:.2%}')
    print(f'Melanoma -> Benign: {result["melanoma_as_benign"]} | '
          f'Benign -> Melanoma: {result["benign_as_melanoma"]}')
    print('Confusion matrix (actual rows, predicted columns):')
    print(result['cm'])


def main():
    dense = load_checked(DENSENET)
    msfe = load_checked(MSFE)
    if len(dense) != 1529 or len(msfe) != 1529:
        raise ValueError('Unexpected validation sample count. Do not combine different splits.')
    if set(dense.image_id) != set(msfe.image_id):
        raise ValueError('Image IDs differ across model validation outputs. STOP.')
    msfe = msfe.set_index('image_id').loc[dense.image_id].reset_index()
    if not np.array_equal(dense.true_label.to_numpy(), msfe.true_label.to_numpy()):
        raise ValueError('Class labels do not match after matching by image ID. STOP.')

    labels = dense.true_label.to_numpy(dtype=int)
    d = dense[list(PROB_COLS)].to_numpy(dtype=np.float64)
    m = msfe[list(PROB_COLS)].to_numpy(dtype=np.float64)
    print(f'Validated {len(labels)} matching image IDs and labels (validation ONLY).')
    print('No weights loaded. No training. No test predictions.')

    show('DENSENET — frozen BMA-favoring rule (NM=1.2, MEL=2.0)',
         score(labels, decide(d, 1.2, 2.0)))
    show('DENSENET — frozen accuracy-favoring rule (NM=1.2, MEL=1.4)',
         score(labels, decide(d, 1.2, 1.4)))
    show('MSFE+CBAM — frozen rule (NM=2.5, MEL=4.0)',
         score(labels, decide(m, 2.5, 4.0)))

    # One simple, predeclared ensemble: unweighted softmax mean.
    combined = 0.5 * d + 0.5 * m
    show('ENSEMBLE — equal-weight mean, no score boosts', score(labels, decide(combined)))
    show('ENSEMBLE — equal-weight mean, fixed boosts NM=1.2 MEL=1.4',
         score(labels, decide(combined, 1.2, 1.4)))

    # Exploratory low-dimensional sweep: all choices on this same validation split.
    # This may overfit, so do not claim the optimum as independent performance.
    choices = []
    for w in (0.25, 0.50, 0.75):  # DenseNet contribution; MSFE contributes 1-w
        merged = w * d + (1.0-w) * m
        for nm_boost in (1.0, 1.2, 1.4, 1.7, 2.0):
            for mel_boost in (1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0):
                r = score(labels, decide(merged, nm_boost, mel_boost))
                choices.append({'densenet_weight': w, 'msfe_weight': 1.0-w,
                                'nonmelanoma_boost': nm_boost,
                                'melanoma_boost': mel_boost, **r})
    best = max(choices, key=lambda x: (x['bma'], x['accuracy']))
    show('EXPLORATORY ENSEMBLE — best validation BMA (NOT independent)', best)
    print('DenseNet weight:', best['densenet_weight'], '| MSFE weight:', best['msfe_weight'])
    print('Non-melanoma boost:', best['nonmelanoma_boost'],
          '| Melanoma boost:', best['melanoma_boost'])

    if OUTPUT_DIR.exists():
        raise FileExistsError(f'Results already exist: {OUTPUT_DIR}. Preserving previous output.')
    OUTPUT_DIR.mkdir(parents=True)
    pd.DataFrame([{k: v for k, v in x.items() if k != 'cm'} for x in choices])\
      .sort_values(['bma', 'accuracy'], ascending=False)\
      .to_csv(OUTPUT_DIR / 'ensemble_grid.csv', index=False)
    np.savetxt(OUTPUT_DIR / 'best_val_confusion_matrix.csv', best['cm'],
               fmt='%d', delimiter=',')
    with (OUTPUT_DIR / 'best_val_rule.json').open('w', encoding='utf-8') as f:
        json.dump({k: v for k, v in best.items() if k != 'cm'}, f, indent=2)
    print(f'\nOutputs saved: {OUTPUT_DIR}')
    print('Validation-only model selection may overfit. Keep test untouched until final selection.')


if __name__ == '__main__':
    main()
