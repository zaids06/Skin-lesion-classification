"""Tune *validation-only* decision thresholds for balanced MSFE+CBAM.

Usage (from E:\\skin_lesion_project):
    python scripts\\tune_msfe_thresholds.py

This script does NOT train or modify model weights. It DOES NOT load test images
or compute test performance. It checks the split IDs solely for overlap.

Boosts multiply softmax class scores before argmax; this is a decision-rule
experiment (not an estimated change in probabilities or model quality).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from torchvision import transforms

from src.dataset import SkinDataset
from src.model_msfe_cbam import EfficientNetB4MSFECBAM

VAL_PATH = ROOT / 'results_msfe_cbam_balanced' / 'val_split.csv'
TRAIN_PATH = ROOT / 'results_cbam_clean' / 'train_split.csv'
TEST_PATH = ROOT / 'results_cbam_clean' / 'test_split.csv'
CHECKPOINT = ROOT / 'models' / 'msfe_cbam_balanced_best.pth'
IMAGE_DIR = ROOT / 'data' / 'raw' / 'images'
OUTPUT_DIR = ROOT / 'results_msfe_cbam_balanced' / 'threshold_tuning'
CLASS_NAMES = ['Benign', 'Non-melanoma', 'Melanoma']
BATCH_SIZE = 4

# Coarse, predefined sweep prevents an arbitrarily large validation search.
NONMEL_BOOSTS = [1.0, 1.2, 1.4, 1.7, 2.0, 2.5]
MEL_BOOSTS = [1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0, 4.0]
EXPECTED_BASELINE_CM = np.array([
    [1137, 31, 49],
    [34, 115, 7],
    [86, 11, 59],
], dtype=np.int64)


def check_splits(val_df):
    for p in (TRAIN_PATH, TEST_PATH):
        if not p.is_file():
            raise FileNotFoundError(f'Expected split for leakage check not found: {p}')
    train_ids = set(pd.read_csv(TRAIN_PATH)['lesion_id'].dropna())
    val_ids = set(val_df['lesion_id'].dropna())
    test_ids = set(pd.read_csv(TEST_PATH)['lesion_id'].dropna())
    if len(val_ids) == 0 or val_df['lesion_id'].isna().any():
        raise ValueError('Validation split has missing lesion IDs')
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError('Lesion overlap detected across splits; stop and investigate')
    print('Lesion IDs verified: train / validation / test do not overlap.')
    print('The test split is checked for IDs ONLY; test images are not evaluated.\n')


def evaluate_predictions(labels, predictions):
    cm = confusion_matrix(labels, predictions, labels=[0, 1, 2])
    recalls = np.diag(cm) / np.maximum(1, cm.sum(axis=1))
    return {
        'accuracy': float(np.trace(cm) / cm.sum()),
        'bma': float(recalls.mean()),
        'benign_recall': float(recalls[0]),
        'nonmelanoma_recall': float(recalls[1]),
        'melanoma_recall': float(recalls[2]),
        'melanoma_as_benign': int(cm[2, 0]),
        'melanoma_as_nonmelanoma': int(cm[2, 1]),
        'melanoma_correct': int(cm[2, 2]),
        'cm': cm,
    }


def boosted_preds(probs, nm_boost, mel_boost):
    boost = np.array([1.0, nm_boost, mel_boost], dtype=np.float64)
    return np.argmax(probs * boost, axis=1)


def main():
    for path in (VAL_PATH, CHECKPOINT):
        if not path.is_file():
            raise FileNotFoundError(f'Missing required input: {path}')
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f'Dataset images missing: {IMAGE_DIR}')

    val_df = pd.read_csv(VAL_PATH)
    check_splits(val_df)

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    loader = DataLoader(
        SkinDataset(val_df, str(IMAGE_DIR), tfm),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device} | Validation images: {len(val_df)}')
    print(f'Checkpoint: {CHECKPOINT.name}')
    print('Loading saved model; no training and no checkpoint overwriting...')
    # The full checkpoint restores all trained model parameters. No project
    # checkpoint is loaded as a second initializer.
    model = EfficientNetB4MSFECBAM(cbam_checkpoint=None)
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    all_labels, all_probs = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device).float())  # deterministic FP32
            if not torch.isfinite(logits).all():
                raise RuntimeError('Non-finite model logits detected')
            probs = torch.softmax(logits.float(), dim=1)
            all_probs.append(probs.cpu().numpy())
            all_labels.extend(labels.tolist())

    labels = np.asarray(all_labels, dtype=int)
    probs = np.concatenate(all_probs, axis=0)
    if probs.shape != (len(val_df), 3):
        raise RuntimeError(f'Unexpected model output shape: {probs.shape}')

    baseline_preds = np.argmax(probs, axis=1)
    baseline = evaluate_predictions(labels, baseline_preds)
    print('\nORIGINAL CHECKPOINT — no threshold adjustment')
    print(f'Accuracy: {baseline["accuracy"]:.2%} | BMA: {baseline["bma"]:.2%} | '
          f'Melanoma recall: {baseline["melanoma_recall"]:.2%}')
    print('Confusion matrix:')
    print(baseline['cm'])

    # Sanity check ensures we're tuning the very model/split the user reported.
    if not np.array_equal(baseline['cm'], EXPECTED_BASELINE_CM):
        raise RuntimeError(
            '\nSTOP: checkpoint predictions do NOT match the existing validated '
            'confusion matrix. Check the weights, dataset split, model code, and '
            'preprocessing before tuning. No thresholds were selected.\n'
            f'Expected:\n{EXPECTED_BASELINE_CM}\nObserved:\n{baseline["cm"]}'
        )
    print('Sanity check PASSED: confusion matrix matches the prior experiment.\n')

    candidates = []
    for nm_boost in NONMEL_BOOSTS:
        for mel_boost in MEL_BOOSTS:
            pred = boosted_preds(probs, nm_boost, mel_boost)
            result = evaluate_predictions(labels, pred)
            row = {'nonmelanoma_boost': nm_boost, 'melanoma_boost': mel_boost,
                   **{k: v for k, v in result.items() if k != 'cm'},
                   'cm': result['cm']}
            candidates.append(row)

    # Goal: class-balanced performance, with melanoma recall as first tie-break.
    chosen = max(candidates, key=lambda r: (r['bma'], r['melanoma_recall'], r['accuracy']))

    # Alternative: emphasize melanoma but accept no more than 3 percentage points
    # overall accuracy decline, and do not lose balanced accuracy.
    acceptable = [r for r in candidates
                  if r['accuracy'] >= baseline['accuracy'] - 0.03
                  and r['bma'] >= baseline['bma'] - 1e-12]
    alternative = max(acceptable, key=lambda r: (r['melanoma_recall'], r['bma'], r['accuracy'])) if acceptable else chosen

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: v for k, v in r.items() if k != 'cm'} for r in candidates])\
        .sort_values(['bma', 'melanoma_recall', 'accuracy'], ascending=False)\
        .to_csv(OUTPUT_DIR / 'threshold_grid.csv', index=False)

    def write_choice(label, row):
        print(f'\n{label}')
        print(f'Non-melanoma boost: {row["nonmelanoma_boost"]:.2f} | '
              f'Melanoma boost: {row["melanoma_boost"]:.2f}')
        print(f'Accuracy: {row["accuracy"]:.2%} | BMA: {row["bma"]:.2%} | '
              f'Melanoma recall: {row["melanoma_recall"]:.2%}')
        print(f'Melanoma -> Benign mistakes: {row["melanoma_as_benign"]}')
        print('Confusion matrix:')
        print(row['cm'])

    write_choice('BEST VALIDATION BMA (PRIMARY)', chosen)
    write_choice('MELANOMA-FIRST ALTERNATIVE (>= baseline BMA, <= 3pp accuracy decline)', alternative)

    with open(OUTPUT_DIR / 'selected_thresholds.json', 'w', encoding='utf-8') as f:
        json.dump({
            'checkpoint': str(CHECKPOINT.relative_to(ROOT)),
            'split': str(VAL_PATH.relative_to(ROOT)),
            'interpretation': 'Post-softmax class score multipliers before argmax; not calibrated probabilities.',
            'selection_dataset': 'validation only; test not evaluated',
            'baseline': {k: v for k, v in baseline.items() if k != 'cm'},
            'primary_best_bma': {k: v for k, v in chosen.items() if k != 'cm'},
            'alternative_melanoma_first': {k: v for k, v in alternative.items() if k != 'cm'},
        }, f, indent=2)
    np.savetxt(OUTPUT_DIR / 'baseline_confusion_matrix.csv', baseline['cm'], fmt='%d', delimiter=',')
    np.savetxt(OUTPUT_DIR / 'best_bma_confusion_matrix.csv', chosen['cm'], fmt='%d', delimiter=',')
    np.savetxt(OUTPUT_DIR / 'melanoma_first_confusion_matrix.csv', alternative['cm'], fmt='%d', delimiter=',')
    pd.DataFrame({
        'image_id': val_df['image_id'],
        'true_label': labels,
        'prob_benign': probs[:, 0],
        'prob_nonmelanoma': probs[:, 1],
        'prob_melanoma': probs[:, 2],
        'original_prediction': baseline_preds,
        'best_bma_prediction': boosted_preds(probs, chosen['nonmelanoma_boost'], chosen['melanoma_boost']),
        'melanoma_first_prediction': boosted_preds(probs, alternative['nonmelanoma_boost'], alternative['melanoma_boost']),
    }).to_csv(OUTPUT_DIR / 'validation_predictions.csv', index=False)
    print(f'\nOutputs saved in: {OUTPUT_DIR}')
    print('NO TRAINING performed. NO TEST images used. Existing checkpoints untouched.')
    print('Important: choosing decision boosts on validation can overfit; evaluate final frozen rule on independent data.')


if __name__ == '__main__':
    main()
