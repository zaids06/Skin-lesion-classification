"""Diagnose the ISIC2017 paper-inspired RF baseline on TRAIN/CV and VALIDATION ONLY.

Place in E:\\skin_lesion_project\\scripts and run:
    python scripts\\audit_isic2017_rf_stage1.py

Loads the SAME cached DenseNet121 features and fitted Random Forest models
created by train_isic2017_paper_baseline.py. Repeats 5-fold training-only CV to
pick optional two-stage decision thresholds WITHOUT consulting validation/test
labels for threshold selection. Then evaluates the frozen threshold rule once
on the 280-image validation set. Not an exact reproduction of the paper.

Nothing here loads the 600-image held-out test CSV, images, or labels.
No existing models, checkpoints, features, or reports are overwritten.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))

# Imports exactly the same classifier fitting code used in the first attempt.
from train_isic2017_paper_baseline import fit_two_stage

SEED = 42
SPLITS = ROOT / 'results_isic2017' / 'splits'
BASE = ROOT / 'results_isic2017' / 'paper_baseline_densenet121_rf'
OUT = ROOT / 'results_isic2017' / 'rf_stage1_diagnostic_cv'


def read_data(csv_path: Path, features_path: Path):
    if not csv_path.is_file() or not features_path.is_file():
        raise FileNotFoundError(f'Missing {csv_path} or {features_path}; run train_isic2017_paper_baseline.py first.')
    df = pd.read_csv(csv_path)
    with np.load(features_path, allow_pickle=True) as npz:
        x = np.asarray(npz['features'], dtype=np.float32)
        ids = np.asarray(npz['image_ids']).astype(str)
    assert x.shape == (len(df), 1024), (x.shape, len(df))
    assert np.array_equal(ids, df.image_id.astype(str).to_numpy()), 'Feature cache/image ID mismatch: refusing to proceed.'
    assert set(df.label.astype(int)) == {0, 1, 2}
    return df, x, df.label.to_numpy(dtype=int)


def hard_cascade(p_other, p_mel, gate_other=0.5, gate_mel=0.5):
    return np.where(p_other < gate_other, 0, np.where(p_mel < gate_mel, 1, 2)).astype(int)


def stats(y, yhat, p_other=None):
    cm = confusion_matrix(y, yhat, labels=[0, 1, 2])
    r = recall_score(y, yhat, labels=[0, 1, 2], average=None, zero_division=0)
    result = {
        'accuracy': float(accuracy_score(y, yhat)),
        'bma': float(balanced_accuracy_score(y, yhat)),
        'recall_nevus': float(r[0]), 'recall_sk': float(r[1]),
        'recall_melanoma': float(r[2]),
        'melanoma_as_nevus': int(cm[2, 0]),
        'nevus_as_melanoma': int(cm[0, 2]),
        'confusion_matrix': cm.tolist(),
    }
    if p_other is not None:
        result['stage1_melanoma_passed_as_others'] = int(np.sum((y == 2) & (p_other >= 0.5)))
        result['stage1_melanoma_total'] = int(np.sum(y == 2))
    return result


def main():
    train, x_tr, y_tr = read_data(SPLITS / 'train_fit.csv', BASE / 'train_features.npz')
    val, x_val, y_val = read_data(SPLITS / 'validation_for_selection.csv', BASE / 'val_features.npz')
    assert set(train.image_id).isdisjoint(set(val.image_id)), 'Train/validation overlap.'
    fitted_file = BASE / 'paper_baseline_fitted_train_only.joblib'
    if not fitted_file.is_file():
        raise FileNotFoundError(f'No existing fitted model: {fitted_file}')

    print('ISIC2017 two-stage RF audit: training/CV + validation ONLY.')
    print(f'Train={len(y_tr)}, validation={len(y_val)}; test images and labels remain untouched.')
    print('Using the previously cached frozen ImageNet DenseNet121 feature vectors.')

    po_oof = np.full(len(y_tr), np.nan, dtype=np.float32)
    pm_oof = np.full(len(y_tr), np.nan, dtype=np.float32)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (itr, iva) in enumerate(folds.split(x_tr, y_tr), 1):
        s1, s2 = fit_two_stage(x_tr[itr], y_tr[itr], SEED + k * 11)
        po_oof[iva] = s1.predict_proba(x_tr[iva])[:, 1]
        pm_oof[iva] = s2.predict_proba(x_tr[iva])[:, 1]
        yhat = hard_cascade(po_oof[iva], pm_oof[iva])
        print(f'  Fold {k}/5: baseline BMA={balanced_accuracy_score(y_tr[iva], yhat)*100:.2f}%')

    if not np.isfinite(po_oof).all() or not np.isfinite(pm_oof).all():
        raise RuntimeError('Missing or invalid out-of-fold probabilities.')

    cv_standard = stats(y_tr, hard_cascade(po_oof, pm_oof))
    print('\nTRAIN-ONLY OUT-OF-FOLD baseline:')
    print(f"  BMA={cv_standard['bma']*100:.2f}% | accuracy={cv_standard['accuracy']*100:.2f}% | melanoma recall={cv_standard['recall_melanoma']*100:.2f}%")

    # Find an alternative threshold rule using TRAIN-ONLY out-of-fold data.
    # This is explicitly an *optimized diagnostic variant*, not the published
    # paper's default thresholding method or a replication of its 91.07%.
    candidates = []
    for g1 in np.round(np.arange(0.15, 0.651, 0.025), 3):
        for g2 in np.round(np.arange(0.20, 0.801, 0.05), 3):
            yhat = hard_cascade(po_oof, pm_oof, float(g1), float(g2))
            sc = stats(y_tr, yhat)
            candidates.append((sc['bma'], sc['accuracy'], sc['recall_melanoma'], float(g1), float(g2)))
    candidates.sort(reverse=True)
    bma, acc, mel, best_g1, best_g2 = candidates[0]
    print(f'\nTRAIN-CV-selected diagnostic gate thresholds: OTHER={best_g1:.3f}, MEL={best_g2:.3f}')
    print(f'  OOF BMA={bma*100:.2f}% | accuracy={acc*100:.2f}% | melanoma recall={mel*100:.2f}%')

    saved = joblib.load(fitted_file)
    assert 'stage1' in saved and 'stage2' in saved, 'Unexpected saved baseline structure.'
    po_val = saved['stage1'].predict_proba(x_val)[:, 1]
    pm_val = saved['stage2'].predict_proba(x_val)[:, 1]

    baseline = stats(y_val, hard_cascade(po_val, pm_val), po_val)
    tuned = stats(y_val, hard_cascade(po_val, pm_val, best_g1, best_g2))
    print('\nVALIDATION RESULTS — original RF (unchanged):')
    print(f"  Accuracy={baseline['accuracy']*100:.2f}% | BMA={baseline['bma']*100:.2f}% | MEL recall={baseline['recall_melanoma']*100:.2f}%")
    print(f"  Melanoma -> Nevus: {baseline['melanoma_as_nevus']} | Stage 1 passed melanoma to stage 2: {baseline['stage1_melanoma_passed_as_others']}/{baseline['stage1_melanoma_total']}")
    print(np.array(baseline['confusion_matrix']))

    print('\nVALIDATION RESULTS — thresholds selected on TRAIN-ONLY CV:')
    print(f"  Accuracy={tuned['accuracy']*100:.2f}% | BMA={tuned['bma']*100:.2f}% | MEL recall={tuned['recall_melanoma']*100:.2f}%")
    print(f"  Melanoma -> Nevus: {tuned['melanoma_as_nevus']} | Nevus -> Melanoma: {tuned['nevus_as_melanoma']}")
    print(np.array(tuned['confusion_matrix']))

    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        'purpose': 'Diagnose stage-1 bottleneck and train-CV threshold alternatives; not faithful full paper replication.',
        'test_evaluated': False, 'train_count': len(y_tr), 'validation_count': len(y_val),
        'train_oof_baseline': cv_standard,
        'train_cv_selected_thresholds': {'other_gate': best_g1, 'melanoma_gate': best_g2},
        'validation_original_baseline': baseline,
        'validation_cv_tuned_diagnostic': tuned,
        'limitations': [
            'Still uses frozen ImageNet DenseNet121 features without supervised head training as in the paper.',
            'Stage 2 uses all true Others training images, not only stage-1 correctly classified Others.',
            'RF is unchanged; train-only CV threshold tuning is a diagnostic extension, not the original paper method.',
            '1120 fit + 280 validation differs from paper 1400 train + 600 test development procedure.',
            'Test set remains untouched; all validations are on 280 images.',
        ],
    }
    (OUT / 'stage1_diagnostic_report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    pd.DataFrame({
        'image_id': val.image_id, 'true_label': y_val,
        'p_other_stage1': po_val, 'p_mel_stage2': pm_val,
        'pred_baseline': hard_cascade(po_val, pm_val),
        'pred_trainCV_tuned': hard_cascade(po_val, pm_val, best_g1, best_g2),
    }).to_csv(OUT / 'validation_diagnostic_predictions.csv', index=False)
    print(f'\nSaved diagnostic results to: {OUT}')
    print('No test images/labels used; no previous checkpoint/model overwritten.')


if __name__ == '__main__':
    main()
