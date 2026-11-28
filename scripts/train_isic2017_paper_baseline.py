"""ISIC 2017: validation-only paper-inspired DenseNet121 + 2-stage RF benchmark.

Place in E:\\skin_lesion_project\\scripts and run from project root:
    python scripts\\train_isic2017_paper_baseline.py

Requires completed prepare_isic2017_benchmark.py (1,120 fit / 280 validation /
600 locked test). The script DOES NOT open test images/labels and DOES NOT use
HAM10000-trained weights. It saves a 5-fold TRAIN cross-validation summary,
validation predictions/metrics, and a reproducible fitted baseline model.

IMPORTANT: This is a controlled reproduction of the published METHOD, not a
claim to reproduce the paper's exact 91.07%: original author split and full
hyperparameter settings are not provided as machine-readable artifacts.

Stages:
   1. Nevus/benign (0) vs Others (SK + Melanoma)
   2. Among Others, SK (1) vs Melanoma (2)
ImageNet-pretrained frozen DenseNet121 features -> train-only standardization,
PCA, balanced bootstrap resampling -> Random Forest (50 trees).
This uses all true SK/MEL training rows for stage 2 (rather than filtering
by stage-1 training predictions); record this as a reproduction difference.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import densenet121, DenseNet121_Weights

SEED = 42
BATCH = 8    # reduce to 4 if GPU runs out of memory
IMAGE_SIZE = 224
PCA_COMPONENTS = 64
N_TREES = 50
SPLITS = ROOT / 'results_isic2017' / 'splits'
OUT = ROOT / 'results_isic2017' / 'paper_baseline_densenet121_rf'
TRAIN_CSV = SPLITS / 'train_fit.csv'
VAL_CSV = SPLITS / 'validation_for_selection.csv'
TEST_CSV = SPLITS / 'locked_30pct_test_DO_NOT_TUNE.csv'
LABELS = ['Nevus/benign', 'Seborrheic keratosis', 'Melanoma']


class ImageSet(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df.image_path.tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            img = im.convert('RGB')
        return self.transform(img)


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_fit_val():
    if not TRAIN_CSV.is_file() or not VAL_CSV.is_file() or not TEST_CSV.is_file():
        raise FileNotFoundError('Missing prepared ISIC2017 split files; run prepare_isic2017_benchmark.py first.')
    train = pd.read_csv(TRAIN_CSV)
    val = pd.read_csv(VAL_CSV)
    assert len(train) == 1120 and len(val) == 280
    for label, df in [('train', train), ('validation', val)]:
        assert {'image_id', 'label', 'image_path'}.issubset(df.columns), label
        assert set(df.label.astype(int).unique()) == {0, 1, 2}, label
        assert df.image_id.is_unique and df.image_path.is_unique, label
        bad = [p for p in df.image_path if not Path(p).is_file()]
        if bad:
            raise FileNotFoundError(f'{label}: {len(bad)} images missing. First: {bad[0]}')
    assert set(train.image_id).isdisjoint(set(val.image_id))
    # Test CSV presence verified but test labels/images deliberately NEVER read.
    print('PASS: 1120 training + 280 validation. Test split remains LOCKED (600 images).')
    return train, val


def extract_features(df, model, device, cache_file: Path, split_hash: str):
    meta_file = cache_file.with_suffix('.json')
    expected = dict(split_sha256=split_hash, image_size=IMAGE_SIZE,
                    model='torchvision DenseNet121 ImageNet1K V1',
                    transform='resize-square, tensor, ImageNet normalize')
    if cache_file.is_file() and meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding='utf-8'))
        if all(meta.get(k) == v for k, v in expected.items()):
            with np.load(cache_file) as cached:
                features = cached['features'].astype(np.float32)
                ids = cached['image_ids'].astype(str)
            if len(features) == len(df) and np.array_equal(ids, df.image_id.astype(str).to_numpy()):
                print(f'Using matching cached {cache_file.name}: {features.shape}', flush=True)
                return features
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    loader = DataLoader(ImageSet(df, transform), batch_size=BATCH,
                        shuffle=False, num_workers=0, pin_memory=(device.type == 'cuda'))
    chunks = []
    with torch.inference_mode():
        for i, images in enumerate(loader, 1):
            features = model(images.to(device, non_blocking=True).float())
            if not torch.isfinite(features).all():
                raise RuntimeError('Non-finite DenseNet features')
            chunks.append(features.cpu().numpy().astype(np.float32))
            if i % 25 == 0 or i == len(loader):
                print(f'  {cache_file.stem}: {min(i * BATCH, len(df))}/{len(df)}', flush=True)
    features = np.concatenate(chunks, axis=0)
    assert features.shape == (len(df), 1024), features.shape
    np.savez_compressed(cache_file, features=features, image_ids=df.image_id.astype(str).to_numpy())
    meta_file.write_text(json.dumps(expected, indent=2), encoding='utf-8')
    return features


def balanced_bootstrap(X: np.ndarray, y: np.ndarray, seed: int):
    """Resample each binary training class to the training-fold majority count.
    IMPORTANT: this is called AFTER split, never before split/CV.
    """
    rng = np.random.default_rng(seed)
    labels, counts = np.unique(y, return_counts=True)
    assert list(labels) == [0, 1]
    target = int(max(counts))
    indices = []
    for c in labels:
        options = np.flatnonzero(y == c)
        chosen = rng.choice(options, size=target, replace=len(options) < target)
        indices.extend(chosen.tolist())
    indices = np.array(indices, dtype=int)
    rng.shuffle(indices)
    return X[indices], y[indices]


def new_pipeline(seed: int):
    return Pipeline([
        ('scale', StandardScaler()),
        ('pca', PCA(n_components=PCA_COMPONENTS, svd_solver='randomized', random_state=seed)),
        ('rf', RandomForestClassifier(n_estimators=N_TREES, random_state=seed,
                                      n_jobs=-1)),
    ])


def fit_two_stage(X: np.ndarray, y: np.ndarray, seed: int):
    # Stage 1: distinguish Nevus/benign from SK or Melanoma.
    y1 = (y != 0).astype(int)
    X1, z1 = balanced_bootstrap(X, y1, seed)
    s1 = new_pipeline(seed)
    s1.fit(X1, z1)

    # Stage 2: distinguish SK from MEL using TRUE training diagnosis (no val labels).
    mask = y != 0
    X2 = X[mask]
    z2 = (y[mask] == 2).astype(int)
    X2, z2 = balanced_bootstrap(X2, z2, seed + 1)
    s2 = new_pipeline(seed + 1)
    s2.fit(X2, z2)
    return s1, s2


def predict_two_stage(s1, s2, X: np.ndarray):
    p_other = s1.predict_proba(X)[:, 1]
    p_mel_given_other = s2.predict_proba(X)[:, 1]
    # Paper-like hard two-stage decision rule, both stages' probabilities available.
    pred = np.where(p_other < 0.5, 0, np.where(p_mel_given_other < 0.5, 1, 2)).astype(int)
    joint_probs = np.column_stack([
        1.0 - p_other,
        p_other * (1.0 - p_mel_given_other),
        p_other * p_mel_given_other
    ])
    return pred, p_other, p_mel_given_other, joint_probs


def score(y, pred):
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    recall = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return dict(accuracy=float(accuracy_score(y, pred)),
                bma=float(balanced_accuracy_score(y, pred)),
                recalls={LABELS[i]: float(recall[i]) for i in range(3)},
                confusion_matrix=cm.tolist())


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    train, val = read_fit_val()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device} | DenseNet121 ImageNet frozen features, size={IMAGE_SIZE}px', flush=True)
    model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    model.classifier = torch.nn.Identity()  # 1024 features; NO HAM10000 checkpoint loaded
    model = model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    X_fit = extract_features(train, model, device, OUT / 'train_features.npz', sha256(TRAIN_CSV))
    X_val = extract_features(val, model, device, OUT / 'val_features.npz', sha256(VAL_CSV))
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    y_fit = train.label.to_numpy(dtype=int)
    y_val = val.label.to_numpy(dtype=int)
    assert X_fit.shape[0] == len(y_fit) and X_val.shape[0] == len(y_val)

    print('\nTRAIN-ONLY fivefold CV (no validation or test labels used for fitting):', flush=True)
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_metrics = []
    for fold, (idx_tr, idx_hold) in enumerate(kfold.split(X_fit, y_fit), 1):
        a, b = fit_two_stage(X_fit[idx_tr], y_fit[idx_tr], SEED + fold * 11)
        pred, _, _, _ = predict_two_stage(a, b, X_fit[idx_hold])
        metrics = score(y_fit[idx_hold], pred)
        fold_metrics.append(metrics)
        print(f"  Fold {fold}/5 | BMA={metrics['bma']*100:.2f}% | "
              f"accuracy={metrics['accuracy']*100:.2f}% | "
              f"MEL recall={metrics['recalls']['Melanoma']*100:.2f}%", flush=True)

    mean_bma = float(np.mean([x['bma'] for x in fold_metrics]))
    std_bma = float(np.std([x['bma'] for x in fold_metrics], ddof=1))
    print(f'TRAIN-only CV BMA: {mean_bma*100:.2f}% +/- {std_bma*100:.2f}% (SD)')

    s1, s2 = fit_two_stage(X_fit, y_fit, SEED)
    pred, p_other, p_mel, joint = predict_two_stage(s1, s2, X_val)
    validation = score(y_val, pred)
    print('\n=== PAPER-INSPIRED DENSENET121 + TWO-STAGE RF — VALIDATION ONLY ===')
    print(f"Accuracy: {validation['accuracy']*100:.2f}% | BMA: {validation['bma']*100:.2f}% | "
          f"Melanoma recall: {validation['recalls']['Melanoma']*100:.2f}%")
    print('Confusion matrix (Nevus/benign, SK, Melanoma):')
    print(np.array(validation['confusion_matrix']))
    print('TEST NOT EVALUATED. DO NOT select hyperparameters using the test set.')

    pd.DataFrame({
        'image_id': val.image_id, 'true_label': y_val, 'predicted_label': pred,
        'p_others_stage1': p_other, 'p_melanoma_given_other_stage2': p_mel,
        'p_nevus_joint': joint[:, 0], 'p_sk_joint': joint[:, 1], 'p_melanoma_joint': joint[:, 2],
    }).to_csv(OUT / 'validation_predictions.csv', index=False)
    report = {
        'experiment': 'ISIC 2017 paper-inspired frozen DenseNet121 feature extractor + two-stage RF',
        'image_size': IMAGE_SIZE, 'PCA_components': PCA_COMPONENTS, 'RF_trees': N_TREES,
        'class_labels': LABELS,
        'train_fit_count': len(y_fit), 'validation_count': len(y_val),
        'split_train_sha256': sha256(TRAIN_CSV), 'split_val_sha256': sha256(VAL_CSV),
        'cv_mean_bma': mean_bma, 'cv_std_bma': std_bma, 'cv_folds': fold_metrics,
        'validation': validation,
        'limitations': [
            'Not original authors exact code, IDs, preprocessing, fold assignments, or hyperparameters.',
            'Image-disjoint only: official challenge labels do not supply authoritative patient IDs.',
            'Frozen ImageNet DenseNet121 with 224px square images and PCA=64 chosen for this reproduction.',
            'Stage 2 uses all true non-benign training cases, rather than filtering based on stage-1 correctness.',
            'Test split is LOCKED and not evaluated here.'
        ]
    }
    (OUT / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    joblib.dump({'stage1': s1, 'stage2': s2,
                 'config': {'image_size': IMAGE_SIZE, 'pca_components': PCA_COMPONENTS,
                            'RF_trees': N_TREES, 'seed': SEED}},
                OUT / 'paper_baseline_fitted_train_only.joblib')
    print('Saved: ', OUT, flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f'ERROR: {type(e).__name__}: {e}', file=sys.stderr)
        raise
