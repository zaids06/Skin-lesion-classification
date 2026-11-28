"""Validation-only hierarchical pilot using frozen EfficientNet-B4 + MSFE + CBAM features.

Run from E:\\skin_lesion_project:
    python scripts\\train_hierarchical_pilot.py

Trains two small classical ML classifiers on TRAIN embeddings:
  Stage 1: benign (0) vs cancer-related (non-melanoma/melanoma, 1)
  Stage 2: non-melanoma (0) vs melanoma (1), trained on those two labels only

The network weights are never changed. Does not open or evaluate test images.
All outputs go to a new folder. Existing checkpoints untouched.
"""
from __future__ import annotations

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
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision import transforms

from src.dataset import SkinDataset, LABEL_MAP
from src.model_msfe_cbam import EfficientNetB4MSFECBAM

SEED = 42
BATCH_SIZE = 4
COMPONENTS = 96
TRAIN_FILE = ROOT / 'results_cbam_clean' / 'train_split.csv'
VAL_FILE = ROOT / 'results_cbam_clean' / 'val_split.csv'
TEST_FILE = ROOT / 'results_cbam_clean' / 'test_split.csv'
MODEL_FILE = ROOT / 'models' / 'msfe_cbam_balanced_best.pth'
IMAGE_DIR = ROOT / 'data' / 'raw' / 'images'
OUT = ROOT / 'results_msfe_cbam_balanced' / 'hierarchical_pilot'


def validate_splits(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
    for df, label in [(train, 'train'), (val, 'val'), (test, 'test')]:
        if not {'lesion_id', 'image_id', 'dx'}.issubset(df.columns):
            raise ValueError(f'{label} split missing required columns')
        if df['lesion_id'].isna().any() or df['image_id'].isna().any():
            raise ValueError(f'{label} split has missing lesion or image IDs')
        if df['dx'].map(LABEL_MAP).isna().any():
            raise ValueError(f'{label} split contains unrecognized diagnosis')
    for a, b in [(train, val), (train, test), (val, test)]:
        if set(a.lesion_id) & set(b.lesion_id):
            raise RuntimeError('Lesion leakage across train / validation / test splits')
    print(f'Lesion-disjoint: train={len(train)}, val={len(val)}, test={len(test)} (test images NOT used)', flush=True)


def load_encoder(device: torch.device) -> torch.nn.Module:
    # Do not initialize a separate CBAM checkpoint: load all trained MSFE weights directly.
    model = EfficientNetB4MSFECBAM(cbam_checkpoint=None)
    state = torch.load(MODEL_FILE, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.inference_mode()
def extract_embeddings(model: torch.nn.Module, df: pd.DataFrame, device: torch.device, label: str):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    loader = DataLoader(
        SkinDataset(df, str(IMAGE_DIR), transform),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
        pin_memory=(device.type == 'cuda'),
    )
    features, truths = [], []
    for idx, (images, y) in enumerate(loader, start=1):
        x = model.backbone.features(images.to(device, non_blocking=True).float())
        x = model.msfe(x)
        x = model.cbam(x)
        x = model.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        if not torch.isfinite(x).all():
            raise RuntimeError('Non-finite extracted feature detected')
        features.append(x.cpu().numpy().astype(np.float32))
        truths.extend(y.tolist())
        if idx % 300 == 0:
            print(f'  {label}: {min(idx * BATCH_SIZE, len(df))}/{len(df)} images', flush=True)
    X = np.concatenate(features, axis=0)
    y = np.asarray(truths, dtype=np.int64)
    expected = df.dx.map(LABEL_MAP).to_numpy(dtype=np.int64)
    if not np.array_equal(y, expected):
        raise RuntimeError(f'{label} image/label order does not match CSV')
    print(f'{label} embeddings: {X.shape}', flush=True)
    return X, y


def summarize(y_true: np.ndarray, pred: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, pred, labels=[0, 1, 2])
    recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    result = {
        'validation_accuracy': float(np.trace(cm) / cm.sum()),
        'validation_bma': float(recall.mean()),
        'benign_recall': float(recall[0]),
        'nonmelanoma_recall': float(recall[1]),
        'melanoma_recall': float(recall[2]),
        'melanoma_as_benign': int(cm[2, 0]),
        'confusion_matrix': cm.tolist(),
    }
    return result


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    for p in [TRAIN_FILE, VAL_FILE, TEST_FILE, MODEL_FILE]:
        if not p.is_file():
            raise FileNotFoundError(f'Missing: {p}')
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f'Missing image directory: {IMAGE_DIR}')

    train = pd.read_csv(TRAIN_FILE)
    val = pd.read_csv(VAL_FILE)
    test = pd.read_csv(TEST_FILE)  # metadata only: leakage check; never open test images
    validate_splits(train, val, test)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, flush=True)
    print('Extracting embeddings from frozen MSFE+CBAM weights; NO neural-network training.', flush=True)
    net = load_encoder(device)
    X_train, y_train = extract_embeddings(net, train, device, 'train')
    X_val, y_val = extract_embeddings(net, val, device, 'validation')
    del net
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    n_components = min(COMPONENTS, X_train.shape[0] - 1, X_train.shape[1])
    scaler = StandardScaler()
    z_train = scaler.fit_transform(X_train)
    z_val = scaler.transform(X_val)
    pca = PCA(n_components=n_components, svd_solver='randomized', random_state=SEED)
    z_train = pca.fit_transform(z_train)
    z_val = pca.transform(z_val)
    print(f'PCA components: {n_components}', flush=True)

    # Stage 1: label 1 = non-melanoma or melanoma.
    is_cancer_train = (y_train != 0).astype(np.int64)
    stage1 = LogisticRegression(
        C=0.1, class_weight='balanced', solver='liblinear',
        max_iter=1000, random_state=SEED,
    )
    stage1.fit(z_train, is_cancer_train)

    # Stage 2: train only on cancer-related images, i.e. labels 1 or 2.
    subset = (y_train != 0)
    is_melanoma_train = (y_train[subset] == 2).astype(np.int64)
    stage2 = LogisticRegression(
        C=0.1, class_weight='balanced', solver='liblinear',
        max_iter=1000, random_state=SEED,
    )
    stage2.fit(z_train[subset], is_melanoma_train)

    p_cancer = stage1.predict_proba(z_val)[:, 1]
    p_melanoma_given_cancer = stage2.predict_proba(z_val)[:, 1]
    # Fixed, untuned hierarchical score composition. Scores are NOT calibrated clinical risks.
    scores = np.column_stack([
        1.0 - p_cancer,
        p_cancer * (1.0 - p_melanoma_given_cancer),
        p_cancer * p_melanoma_given_cancer,
    ])
    pred = scores.argmax(axis=1)
    results = summarize(y_val, pred)

    print('\nTWO-STAGE HIERARCHICAL PILOT — VALIDATION ONLY', flush=True)
    print(f'Accuracy: {results["validation_accuracy"]:.2%}', flush=True)
    print(f'Balanced accuracy: {results["validation_bma"]:.2%}', flush=True)
    print(f'Melanoma recall: {results["melanoma_recall"]:.2%}', flush=True)
    print(f'Melanoma -> benign errors: {results["melanoma_as_benign"]}', flush=True)
    print('Confusion matrix [rows actual / columns predicted, B/NM/M]:', flush=True)
    print(np.asarray(results['confusion_matrix']), flush=True)
    print('Previous threshold-tuned validation BMA to beat: 73.17%', flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        'scaler': scaler, 'pca': pca, 'stage1': stage1, 'stage2': stage2,
        'checkpoint': str(MODEL_FILE.relative_to(ROOT)),
        'classes': ['Benign', 'Non-melanoma', 'Melanoma'],
    }, OUT / 'hierarchical_classifiers.joblib')
    with open(OUT / 'validation_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    pd.DataFrame({
        'image_id': val.image_id,
        'true_label': y_val,
        'prediction': pred,
        'score_benign': scores[:, 0],
        'score_nonmelanoma': scores[:, 1],
        'score_melanoma': scores[:, 2],
    }).to_csv(OUT / 'validation_predictions.csv', index=False)
    print(f'\nSaved pilot results under: {OUT}', flush=True)
    print('NO TEST images evaluated. No existing checkpoints changed.', flush=True)


if __name__ == '__main__':
    main()
