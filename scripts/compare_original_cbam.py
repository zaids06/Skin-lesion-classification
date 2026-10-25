"""Exploratory comparison of original EfficientNet-B4 and checkpoint-initialized CBAM.

Run: python scripts/compare_original_cbam.py
Uses results_cbam/val_split.csv ONLY. This validation split may overlap the
original EfficientNet-B4's training data; results are NOT independent evidence
of improvement. Does not train or overwrite model checkpoints.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import transforms

from src.dataset import SkinDataset, CLASS_NAMES
from src.model import get_model
from src.model_cbam import EfficientNetB4CBAM


def predict(model, loader, device):
    model.eval()
    preds = []
    actual = []
    with torch.inference_mode():
        for images, labels in loader:
            # Float32 evaluation avoids earlier autocast validation NaNs.
            logits = model(images.to(device).float())
            if not torch.isfinite(logits).all():
                raise RuntimeError('Model produced non-finite logits')
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            actual.extend(labels.tolist())
    return np.asarray(actual), np.asarray(preds)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, flush=True)

    split_path = ROOT / 'results_cbam' / 'val_split.csv'
    if not split_path.exists():
        raise FileNotFoundError(f'Missing: {split_path}')
    val_df = pd.read_csv(split_path)
    train_df = pd.read_csv(ROOT / 'results_cbam' / 'train_split.csv')
    test_df = pd.read_csv(ROOT / 'results_cbam' / 'test_split.csv')
    for a, b in [(train_df, val_df), (train_df, test_df), (val_df, test_df)]:
        assert set(a.lesion_id).isdisjoint(set(b.lesion_id)), 'New splits overlap!'
    image_dir = ROOT / 'data' / 'raw' / 'images'
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    loader = DataLoader(SkinDataset(val_df, str(image_dir), tf), batch_size=4,
                        shuffle=False, num_workers=0)

    models = [
        ('Original EfficientNet-B4', get_model, ROOT / 'models' / 'baseline_original.pth'),
        ('Original + CBAM', EfficientNetB4CBAM, ROOT / 'models' / 'cbam_epoch3_backup.pth'),
    ]
    results = []
    labels_ref = None
    for name, factory, ckpt in models:
        if not ckpt.exists():
            raise FileNotFoundError(f'Missing checkpoint: {ckpt}')
        print(f'\nEvaluating {name}...', flush=True)
        model = factory().to(device)
        model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True), strict=True)
        actual, predicted = predict(model, loader, device)
        if labels_ref is None:
            labels_ref = actual
        else:
            assert np.array_equal(labels_ref, actual), 'Label mismatch across evaluations'
        acc = accuracy_score(actual, predicted)
        print(f'Validation accuracy: {acc:.4%}')
        print('Confusion matrix (rows=actual, columns=predicted):')
        print(confusion_matrix(actual, predicted, labels=[0, 1, 2]))
        print(classification_report(actual, predicted, labels=[0, 1, 2],
                                    target_names=CLASS_NAMES, zero_division=0))
        results.append((name, acc))
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    print('\nDifference (CBAM - original): {:.4f} percentage points'.format(
        (results[1][1] - results[0][1]) * 100))
    print('CAUTION: The original checkpoint used a different random split. Images in')
    print('this validation set may have been used to train that checkpoint.')
    print('This is exploratory only, NOT a leakage-free research comparison.')
    print('Reserved test split was NOT evaluated.')


if __name__ == '__main__':
    main()
