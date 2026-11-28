"""Evaluate clean EfficientNet-B4 and EfficientNet-B4+CBAM on held-out test images.
Run from project root: python scripts/evaluate_clean_test.py
"""
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import SkinDataset, CLASS_NAMES, LABEL_MAP
from src.model import get_model
from src.model_cbam import EfficientNetB4CBAM

TEST_CSV = ROOT / 'results_cbam_clean' / 'test_split.csv'
IMAGE_DIR = ROOT / 'data' / 'raw' / 'images'
OUT_DIR = ROOT / 'results_cbam_clean' / 'test_evaluation'
CHECKPOINTS = {
    'baseline_clean': ROOT / 'models' / 'baseline_clean_best.pth',
    'cbam_clean': ROOT / 'models' / 'cbam_clean_best.pth',
}


def get_state_dict(path):
    try:
        saved = torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        saved = torch.load(path, map_location='cpu')
    if isinstance(saved, dict):
        for key in ('model_state_dict', 'state_dict'):
            if key in saved and isinstance(saved[key], dict):
                return saved[key]
    return saved


def main():
    assert TEST_CSV.is_file(), f'Missing: {TEST_CSV}'
    assert IMAGE_DIR.is_dir(), f'Missing: {IMAGE_DIR}'
    for path in CHECKPOINTS.values():
        assert path.is_file(), f'Missing: {path}'

    df = pd.read_csv(TEST_CSV)
    # Ensure images correspond to actual available files and no missing image silently skipped.
    missing = [str(IMAGE_DIR / f'{image_id}.jpg') for image_id in df['image_id'] if not (IMAGE_DIR / f'{image_id}.jpg').is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} images missing. First example: {missing[0]}')

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    dataset = SkinDataset(df, str(IMAGE_DIR), transform=eval_transform)
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    labels_true = df['dx'].map(LABEL_MAP).to_numpy(dtype=int)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Test images: {len(dataset)} | Device: {device}')
    print(f'Classes: {CLASS_NAMES}')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    pred_columns = {'image_id': df['image_id'].tolist(), 'true_label': labels_true.tolist()}

    for name, ckpt in CHECKPOINTS.items():
        # checkpoint=None ensures no earlier HAM10000-trained weights are loaded.
        model = get_model(num_classes=3) if name == 'baseline_clean' else EfficientNetB4CBAM(checkpoint=None)
        model.load_state_dict(get_state_dict(ckpt), strict=True)
        model.to(device).eval()
        predictions = []
        with torch.inference_mode():
            for images, _ in loader:
                logits = model(images.to(device))  # full float32, no autocast
                predictions.extend(logits.argmax(dim=1).cpu().tolist())
        assert len(predictions) == len(labels_true)
        accuracy = accuracy_score(labels_true, predictions)
        report = classification_report(labels_true, predictions, labels=[0, 1, 2], target_names=CLASS_NAMES, output_dict=True, zero_division=0)
        cm = confusion_matrix(labels_true, predictions, labels=[0, 1, 2])
        results[name] = {
            'accuracy': float(accuracy),
            'correct': int(np.sum(labels_true == np.asarray(predictions))),
            'total': int(len(labels_true)),
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
        }
        pred_columns[f'{name}_prediction'] = predictions
        print(f'\n{name}: {accuracy * 100:.4f}% ({results[name]["correct"]}/{len(labels_true)})')
        print(classification_report(labels_true, predictions, labels=[0, 1, 2], target_names=CLASS_NAMES, zero_division=0))
        print('Confusion matrix (rows=actual, columns=predicted):')
        print(cm)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    diff_pp = (results['cbam_clean']['accuracy'] - results['baseline_clean']['accuracy']) * 100
    results['cbam_minus_baseline_percentage_points'] = float(diff_pp)
    print(f'\nCBAM - baseline test accuracy: {diff_pp:+.4f} percentage points')
    (OUT_DIR / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    pd.DataFrame(pred_columns).to_csv(OUT_DIR / 'predictions.csv', index=False)
    print(f'\nSaved reports to: {OUT_DIR}')


if __name__ == '__main__':
    main()
