"""Check saved clean baseline on validation split, without training or touching test data.
Place in scripts/ and run: python scripts/check_baseline_validation.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from src.dataset import SkinDataset, LABEL_MAP, CLASS_NAMES
from src.model import get_model
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import numpy as np


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, flush=True)
    train_df = pd.read_csv(ROOT / 'results_cbam/train_split.csv')
    val_df = pd.read_csv(ROOT / 'results_cbam/val_split.csv')
    assert set(train_df.lesion_id).isdisjoint(set(val_df.lesion_id)), 'Split overlaps!'
    checkpoint = ROOT / 'models/baseline_clean_best.pth'
    assert checkpoint.exists(), f'Missing checkpoint: {checkpoint}'
    model = get_model().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    model.eval()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    loader = DataLoader(SkinDataset(val_df, str(ROOT / 'data/raw/images'), tf),
                        batch_size=4, shuffle=False, num_workers=0)
    cw = compute_class_weight('balanced', classes=np.array([0, 1, 2]),
                              y=train_df.dx.map(LABEL_MAP).to_numpy())
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device),
                                   label_smoothing=0.1)
    actual, predicted = [], []
    weighted_loss_sum, total = 0.0, 0
    with torch.inference_mode():
        for batch, (images, labels) in enumerate(loader, start=1):
            images, labels = images.to(device), labels.to(device)
            # No autocast: diagnose fp16 NaNs against full-float32 evaluation
            logits = model(images.float())
            if not torch.isfinite(logits).all():
                raise RuntimeError(f'Non-finite model logits in batch {batch}')
            loss = loss_fn(logits.float(), labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite float32 loss in batch {batch}')
            weighted_loss_sum += loss.item() * labels.size(0)
            total += labels.size(0)
            actual.extend(labels.cpu().tolist())
            predicted.extend(logits.argmax(1).cpu().tolist())
    correct = sum(a == p for a, p in zip(actual, predicted))
    print(f'Validation images: {total}')
    print(f'Float32 validation loss: {weighted_loss_sum / total:.6f}')
    print(f'Validation accuracy: {correct / total:.4%}')
    print('Confusion matrix (rows=actual, columns=predicted):')
    print(confusion_matrix(actual, predicted, labels=[0, 1, 2]))
    print(classification_report(actual, predicted, labels=[0, 1, 2], target_names=CLASS_NAMES, zero_division=0))
    print('No test-set images evaluated.')

if __name__ == '__main__':
    main()
