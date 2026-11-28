"""Balanced-sampling experiment: EfficientNet-B4 + MSFE + CBAM.

Run from your project root:
    python scripts/train_msfe_cbam_balanced.py

- Preserves all previous checkpoints and results (new output folder and filename).
- Uses existing verified lesion-disjoint splits.
- Uses training-only balanced sampling with unweighted label-smoothed CE.
- Selects best checkpoint by VALIDATION balanced multiclass accuracy (BMA).
- NEVER evaluates the reserved test set.
"""
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, recall_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

from src.dataset import SkinDataset, LABEL_MAP
from src.model_msfe_cbam import EfficientNetB4MSFECBAM

SEED = 42
EPOCHS = 20
BATCH_SIZE = 4  # reduce to 2 if 6-GB GPU runs out of memory
IMAGE_SIZE = 224
LR = 1e-5  # fine-tune existing CBAM weights with a new, randomly initialized MSFE module
NUM_WORKERS = 0
SOURCE_SPLITS = ROOT / 'results_cbam_clean'
OUT = ROOT / 'results_msfe_cbam_balanced'
CHECKPOINT = ROOT / 'models/msfe_cbam_balanced_best.pth'
CBAM_CHECKPOINT = ROOT / 'models/cbam_clean_best.pth'


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model, loader, criterion, device):
    model.eval()
    correct = count = 0
    loss_sum = 0.0
    actual, predicted = [], []
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            # Use full precision for stable and consistent validation.
            logits = model(images.float())
            loss = criterion(logits.float(), targets)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError('Non-finite validation outputs or loss')
            preds = logits.argmax(1)
            n = targets.size(0)
            loss_sum += float(loss.item()) * n
            correct += int((preds == targets).sum().item())
            count += n
            actual.extend(targets.cpu().tolist())
            predicted.extend(preds.cpu().tolist())
    cm = confusion_matrix(actual, predicted, labels=[0, 1, 2])
    melanoma_recall = recall_score(actual, predicted, labels=[2], average=None, zero_division=0)[0]
    return loss_sum / count, correct / count, float(melanoma_recall), cm


def main():
    seed_all(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, flush=True)
    images_dir = ROOT / 'data/raw/images'
    assert images_dir.exists(), f'Missing images: {images_dir}'
    assert CBAM_CHECKPOINT.exists(), f'Missing clean CBAM checkpoint: {CBAM_CHECKPOINT}'

    train_file = SOURCE_SPLITS / 'train_split.csv'
    val_file = SOURCE_SPLITS / 'val_split.csv'
    test_file = SOURCE_SPLITS / 'test_split.csv'
    for file in (train_file, val_file, test_file):
        assert file.exists(), f'Missing split: {file}'
    train = pd.read_csv(train_file)
    val = pd.read_csv(val_file)
    test = pd.read_csv(test_file)
    for part in (train, val, test):
        assert part['lesion_id'].notna().all(), 'Missing lesion ID'
        assert set(part.dx.map(LABEL_MAP).unique()) == {0, 1, 2}, 'Missing class'
    assert not (set(train.lesion_id) & set(val.lesion_id))
    assert not (set(train.lesion_id) & set(test.lesion_id))
    assert not (set(val.lesion_id) & set(test.lesion_id))
    print(f'Using saved lesion-disjoint splits: train={len(train)}, val={len(val)}, test={len(test)} (test not evaluated)')

    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / 'train_split.csv', index=False)
    val.to_csv(OUT / 'val_split.csv', index=False)

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    # Balance classes ONLY within training data. Replacement sampling is intentional:
    # minority images may repeat with fresh random augmentations on each draw.
    y_train = train.dx.map(LABEL_MAP).to_numpy(dtype=np.int64)
    class_counts = np.bincount(y_train, minlength=3)
    assert (class_counts > 0).all(), 'Training split is missing a class'
    sample_weights = 1.0 / class_counts[y_train]
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(y_train), replacement=True,
        generator=torch.Generator().manual_seed(SEED))
    print('Train class counts [Benign, Non-melanoma, Melanoma]:', class_counts.tolist())
    print('Balanced sampling enabled (expected roughly equal class exposure).')
    train_loader = DataLoader(
        SkinDataset(train, str(images_dir), train_transform), batch_size=BATCH_SIZE,
        sampler=sampler, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=(device.type == 'cuda'))
    val_loader = DataLoader(
        SkinDataset(val, str(images_dir), eval_transform), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=(device.type == 'cuda'))

    # Do not double-correct imbalance with BOTH inverse-frequency sampling
    # and full inverse-frequency class weights in the same first experiment.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    model = EfficientNetB4MSFECBAM(cbam_checkpoint=str(CBAM_CHECKPOINT)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    best_val_bma = -1.0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_sum = 0.0
        total = 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                logits = model(images)
                loss = criterion(logits.float(), targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite training loss at epoch {epoch}')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_sum += float(loss.item()) * targets.size(0)
            total += targets.size(0)

        val_loss, val_acc, melanoma_recall, cm = evaluate(model, val_loader, criterion, device)
        recalls = np.divide(np.diag(cm), cm.sum(axis=1),
                            out=np.zeros(3, dtype=float), where=(cm.sum(axis=1) != 0))
        val_bma = float(recalls.mean())
        history.append({'epoch': epoch, 'train_loss': train_sum/total,
                        'val_loss': val_loss, 'val_accuracy': val_acc,
                        'val_bma': val_bma,
                        'val_benign_recall': float(recalls[0]),
                        'val_nonmelanoma_recall': float(recalls[1]),
                        'val_melanoma_recall': float(recalls[2])})
        pd.DataFrame(history).to_csv(OUT / 'training_history.csv', index=False)
        print(f'Epoch {epoch}/{EPOCHS} | train loss={train_sum/total:.4f} | '
              f'val loss={val_loss:.4f} | val accuracy={val_acc:.2%} | '
              f'val BMA={val_bma:.2%} | melanoma recall={melanoma_recall:.2%}', flush=True)
        if val_bma > best_val_bma:
            best_val_bma = val_bma
            torch.save(model.state_dict(), CHECKPOINT)
            np.savetxt(OUT / 'best_val_confusion_matrix.csv', cm, fmt='%d', delimiter=',')
            print('Saved models/msfe_cbam_balanced_best.pth (best validation BMA)', flush=True)

    print(f'Best validation BMA: {best_val_bma:.4%}')
    print('Test set NOT evaluated. This model was initialized from a trained CBAM model.')
    print('For an MSFE-only ablation, train both models from identical initial conditions.')


if __name__ == '__main__':
    main()
