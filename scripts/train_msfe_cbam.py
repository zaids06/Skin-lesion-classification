"""Fine-tune EfficientNet-B4 + MSFE + CBAM on the saved lesion-disjoint split.

Run from project root:
    python scripts/train_msfe_cbam.py

This is a continuation experiment initialized from the clean CBAM checkpoint.
It does NOT overwrite existing CBAM/baseline checkpoints or evaluate the test set.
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
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, recall_score
from torch import nn
from torch.utils.data import DataLoader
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
OUT = ROOT / 'results_msfe_cbam'
CHECKPOINT = ROOT / 'models/msfe_cbam_best.pth'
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
    train_loader = DataLoader(
        SkinDataset(train, str(images_dir), train_transform), batch_size=BATCH_SIZE,
        shuffle=True, num_workers=NUM_WORKERS, pin_memory=(device.type == 'cuda'))
    val_loader = DataLoader(
        SkinDataset(val, str(images_dir), eval_transform), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=(device.type == 'cuda'))

    y_train = train.dx.map(LABEL_MAP).to_numpy()
    weights = compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=y_train)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device),
        label_smoothing=0.1)
    model = EfficientNetB4MSFECBAM(cbam_checkpoint=str(CBAM_CHECKPOINT)).to(device)
    optimizer = torch.optim.AdamW([
    {"params": model.backbone.parameters(), "lr": 1e-5},
    {"params": model.msfe.parameters(), "lr": 1e-4},
    {"params": model.cbam.parameters(), "lr": 1e-5},
])
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    best_val_acc = -1.0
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
        history.append({'epoch': epoch, 'train_loss': train_sum/total,
                        'val_loss': val_loss, 'val_accuracy': val_acc,
                        'val_melanoma_recall': melanoma_recall})
        pd.DataFrame(history).to_csv(OUT / 'training_history.csv', index=False)
        print(f'Epoch {epoch}/{EPOCHS} | train loss={train_sum/total:.4f} | '
              f'val loss={val_loss:.4f} | val accuracy={val_acc:.4%} | '
              f'val melanoma recall={melanoma_recall:.4%}', flush=True)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), CHECKPOINT)
            np.savetxt(OUT / 'best_val_confusion_matrix.csv', cm, fmt='%d', delimiter=',')
            print('Saved models/msfe_cbam_best.pth', flush=True)

    print(f'Best validation accuracy: {best_val_acc:.4%}')
    print('Test set NOT evaluated. This model was initialized from a trained CBAM model.')
    print('For an MSFE-only ablation, train both models from identical initial conditions.')


if __name__ == '__main__':
    main()
