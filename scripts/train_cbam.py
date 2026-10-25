"""Train EfficientNet-B4 + CBAM on a lesion-disjoint HAM10000 split.
Run from the project root: python scripts/train_cbam.py
The baseline and CBAM models must be compared using this identical split.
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
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from src.dataset import SkinDataset, LABEL_MAP
from src.model_cbam import EfficientNetB4CBAM

SEED = 42
EPOCHS = 20
BATCH_SIZE = 4  # conservative starting point for RTX 3060 6 GB
IMAGE_SIZE = 224
LR = 1e-4
NUM_WORKERS = 0  # reliable on Windows; tune later


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_splits(df):
    # Hold out 15% of lesions as test, then ~15% of the remaining lesions as validation.
    first = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    train_val_idx, test_idx = next(first.split(df, groups=df['lesion_id']))
    train_val = df.iloc[train_val_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)
    second = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=SEED)
    train_idx, val_idx = next(second.split(train_val, groups=train_val['lesion_id']))
    train = train_val.iloc[train_idx].reset_index(drop=True)
    val = train_val.iloc[val_idx].reset_index(drop=True)
    assert not (set(train.lesion_id) & set(val.lesion_id))
    assert not (set(train.lesion_id) & set(test.lesion_id))
    assert not (set(val.lesion_id) & set(test.lesion_id))
    return train, val, test


def evaluate(model, loader, criterion, device):
    model.eval()
    correct = count = 0
    loss_sum = 0.0
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            with torch.autocast(device_type=device.type, enabled=False):
                logits = model(images.float())
                loss = criterion(logits.float(), targets)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError("Non-finite validation output or loss detected")
            n = targets.size(0)
            loss_sum += float(loss.item()) * n
            correct += int((logits.argmax(1) == targets).sum().item())
            count += n
    return loss_sum / count, correct / count


def main():
    seed_all(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, flush=True)
    metadata = ROOT / 'data/raw/metadata/HAM10000_metadata.csv'
    images_dir = ROOT / 'data/raw/images'
    assert metadata.exists(), f'Missing metadata: {metadata}'
    assert images_dir.exists(), f'Missing images: {images_dir}'
    df = pd.read_csv(metadata)
    df = df[df['dx'].isin(LABEL_MAP)].reset_index(drop=True)
    assert df['lesion_id'].notna().all(), 'Missing lesion_id values'
    missing = [i for i in df.image_id if not (images_dir / (i + '.jpg')).exists()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing images, e.g. {missing[:3]}')
    train, val, test = build_splits(df)
    out = ROOT / 'results_cbam_clean'
    out.mkdir(exist_ok=True)
    for name, subset in [('train', train), ('val', val), ('test', test)]:
        subset.to_csv(out / f'{name}_split.csv', index=False)
        print(f'{name}: {len(subset)} images, {subset.lesion_id.nunique()} lesions, '
              f'classes={subset.dx.map(LABEL_MAP).value_counts().sort_index().to_dict()}')
    # Check each split contains all three classes.
    if any(set(part.dx.map(LABEL_MAP).unique()) != {0, 1, 2} for part in (train, val, test)):
        raise RuntimeError('A split is missing a class; adjust the seed before training.')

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
    train_loader = DataLoader(SkinDataset(train, str(images_dir), train_transform),
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              pin_memory=(device.type == 'cuda'))
    val_loader = DataLoader(SkinDataset(val, str(images_dir), eval_transform),
                            batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                            pin_memory=(device.type == 'cuda'))

    y_train = train.dx.map(LABEL_MAP).to_numpy()
    weights = compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=y_train)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device),
                                    label_smoothing=0.1)
    model = EfficientNetB4CBAM(checkpoint=None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    best_val_acc = -1.0
    history = []

    for epoch in range(EPOCHS):
        model.train()
        train_sum = 0.0
        total = 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_sum += loss.item() * targets.size(0)
            total += targets.size(0)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        history.append({'epoch': epoch+1, 'train_loss': train_sum/total,
                        'val_loss': val_loss, 'val_accuracy': val_acc})
        pd.DataFrame(history).to_csv(out / 'training_history.csv', index=False)
        print(f'Epoch {epoch+1}/{EPOCHS} | train loss={train_sum/total:.4f} '
              f'| val loss={val_loss:.4f} | val accuracy={val_acc:.4%}', flush=True)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ROOT / 'models/cbam_clean_best.pth')
            print('Saved models/cbam_clean_best.pth', flush=True)
    print(f'Best validation accuracy: {best_val_acc:.4%}')
    print('Test split reserved. Do not tune on the test set.')


if __name__ == '__main__':
    main()
