"""Fresh ImageNet-initialized DenseNet121 / 300px experiment.

Run from E:\\skin_lesion_project:
    python scripts\\train_b4_300_normalized.py

Purpose: change pretrained backbone (vs 300px EfficientNet-B4), while keeping
the same image size, class sampler, optimizer, loss and saved lesion-disjoint
splits. This model starts from ImageNet weights, not any HAM10000 checkpoint.

No independent test images are evaluated. Checkpoints selected by VALIDATION
balanced multiclass accuracy (macro-average of recalls).
"""
from __future__ import annotations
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
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.metrics import confusion_matrix

from src.dataset import SkinDataset, LABEL_MAP
from torchvision.models import densenet121, DenseNet121_Weights

SEED = 42
IMAGE_SIZE = 300
BATCH_SIZE = 2             # RTX 3060 6 GB: decrease to 1 if OOM
ACCUM_STEPS = 2           # effective batch size ~4
EPOCHS = 20
LR = 1e-4
NUM_WORKERS = 0          # Windows-compatible
PATIENCE = 6              # early stop if validation BMA does not improve
SPLITS = ROOT / 'results_cbam_clean'
IMAGES = ROOT / 'data' / 'raw' / 'images'
OUT = ROOT / 'results_densenet121_300'
CKPT = ROOT / 'models' / 'densenet121_300_best.pth'
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_splits():
    paths = [SPLITS / f'{name}_split.csv' for name in ('train', 'val', 'test')]
    if any(not p.is_file() for p in paths):
        raise FileNotFoundError(f'Missing at least one split CSV in {SPLITS}. Do NOT regenerate splits.')
    train, val, test = [pd.read_csv(p) for p in paths]
    for name, df in zip(('train', 'val', 'test'), (train, val, test)):
        for c in ('lesion_id', 'image_id', 'dx'):
            if c not in df or df[c].isna().any():
                raise ValueError(f'{name} missing values/column: {c}')
        if df['dx'].map(LABEL_MAP).isna().any():
            raise ValueError(f'Unknown diagnostic class in {name}')
        if df['image_id'].duplicated().any():
            raise ValueError(f'Duplicate image IDs in {name}')
    for a, b in ((train, val), (train, test), (val, test)):
        if not set(a['lesion_id']).isdisjoint(set(b['lesion_id'])):
            raise ValueError('Lesion-disjoint split verification failed')
        if not set(a['image_id']).isdisjoint(set(b['image_id'])):
            raise ValueError('Image-disjoint split verification failed')
    return train, val, test


def validate(model, loader, criterion, device):
    model.eval()
    y_true, y_pred = [], []
    total_loss = 0.0
    total_n = 0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # FP32 validation for stability (matches previous reported experiments).
            logits = model(x.float())
            loss = criterion(logits, y)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError('Non-finite validation output')
            y_true.extend(y.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
            total_n += len(y)
            total_loss += loss.item() * len(y)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    recalls = np.divide(cm.diagonal(), cm.sum(axis=1),
                        out=np.zeros(3, dtype=float), where=cm.sum(axis=1) != 0)
    acc = float(np.trace(cm) / cm.sum())
    bma = float(recalls.mean())
    return total_loss / total_n, acc, bma, recalls, cm


def main():
    seed_everything(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, '| Model: DenseNet121, 300px, ImageNet-normalized', flush=True)
    if not IMAGES.is_dir():
        raise FileNotFoundError(f'Missing images: {IMAGES}')
    if CKPT.exists() or OUT.exists():
        raise FileExistsError('Fresh experiment outputs already exist. Preserving them: '
                              f'{CKPT} / {OUT}. Rename or archive them before a new run.')
    train, val, test = get_splits()
    print(f'Lesion-disjoint splits: train={len(train)}, val={len(val)}, '
          f'test={len(test)} (TEST NOT EVALUATED)', flush=True)
    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    y_train = train['dx'].map(LABEL_MAP).to_numpy(dtype=np.int64)
    counts = np.bincount(y_train, minlength=3)
    if (counts == 0).any():
        raise ValueError('At least one training class is missing')
    weights = 1.0 / counts[y_train]
    sampler = WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=len(train), replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    print('Train class counts [Benign, Non-melanoma, Melanoma]:', counts.tolist(), flush=True)
    train_loader = DataLoader(SkinDataset(train, str(IMAGES), train_tf),
                              batch_size=BATCH_SIZE, sampler=sampler, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=(device.type == 'cuda'))
    val_loader = DataLoader(SkinDataset(val, str(IMAGES), val_tf),
                            batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=(device.type == 'cuda'))

    # Fresh ImageNet-initialized DenseNet121; no previous HAM10000 checkpoint loaded.
    model = densenet121(weights=DenseNet121_Weights.DEFAULT)
    model.classifier = nn.Linear(model.classifier.in_features, 3)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    OUT.mkdir(parents=True, exist_ok=False)
    train.to_csv(OUT / 'train_split.csv', index=False)
    val.to_csv(OUT / 'val_split.csv', index=False)
    history = []
    best_bma = -1.0
    stale = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss, running_n = 0.0, 0
        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                logits = model(x)
                loss = criterion(logits.float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite training loss on epoch {epoch}, batch {step}')
            scaler.scale(loss / ACCUM_STEPS).backward()
            if step % ACCUM_STEPS == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            running_loss += float(loss.detach().item()) * len(y)
            running_n += len(y)

        val_loss, acc, bma, recalls, cm = validate(model, val_loader, criterion, device)
        history.append({
            'epoch': epoch, 'train_loss': running_loss / running_n,
            'val_loss': val_loss, 'val_accuracy': acc, 'val_bma': bma,
            'val_benign_recall': float(recalls[0]),
            'val_nonmelanoma_recall': float(recalls[1]),
            'val_melanoma_recall': float(recalls[2]),
        })
        pd.DataFrame(history).to_csv(OUT / 'training_history.csv', index=False)
        print(f'Epoch {epoch}/{EPOCHS} | train loss={running_loss/running_n:.4f} | '
              f'val accuracy={acc:.2%} | val BMA={bma:.2%} | '
              f'melanoma recall={recalls[2]:.2%}', flush=True)
        if bma > best_bma + 1e-9:
            best_bma = bma
            stale = 0
            torch.save(model.state_dict(), CKPT)
            np.savetxt(OUT / 'best_val_confusion_matrix.csv', cm,
                       fmt='%d', delimiter=',')
            print(f'Saved: {CKPT.relative_to(ROOT)} (highest validation BMA)', flush=True)
        else:
            stale += 1
        if stale >= PATIENCE:
            print(f'Early stop after {PATIENCE} epochs without BMA improvement.', flush=True)
            break

    print(f'BEST VALIDATION BMA: {best_bma:.4%}', flush=True)
    print('TEST NOT EVALUATED. Model/thresholds need independent test evaluation later.', flush=True)

if __name__ == '__main__':
    main()
