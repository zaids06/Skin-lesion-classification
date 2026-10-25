"""Leakage-controlled baseline EfficientNet-B4 experiment.
Run from project root: python scripts/train_baseline_clean.py
Uses the EXACT split CSVs saved by train_cbam.py, but does not load any HAM10000-trained checkpoint.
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
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.utils.class_weight import compute_class_weight
from src.dataset import SkinDataset, LABEL_MAP
from src.model import get_model

SEED = 42
EPOCHS = 20
BATCH_SIZE = 4
IMAGE_SIZE = 224
NUM_WORKERS = 0
LR = 1e-4


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_splits():
    split_dir = ROOT / 'results_cbam'
    dfs = {}
    for split_name in ('train', 'val', 'test'):
        filename = split_dir / f'{split_name}_split.csv'
        if not filename.is_file():
            raise FileNotFoundError(f'Missing split: {filename}. Do not regenerate splits.')
        dfs[split_name] = pd.read_csv(filename)
    # Verify lesion and image disjointness.
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        assert set(dfs[a]['lesion_id']).isdisjoint(dfs[b]['lesion_id']), f'Lesion overlap: {a}/{b}'
        assert set(dfs[a]['image_id']).isdisjoint(dfs[b]['image_id']), f'Image overlap: {a}/{b}'
    metadata = pd.read_csv(ROOT / 'data/raw/metadata/HAM10000_metadata.csv')
    assert sum(len(d) for d in dfs.values()) == len(metadata), 'Split image count mismatch'
    assert set(pd.concat(dfs.values())['image_id']) == set(metadata['image_id']), 'Image IDs mismatch'
    return dfs



def run_validation(model, loader, loss_fn, device):
    model.eval()
    loss_total = 0.0
    correct = 0
    count = 0

    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            # Use float32 for validation
            with torch.autocast(
                device_type=device.type,
                enabled=False
            ):
                output = model(x.float())
                loss = loss_fn(output.float(), y)

            if not torch.isfinite(output).all():
                raise RuntimeError(
                    "Non-finite model outputs detected!"
                )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite validation loss detected!"
                )

            n = y.size(0)
            count += n
            correct += (output.argmax(1) == y).sum().item()
            loss_total += loss.item() * n

    return loss_total / count, correct / count



def main():
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, flush=True)
    splits = read_splits()
    images_dir = ROOT / 'data/raw/images'
    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)
    for name, df in splits.items():
        print(f'{name}: {len(df)} images; {df.lesion_id.nunique()} lesions', flush=True)

    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    train_loader = DataLoader(SkinDataset(splits['train'], str(images_dir), train_tf),
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              pin_memory=(device.type == 'cuda'))
    val_loader = DataLoader(SkinDataset(splits['val'], str(images_dir), val_tf),
                            batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                            pin_memory=(device.type == 'cuda'))

    class_weights = compute_class_weight('balanced', classes=np.array([0, 1, 2]),
                                         y=splits['train']['dx'].map(LABEL_MAP).to_numpy())
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.1)
    # Starts from public ImageNet weights; NEVER loads best.pth or baseline_original.pth.
    model = get_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    output_dir = ROOT / 'results_baseline_clean'
    output_dir.mkdir(exist_ok=True)
    best_accuracy = -1.
    log = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.
        samples = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                output = model(x)
                loss = loss_fn(output, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            n = y.size(0)
            running_loss += loss.item() * n
            samples += n
        val_loss, val_accuracy = run_validation(model, val_loader, loss_fn, device)
        log.append({'epoch': epoch, 'train_loss': running_loss / samples,
                    'val_loss': val_loss, 'val_accuracy': val_accuracy})
        pd.DataFrame(log).to_csv(output_dir / 'training_history.csv', index=False)
        print(f'Epoch {epoch}/{EPOCHS} | train loss={running_loss / samples:.4f} '
              f'| val loss={val_loss:.4f} | val accuracy={val_accuracy:.4%}', flush=True)
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), ROOT / 'models/baseline_clean_best.pth')
            print('Saved models/baseline_clean_best.pth', flush=True)
    print(f'Best baseline validation accuracy: {best_accuracy:.4%}', flush=True)
    print('Test set not evaluated. Keep it untouched until final comparison.', flush=True)


if __name__ == '__main__':
    main()
