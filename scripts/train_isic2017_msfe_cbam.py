"""ISIC 2017 proposed model: ImageNet EfficientNet-B4 + MSFE + CBAM.

Copy to E:\\skin_lesion_project\\scripts\\train_isic2017_msfe_cbam.py
Run in the project virtualenv: python scripts\\train_isic2017_msfe_cbam.py

Uses only ISIC 2017 train_fit.csv (1120) for learning and
validation_for_selection.csv (280) for model selection. Does not open the
600-image locked test split and does not load HAM10000-trained weights.

This is an initial proposed-model experiment, NOT the paper baseline or a
completed MSFE ablation. An independent B4+CBAM control should subsequently
be trained from the same ImageNet initialization and splits.
"""
from __future__ import annotations

import hashlib
import json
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
from PIL import Image
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from src.model_msfe_cbam import EfficientNetB4MSFECBAM

SEED = 42
IMAGE_SIZE = 224       # same resolution as our ISIC2017 RF feature baseline
BATCH_SIZE = 2         # conservative for RTX 3060 6GB
ACCUM_STEPS = 2        # effective batch ~= 4
EPOCHS = 20
PATIENCE = 6
LR = 3e-5
WEIGHT_DECAY = 1e-4
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SPLITS = ROOT / 'results_isic2017' / 'splits'
TRAIN_CSV = SPLITS / 'train_fit.csv'
VAL_CSV = SPLITS / 'validation_for_selection.csv'
OUT = ROOT / 'results_isic2017' / 'proposed_msfe_cbam'
CHECKPOINT = ROOT / 'models' / 'isic2017_msfe_cbam_best.pth'
CLASS_NAMES = ('Nevus/other benign', 'Seborrheic keratosis', 'Melanoma')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_split(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing split: {path}; run prepare_isic2017_benchmark.py first')
    df = pd.read_csv(path)
    expected_columns = {'image_id', 'label', 'image_path'}
    if not expected_columns.issubset(df.columns):
        raise ValueError(f'Split {path} missing columns {expected_columns - set(df.columns)}')
    if df[['image_id', 'label', 'image_path']].isna().any().any() or not df.image_id.is_unique:
        raise ValueError(f'Missing values or duplicate image IDs in {path}')
    df['label'] = pd.to_numeric(df['label'], errors='raise').astype('int64')
    if set(df.label.unique()) != {0, 1, 2}:
        raise ValueError(f'Expected class IDs 0, 1, 2 in {path}')
    image_root = (ROOT / 'data' / 'isic2017').resolve()
    paths = []
    for image_id, name in zip(df.image_id, df.image_path):
        p = Path(str(name)).resolve()
        if not p.is_relative_to(image_root) or p.stem != image_id or not p.is_file():
            raise ValueError(f'Unexpected or missing image path for {image_id}: {p}')
        paths.append(p)
    return df, paths


class ISICDataset(Dataset):
    def __init__(self, df, paths, transform):
        self.ids = df.image_id.astype(str).tolist()
        self.labels = df.label.to_numpy(dtype=np.int64)
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as image:
            image = image.convert('RGB')
            x = self.transform(image)
        return x, int(self.labels[i])


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    true, pred, prob = [], [], []
    for images, labels in loader:
        # Full FP32 validation, as used in prior experiments.
        logits = model(images.to(device, non_blocking=True).float())
        if not torch.isfinite(logits).all():
            raise RuntimeError('Nonfinite validation logits')
        scores = torch.softmax(logits, dim=1).cpu().numpy()
        prob.append(scores)
        true.extend(labels.numpy().tolist())
        pred.extend(scores.argmax(1).tolist())
    probs = np.concatenate(prob, axis=0)
    cm = confusion_matrix(true, pred, labels=[0, 1, 2])
    recalls = np.diag(cm) / cm.sum(axis=1)
    acc = np.trace(cm) / cm.sum()
    bma = recalls.mean()
    return float(acc), float(bma), recalls, cm, np.asarray(true), probs


def main():
    seed_all(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if CHECKPOINT.exists() or OUT.exists():
        raise FileExistsError(
            f'Previous outputs found: {CHECKPOINT} or {OUT}. '
            'Preserving them; do not overwrite or delete an existing experiment.')

    train, train_paths = read_split(TRAIN_CSV)
    val, val_paths = read_split(VAL_CSV)
    if len(train) != 1120 or len(val) != 280:
        raise ValueError(f'Unexpected split sizes: train={len(train)}, val={len(val)}')
    if set(train.image_id) & set(val.image_id):
        raise ValueError('Training and validation images overlap')

    print(f'Device: {device} | Proposed ImageNet B4 + MSFE + CBAM ({IMAGE_SIZE}px)', flush=True)
    print('TRAIN=1120 | VALIDATION=280 | LOCKED TEST=600, NOT OPENED', flush=True)
    print('No HAM10000 checkpoint is used. ImageNet pretrained weights only.', flush=True)

    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    ds_train = ISICDataset(train, train_paths, train_tf)
    ds_val = ISICDataset(val, val_paths, eval_tf)
    counts = np.bincount(ds_train.labels, minlength=3)
    print('Train class counts [nevus/other benign, SK, melanoma]:', counts.tolist(), flush=True)
    weights = 1.0 / counts[ds_train.labels]
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double), num_samples=len(ds_train),
        replacement=True, generator=torch.Generator().manual_seed(SEED))
    loader_train = DataLoader(ds_train, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=0, pin_memory=(device.type == 'cuda'))
    loader_val = DataLoader(ds_val, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=(device.type == 'cuda'))

    # cbam_checkpoint=None is CRITICAL: it prevents loading the HAM10000 CBAM
    # checkpoint in our original module. The inherited backbone initializes
    # from ImageNet via src.model.get_model() instead.
    model = EfficientNetB4MSFECBAM(num_classes=3, cbam_checkpoint=None).to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)

    OUT.mkdir(parents=True, exist_ok=False)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        'model': 'EfficientNetB4MSFECBAM',
        'initialization': 'ImageNet pretrained, no HAM10000 checkpoint',
        'classes': list(CLASS_NAMES),
        'split_train': str(TRAIN_CSV.relative_to(ROOT)),
        'split_val': str(VAL_CSV.relative_to(ROOT)),
        'train_split_sha256': sha256(TRAIN_CSV),
        'val_split_sha256': sha256(VAL_CSV),
        'test_set': 'Not opened or evaluated',
        'seed': SEED, 'image_size': IMAGE_SIZE, 'normalization_mean': MEAN,
        'normalization_std': STD, 'batch_size': BATCH_SIZE,
        'gradient_accumulation': ACCUM_STEPS, 'learning_rate': LR,
        'label_smoothing': 0.05, 'patience': PATIENCE,
    }
    (OUT / 'experiment_config.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    train[['image_id', 'label']].to_csv(OUT / 'train_ids_labels.csv', index=False)
    val[['image_id', 'label']].to_csv(OUT / 'validation_ids_labels.csv', index=False)

    best = -1.0
    no_improve = 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_total = 0.0
        train_n = 0
        for step, (images, labels) in enumerate(loader_train, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                loss = loss_fn(logits.float(), labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite training loss on epoch {epoch}, step {step}')
            scaler.scale(loss / ACCUM_STEPS).backward()
            if step % ACCUM_STEPS == 0 or step == len(loader_train):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            train_total += float(loss.detach().item()) * len(labels)
            train_n += len(labels)

        acc, bma, recall, cm, truth, probs = validate(model, loader_val, device)
        history.append({
            'epoch': epoch, 'train_loss': train_total / train_n,
            'val_accuracy': acc, 'val_bma': bma,
            'val_nevus_recall': float(recall[0]),
            'val_sk_recall': float(recall[1]),
            'val_melanoma_recall': float(recall[2]),
        })
        pd.DataFrame(history).to_csv(OUT / 'training_history.csv', index=False)
        print(f'Epoch {epoch}/{EPOCHS} | train loss={train_total/train_n:.4f} | '
              f'val accuracy={acc:.2%} | val BMA={bma:.2%} | '
              f'melanoma recall={recall[2]:.2%}', flush=True)

        if bma > best + 1e-12:
            best = bma
            no_improve = 0
            torch.save(model.state_dict(), CHECKPOINT)
            np.savetxt(OUT / 'best_val_confusion_matrix.csv', cm, fmt='%d', delimiter=',')
            probs_df = pd.DataFrame(probs, columns=['p_nevus', 'p_sk', 'p_melanoma'])
            probs_df.insert(0, 'label', truth)
            probs_df.insert(0, 'image_id', val.image_id.tolist())
            probs_df.to_csv(OUT / 'best_validation_probabilities.csv', index=False)
            print(f'Saved checkpoint: {CHECKPOINT.relative_to(ROOT)}', flush=True)
        else:
            no_improve += 1
        if no_improve >= PATIENCE:
            print(f'Early stopping after {PATIENCE} epochs without BMA improvement.', flush=True)
            break

    print(f'BEST VALIDATION BMA: {best:.4%}', flush=True)
    print('TEST NOT EVALUATED. Do not tune using the locked ISIC2017 test set.', flush=True)
    print(f'Results: {OUT}', flush=True)


if __name__ == '__main__':
    main()
