"""Prepare a paper-aligned ISIC 2017 Task 3 (classification) benchmark.

Run from E:\\skin_lesion_project:
  python scripts\\prepare_isic2017_benchmark.py

Official downloads (download manually before running):
  https://isic-archive.s3.amazonaws.com/challenges/2017/ISIC-2017_Training_Data.zip
  https://isic-archive.s3.amazonaws.com/challenges/2017/ISIC-2017_Training_Part3_GroundTruth.csv

Place both files in E:\\skin_lesion_project\\data\\isic2017\\.
This script extracts the 2000 JPEGs if necessary, verifies diagnosis labels,
creates 70/30 class-wise paper-style train/test splits, and a validation subset
inside training for model development. It DOES NOT train or evaluate any model.

IMPORTANT: The original paper uses a class-wise 'first 70%/remaining 30%'
split and fivefold cross-validation. We follow the documented class proportions
and CSV ordering, but do not claim to reconstruct the authors' exact sample
identities or cross-validation folds. The original 2000-image classification
release does not contain authoritative patient/lesion group IDs; this script
verifies image-ID disjointness but NOT patient/lesion disjointness.

No existing HAM10000 output is modified. Do not initialize benchmark training
from HAM10000-trained checkpoints without checking for dataset overlap.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data' / 'isic2017'
ZIP = BASE / 'ISIC-2017_Training_Data.zip'
LABELS = BASE / 'ISIC-2017_Training_Part3_GroundTruth.csv'
IMAGE_DIR = BASE / 'images'
OUT = ROOT / 'results_isic2017' / 'splits'
SEED = 42
EXPECTED = {0: 1372, 1: 254, 2: 374}
CLASS_NAMES = {0: 'Nevus', 1: 'Seborrheic keratosis', 2: 'Melanoma'}
IMAGE_RE = re.compile(r'^ISIC_\d{7}\.jpe?g$', re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_ground_truth() -> pd.DataFrame:
    if not LABELS.is_file():
        raise FileNotFoundError(
            f'Missing ground truth CSV: {LABELS}\n'
            'Download ISIC-2017_Training_Part3_GroundTruth.csv from the official ISIC 2017 Task 3 page.'
        )
    raw = pd.read_csv(LABELS)
    columns = {str(k).strip().lower(): k for k in raw.columns}
    if 'image_id' not in columns:
        raise ValueError(f'CSV lacks image_id. Found columns: {list(raw.columns)}')
    mel_col = next((v for k, v in columns.items() if k == 'melanoma'), None)
    sk_col = next((v for k, v in columns.items() if k in {'seborrheic_keratosis', 'seborrheic keratosis'}), None)
    if mel_col is None or sk_col is None:
        raise ValueError(f'Expected melanoma and seborrheic_keratosis columns; found {list(raw.columns)}')
    if raw[columns['image_id']].isna().any():
        raise ValueError('Ground truth contains missing image IDs')
    ids = raw[columns['image_id']].astype(str).str.strip()
    if ids.duplicated().any():
        raise ValueError('Duplicate image IDs found in the ground truth')
    if not ids.str.fullmatch(r'ISIC_\d{7}').all():
        raise ValueError('Unexpected image ID format in CSV')
    mel = pd.to_numeric(raw[mel_col], errors='raise')
    sk = pd.to_numeric(raw[sk_col], errors='raise')
    if not (mel.isin([0, 1]).all() and sk.isin([0, 1]).all()):
        raise ValueError('Ground truth label columns must contain only 0 or 1')
    if ((mel + sk) > 1).any():
        raise ValueError('Some images are marked as both melanoma and seborrheic keratosis')
    label = np.where(mel.to_numpy() == 1, 2, np.where(sk.to_numpy() == 1, 1, 0))
    frame = pd.DataFrame({'image_id': ids, 'label': label.astype(int)})
    actual = frame['label'].value_counts().to_dict()
    if len(frame) != 2000 or actual != EXPECTED:
        raise ValueError(f'Unexpected ISIC 2017 dataset: {len(frame)} rows, counts {actual}; expected {EXPECTED}')
    return frame


def detect_images() -> dict[str, Path]:
    existing: dict[str, Path] = {}
    if BASE.exists():
        for path in BASE.rglob('ISIC_*.jpg'):
            if path.is_file() and IMAGE_RE.fullmatch(path.name):
                image_id = path.stem
                if image_id in existing:
                    raise ValueError(f'Duplicate image ID in extracted files: {image_id}')
                existing[image_id] = path.resolve()
    if len(existing) == 2000:
        print('Found all 2000 extracted JPEG files. Extraction skipped.')
        return existing
    if existing:
        print(f'Found {len(existing)} extracted images; will check ZIP for missing images.')
    if not ZIP.is_file():
        raise FileNotFoundError(
            f'Found only {len(existing)} JPEG files and no archive: {ZIP}\n'
            'Download ISIC-2017_Training_Data.zip, or extract all 2000 images under data\\isic2017.'
        )
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as zf:
        members = [i for i in zf.infolist() if not i.is_dir() and IMAGE_RE.fullmatch(Path(i.filename).name)]
        names = [Path(i.filename).stem for i in members]
        if len(members) != 2000 or len(set(names)) != 2000:
            raise ValueError(f'Unexpected ZIP contents: {len(members)} JPEG files / {len(set(names))} unique IDs (expected 2000)')
        need_size = sum(x.file_size for x in members if Path(x.filename).stem not in existing)
        disk_free = shutil.disk_usage(BASE).free
        if disk_free < need_size + 512 * 1024 * 1024:
            raise OSError(f'Not enough free disk space for extracted images ({need_size / 1e9:.1f} GB needed).')
        for index, info in enumerate(members, start=1):
            image_id = Path(info.filename).stem
            if image_id in existing:
                continue
            output = IMAGE_DIR / f'{image_id}.jpg'
            if output.exists():
                continue
            with zf.open(info) as src, output.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            existing[image_id] = output.resolve()
            if index % 250 == 0:
                print(f'Extracted/verified {index}/2000 images', flush=True)
    return existing


def write_split(df: pd.DataFrame, name: str) -> None:
    output = OUT / name
    df[['image_id', 'label', 'image_path']].to_csv(output, index=False)
    counts = df['label'].value_counts().reindex([0, 1, 2], fill_value=0).to_dict()
    print(f'{name}: total={len(df)}, counts [Nevus, SK, Melanoma]={[counts[k] for k in [0, 1, 2]]}')


def main():
    print('Preparing ISIC 2017 Task 3 benchmark (no training or testing).', flush=True)
    df = read_ground_truth()
    paths = detect_images()
    assert set(df.image_id) == set(paths), (
        f'Image ID mismatch: CSV-only={len(set(df.image_id) - set(paths))}, image-only={len(set(paths) - set(df.image_id))}'
    )
    df['image_path'] = df.image_id.map(lambda i: str(paths[i]))

    train_pieces, test_pieces = [], []
    # Class-wise first 70% in official CSV row ordering, as described in paper.
    for label in (0, 1, 2):
        group = df.loc[df.label == label].copy()
        cut = round(0.70 * len(group))
        train_pieces.append(group.iloc[:cut])
        test_pieces.append(group.iloc[cut:])
    paper_train = pd.concat(train_pieces, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
    paper_test = pd.concat(test_pieces, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
    fit, validation = train_test_split(paper_train, test_size=0.20, random_state=SEED, stratify=paper_train.label)
    fit = fit.reset_index(drop=True)
    validation = validation.reset_index(drop=True)

    sets = [set(x.image_id) for x in (fit, validation, paper_test)]
    assert all(not (sets[i] & sets[j]) for i in range(3) for j in range(i + 1, 3))
    assert len(set(df.image_id)) == sum(map(len, sets))
    assert len(paper_train) == 1400 and len(paper_test) == 600
    assert len(fit) == 1120 and len(validation) == 280
    OUT.mkdir(parents=True, exist_ok=True)
    write_split(paper_train, 'paper_70pct_train.csv')
    write_split(fit, 'train_fit.csv')
    write_split(validation, 'validation_for_selection.csv')
    write_split(paper_test, 'locked_30pct_test_DO_NOT_TUNE.csv')

    overlap = None
    ham_csv = ROOT / 'data' / 'raw' / 'metadata' / 'HAM10000_metadata.csv'
    if ham_csv.exists():
        ham = pd.read_csv(ham_csv, usecols=['image_id'])
        overlap_ids = sorted(set(df.image_id) & set(ham.image_id.astype(str)))
        overlap = len(overlap_ids)
        print(f'Exact ISIC image-ID overlap with HAM10000 metadata: {overlap}')
        if overlap:
            print('WARNING: exact image ID overlap detected. Do not use HAM-trained weights for this benchmark.')
        print('NOTE: Zero matching IDs cannot rule out visually duplicate images across datasets.')

    meta = {
        'dataset': 'ISIC 2017 Task 3 training release',
        'classes': CLASS_NAMES,
        'full_counts': EXPECTED,
        'official_ground_truth_sha256': sha256_file(LABELS),
        'protocol': 'class-wise first 70%/last 30% of official ground-truth CSV; within first 70%, stratified 80/20 train/val with seed=42',
        'train_70pct_n': len(paper_train),
        'train_fit_n': len(fit),
        'validation_selection_n': len(validation),
        'locked_test_n': len(paper_test),
        'exact_image_id_overlap_with_ham10000': overlap,
        'limitations': [
            'Not necessarily the exact author sample IDs or 5-fold selection procedure.',
            'No lesion/patient grouping IDs in the task-3 ground truth; image-disjoint only.',
            'Do NOT initialize models from HAM10000-trained checkpoints without extra overlap audit.',
            'The locked paper-style test must only be evaluated after all model and hyperparameters are frozen.',
        ]
    }
    (OUT / 'benchmark_manifest.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('\nPASS: ISIC 2017 images and labels verified, splits written, test still untouched.')
    print('Next: train paper baseline DenseNet121 features + 2-stage RF using TRAIN/CV only.')
    print('Output folder:', OUT)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
