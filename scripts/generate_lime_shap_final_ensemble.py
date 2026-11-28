"""Create genuine LIME and SHAP images for the FROZEN HAM10000 final ensemble.

Place this file at E:\\skin_lesion_project\\scripts\\generate_lime_shap_final_ensemble.py
From the project's activated .venv run:
    pip install lime shap scikit-image matplotlib pillow
    python scripts\\generate_lime_shap_final_ensemble.py --class-index 2

--class-index 0 = benign; 1 = non-melanoma; 2 = melanoma.
Uses ONE image selected from the existing validation split. Does not train, tune,
or touch the held-out test split. No clinical confidence/probability calibration claim.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import densenet121

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model_msfe_cbam import EfficientNetB4MSFECBAM

LABEL_MAP = {'nv': 0, 'bkl': 0, 'df': 0, 'vasc': 0,
             'bcc': 1, 'akiec': 1, 'mel': 2}
NAMES = ['Benign', 'Non-melanoma', 'Melanoma']
BOOSTS = np.array([1.0, 2.0, 2.5], dtype=np.float32)
DENSE_CKPT = ROOT / 'models' / 'densenet121_300_best.pth'
MSFE_CKPT = ROOT / 'models' / 'msfe_cbam_balanced_best.pth'
VAL_CSV = ROOT / 'results_cbam_clean' / 'val_split.csv'
IMAGES = ROOT / 'data' / 'raw' / 'images'
OUT_ROOT = ROOT / 'results_ensemble_explainability'


def make_models(device):
    for ckpt in (DENSE_CKPT, MSFE_CKPT):
        if not ckpt.is_file():
            raise FileNotFoundError(f'Expected frozen ensemble checkpoint not found: {ckpt}')
    dense = densenet121(weights=None)
    dense.classifier = nn.Linear(dense.classifier.in_features, 3)
    dense.load_state_dict(torch.load(DENSE_CKPT, map_location='cpu', weights_only=True), strict=True)
    dense = dense.to(device).eval()
    msfe = EfficientNetB4MSFECBAM(cbam_checkpoint=None)
    msfe.load_state_dict(torch.load(MSFE_CKPT, map_location='cpu', weights_only=True), strict=True)
    msfe = msfe.to(device).eval()
    tf_dense = transforms.Compose([
        transforms.Resize((300, 300)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    tf_msfe = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
    ])

    def predict_adjusted_scores(rgb_batch):
        """Return normalized adjusted *decision scores*, NOT calibrated probabilities."""
        rgb_batch = np.asarray(rgb_batch)
        if rgb_batch.ndim == 3:
            rgb_batch = rgb_batch[None, ...]
        outputs = []
        with torch.inference_mode():
            for image_array in rgb_batch:
                pil = Image.fromarray(np.clip(image_array, 0, 255).astype(np.uint8), 'RGB')
                xd = tf_dense(pil).unsqueeze(0).to(device)
                xm = tf_msfe(pil).unsqueeze(0).to(device)
                pd = dense(xd).float().softmax(1).cpu().numpy()[0]
                pm = msfe(xm).float().softmax(1).cpu().numpy()[0]
                raw_combined = 0.5 * pd + 0.5 * pm
                adjusted = raw_combined * BOOSTS
                outputs.append(adjusted / adjusted.sum())
        return np.stack(outputs, axis=0)

    return predict_adjusted_scores


def find_image(image_id):
    for extension in ('.jpg', '.JPG', '.jpeg', '.png'):
        path = IMAGES / f'{image_id}{extension}'
        if path.exists():
            return path
    raise FileNotFoundError(f'Image {image_id} not found in {IMAGES}')


def pick_validation_image(class_index, image_id=None):
    if not VAL_CSV.is_file():
        raise FileNotFoundError(f'Existing validation split missing: {VAL_CSV}')
    df = pd.read_csv(VAL_CSV)
    needed = {'image_id', 'dx', 'lesion_id'}
    if not needed.issubset(df.columns):
        raise ValueError(f'Validation split missing {needed - set(df.columns)}')
    mapped = df.dx.map(LABEL_MAP)
    if mapped.isna().any():
        raise ValueError('Unknown class labels found in validation CSV')
    if image_id:
        row = df.loc[df.image_id.astype(str) == str(image_id)]
        if len(row) != 1:
            raise ValueError('Requested image ID must appear exactly once in the existing VAL split')
        row = row.iloc[0]
    else:
        candidates = df.loc[mapped == class_index]
        if candidates.empty:
            raise ValueError(f'No validation examples in class {class_index}')
        row = candidates.iloc[0]
    return str(row.image_id), int(LABEL_MAP[row.dx]), find_image(str(row.image_id))


def plot_lime(original, predict_fn, pred, path, num_samples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from lime import lime_image
    from skimage.segmentation import mark_boundaries, slic

    explainer = lime_image.LimeImageExplainer(random_state=42)
    # Fixed, interpretable superpixel decomposition for reproducibility.
    segmentation_fn = lambda x: slic(x, n_segments=55, compactness=15, sigma=1,
                                     start_label=1, channel_axis=-1)
    explanation = explainer.explain_instance(
        original, predict_fn, top_labels=3, hide_color=0,
        num_samples=num_samples, batch_size=1, segmentation_fn=segmentation_fn,
    )
    out_img, mask = explanation.get_image_and_mask(
        pred, positive_only=True, num_features=8, hide_rest=False)
    marked = mark_boundaries(np.clip(out_img / 255.0, 0.0, 1.0), mask, color=(1, 1, 0))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    axes[0].imshow(original); axes[0].axis('off'); axes[0].set_title('Original dermoscopic image')
    axes[1].imshow(marked); axes[1].axis('off')
    axes[1].set_title(f'LIME — positive regions for {NAMES[pred]}')
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_shap(original, predict_fn, pred, path, max_evals):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import shap

    # Partition-style image masker produces locally perturbed images and
    # explains the *same* adjusted ensemble decision scores used by LIME.
    masker = shap.maskers.Image('blur(16,16)', original.shape)
    explainer = shap.Explainer(predict_fn, masker, output_names=NAMES,
                              algorithm='partition')
    values = explainer(original[None, ...], max_evals=max_evals, batch_size=1)
    arr = np.asarray(values.values)
    # Standard SHAP image output: [samples, height, width, channels, classes]
    if arr.ndim != 5 or arr.shape[0] != 1 or arr.shape[-1] != 3:
        raise RuntimeError(f'Unexpected SHAP shape {arr.shape}; expected (1,H,W,3,3). '
                           'Check installed SHAP version.')
    contributions = arr[0, ..., pred].sum(axis=-1)
    bound = max(float(np.percentile(np.abs(contributions), 99)), 1e-12)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    axes[0].imshow(original); axes[0].axis('off'); axes[0].set_title('Original dermoscopic image')
    axes[1].imshow(original, alpha=0.4)
    im = axes[1].imshow(contributions, cmap='coolwarm', vmin=-bound, vmax=bound, alpha=0.7)
    axes[1].axis('off'); axes[1].set_title(f'SHAP — contributions for {NAMES[pred]}')
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label='SHAP attribution')
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--class-index', type=int, choices=[0, 1, 2], default=2)
    parser.add_argument('--image-id', help='Specific image ID, MUST be in validation split')
    parser.add_argument('--lime-samples', type=int, default=250)
    parser.add_argument('--shap-evals', type=int, default=120)
    args = parser.parse_args()
    if args.lime_samples < 25 or args.shap_evals < 20:
        parser.error('For meaningful explanatory figures use >=25 LIME samples and >=20 SHAP evals.')
    torch.manual_seed(42)
    np.random.seed(42)
    image_id, true_label, path = pick_validation_image(args.class_index, args.image_id)
    # LIME/SHAP explanations are illustrations, not performance or calibration evaluations.
    rgb = np.asarray(Image.open(path).convert('RGB').resize((224, 224)), dtype=np.uint8)
    out_dir = OUT_ROOT / image_id
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_dir / 'original_validation_image.png')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Loading FROZEN models on', device, '| validation sample:', image_id, flush=True)
    predict_fn = make_models(device)
    decision_scores = predict_fn(rgb[None])[0]
    pred = int(decision_scores.argmax())
    print('True class:', NAMES[true_label], '| predicted class:', NAMES[pred], flush=True)
    print('Normalized adjusted decision scores (NOT calibrated probabilities):',
          decision_scores.round(4).tolist(), flush=True)
    print('Computing LIME...', flush=True)
    plot_lime(rgb, predict_fn, pred, out_dir / 'lime_final_ensemble.png', args.lime_samples)
    print('LIME saved. Computing SHAP...', flush=True)
    plot_shap(rgb, predict_fn, pred, out_dir / 'shap_final_ensemble.png', args.shap_evals)
    metadata = {'image_id': image_id, 'dataset_split': 'validation',
                'true_label': NAMES[true_label], 'predicted_label': NAMES[pred],
                'score_definition': 'normalized boosted ensemble decision scores; NOT calibrated probabilities',
                'densenet_weight': 0.5, 'msfe_cbam_weight': 0.5,
                'boosts': BOOSTS.tolist(), 'lime_num_samples': args.lime_samples,
                'shap_max_evals': args.shap_evals}
    with (out_dir / 'explanation_metadata.json').open('w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    print('\nSaved real LIME and SHAP visualizations to', out_dir, flush=True)
    print('These explanations use validation examples; no model retraining or test-set tuning.', flush=True)


if __name__ == '__main__':
    main()
