"""Genuine Grad-CAM for the DenseNet121 branch of the frozen HAM10000 ensemble.

Save as E:\\skin_lesion_project\\scripts\\generate_gradcam_final_ensemble_dense_branch.py
Run from E:\\skin_lesion_project (CMD):
    python scripts\\generate_gradcam_final_ensemble_dense_branch.py --class-index 2

The target is the final ensemble's predicted class. Grad-CAM gradients are
computed on the DenseNet121 branch logit, NOT the combined ensemble decision
score. Uses only validation images and existing frozen checkpoints.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import densenet121

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model_msfe_cbam import EfficientNetB4MSFECBAM

CLASSES = ('Benign', 'Non-melanoma', 'Melanoma')
LABEL_MAP = {'nv':0, 'bkl':0, 'df':0, 'vasc':0, 'bcc':1, 'akiec':1, 'mel':2}
VAL_CSV = ROOT / 'results_cbam_clean' / 'val_split.csv'
IMAGES = ROOT / 'data' / 'raw' / 'images'
DENSE_CKPT = ROOT / 'models' / 'densenet121_300_best.pth'
MSFE_CKPT = ROOT / 'models' / 'msfe_cbam_balanced_best.pth'
BOOST = torch.tensor([1.0, 2.0, 2.5])
OUT_ROOT = ROOT / 'results_ensemble_explainability'


def get_example(class_index, image_id):
    df = pd.read_csv(VAL_CSV)
    required = {'image_id', 'dx', 'lesion_id'}
    if not required.issubset(df.columns):
        raise ValueError(f'Validation CSV missing columns {required - set(df.columns)}')
    labels = df.dx.map(LABEL_MAP)
    if labels.isna().any():
        raise ValueError('Unexpected diagnosis in validation CSV')
    if image_id:
        chosen = df.loc[df.image_id.astype(str) == image_id]
    else:
        chosen = df.loc[labels == class_index].head(1)
    if len(chosen) != 1:
        raise ValueError('Image ID must occur exactly once in the validation split')
    row = chosen.iloc[0]
    for ext in ('.jpg', '.jpeg', '.png', '.JPG'):
        f = IMAGES / (str(row.image_id) + ext)
        if f.is_file():
            return str(row.image_id), int(LABEL_MAP[row.dx]), Image.open(f).convert('RGB')
    raise FileNotFoundError(f'Image not found: {row.image_id} under {IMAGES}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--class-index', type=int, choices=(0,1,2), default=2)
    ap.add_argument('--image-id', type=str, help='Image ID belonging to saved validation split')
    args = ap.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    for p in (VAL_CSV, DENSE_CKPT, MSFE_CKPT):
        if not p.is_file():
            raise FileNotFoundError(p)

    image_id, actual_label, img = get_example(args.class_index, args.image_id)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using:', device, '| validation image:', image_id, flush=True)

    dense = densenet121(weights=None)
    dense.classifier = nn.Linear(dense.classifier.in_features, 3)
    dense.load_state_dict(torch.load(DENSE_CKPT, map_location='cpu', weights_only=True), strict=True)
    dense.to(device).eval()
    msfe = EfficientNetB4MSFECBAM(cbam_checkpoint=None)
    msfe.load_state_dict(torch.load(MSFE_CKPT, map_location='cpu', weights_only=True), strict=True)
    msfe.to(device).eval()

    tf_dense = transforms.Compose([
        transforms.Resize((300,300)), transforms.ToTensor(),
        transforms.Normalize((0.485,0.456,0.406), (0.229,0.224,0.225)),
    ])
    tf_msfe = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
    xd = tf_dense(img).unsqueeze(0).to(device)
    xm = tf_msfe(img).unsqueeze(0).to(device)

    # Identify ensemble-selected target without creating gradients.
    with torch.inference_mode():
        pd = dense(xd).softmax(dim=1)
        pm = msfe(xm).softmax(dim=1)
        uncalibrated_scores = (0.5*pd + 0.5*pm) * BOOST.to(device)
        pred = int(uncalibrated_scores.argmax(dim=1).item())
    # Free MSFE GPU memory before DenseNet gradient pass.
    msfe.cpu()
    del msfe, xm, pd, pm
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print('True category:', CLASSES[actual_label], '| ensemble prediction:', CLASSES[pred], flush=True)

    captured_activations, captured_gradients = [], []
    def capture(_module, _inputs, output):
        captured_activations.append(output.detach().clone())
        output.register_hook(lambda grad: captured_gradients.append(grad.detach().clone()))

    # DenseNet121's final spatial feature map, prior to pooling.
    hook = dense.features.norm5.register_forward_hook(capture)
    try:
        dense.zero_grad(set_to_none=True)
        logits = dense(xd)
        logits[0, pred].backward()
    finally:
        hook.remove()
    if len(captured_activations) != 1 or len(captured_gradients) != 1:
        raise RuntimeError('Expected exactly one activation map and gradient map')
    feats, grads = captured_activations[0], captured_gradients[0]
    weights = grads.mean(dim=(2,3), keepdim=True)
    cam = torch.relu((weights * feats).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(300,300), mode='bilinear', align_corners=False)[0,0]
    cam = cam - cam.min()
    cam = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()

    image = np.asarray(img.resize((300,300)), dtype=np.uint8)
    out_dir = OUT_ROOT / image_id
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(image); ax[0].set_title('Original validation image')
    ax[1].imshow(cam, cmap='jet', vmin=0, vmax=1); ax[1].set_title('DenseNet121 Grad-CAM')
    ax[2].imshow(image); ax[2].imshow(cam, cmap='jet', vmin=0, vmax=1, alpha=0.4)
    ax[2].set_title(f'Overlay: {CLASSES[pred]}')
    for a in ax: a.axis('off')
    fig.suptitle('Grad-CAM of DenseNet121 branch (ensemble-selected class)', fontsize=12)
    fig.tight_layout()
    destination = out_dir / 'gradcam_densenet121_branch.png'
    fig.savefig(destination, dpi=300, bbox_inches='tight')
    plt.close(fig)
    (out_dir / 'gradcam_metadata.json').write_text(json.dumps({
        'image_id':image_id, 'dataset_split':'validation',
        'actual_class':CLASSES[actual_label], 'ensemble_predicted_class':CLASSES[pred],
        'gradcam_explains':'DenseNet121 branch logit for ensemble-selected class',
        'not_entire_ensemble':True,
        'target_layer':'dense.features.norm5',
    }, indent=2), encoding='utf-8')
    print('Saved genuine gradient-based CAM to:', destination, flush=True)

if __name__ == '__main__':
    main()
