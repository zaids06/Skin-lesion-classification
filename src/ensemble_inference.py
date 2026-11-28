"""Inference for the frozen three-class HAM10000 DenseNet121 + MSFE-CBAM ensemble.

Matches scripts/evaluate_frozen_ensemble_test.py exactly in model construction,
preprocessing, equal ensemble weights and validation-selected score multipliers.
The returned adjusted values are *decision scores*, NOT calibrated probabilities.
Neither model is trained or tuned here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import densenet121

from src.model_msfe_cbam import EfficientNetB4MSFECBAM

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ("Benign", "Non-melanoma", "Melanoma")
DENSE_WEIGHT = 0.5
MSFE_WEIGHT = 0.5
BOOSTS = np.asarray([1.0, 2.0, 2.5], dtype=np.float64)
DENSE_PATH = PROJECT_ROOT / "models" / "densenet121_300_best.pth"
MSFE_PATH = PROJECT_ROOT / "models" / "msfe_cbam_balanced_best.pth"


class FrozenSkinLesionEnsemble:
    def __init__(self, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        for checkpoint in (DENSE_PATH, MSFE_PATH):
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"Required FINAL ensemble checkpoint not found: {checkpoint}. "
                    "Do not substitute models/best.pth or cbam_best.pth."
                )

        dense = densenet121(weights=None)
        dense.classifier = nn.Linear(dense.classifier.in_features, 3)
        dense.load_state_dict(
            torch.load(DENSE_PATH, map_location="cpu", weights_only=True), strict=True
        )
        self.dense = dense.to(self.device).eval()

        # As in the frozen evaluation script. This class internally creates
        # EfficientNet-B4 before loading the FULL fine-tuned checkpoint.
        msfe = EfficientNetB4MSFECBAM(cbam_checkpoint=None)
        msfe.load_state_dict(
            torch.load(MSFE_PATH, map_location="cpu", weights_only=True), strict=True
        )
        self.msfe = msfe.to(self.device).eval()

        self.dense_transform = transforms.Compose([
            transforms.Resize((300, 300)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.msfe_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict:
        """Return the selected class and normalized *adjusted decision scores*.

        Normalizing adjusted scores makes them convenient to display but does
        not make them calibrated probabilities. The argmax is unchanged.
        """
        img = image.convert("RGB")
        xd = self.dense_transform(img).unsqueeze(0).to(self.device)
        xm = self.msfe_transform(img).unsqueeze(0).to(self.device)
        pd = torch.softmax(self.dense(xd).float(), dim=1)[0].cpu().numpy()
        pm = torch.softmax(self.msfe(xm).float(), dim=1)[0].cpu().numpy()
        combined = DENSE_WEIGHT * pd + MSFE_WEIGHT * pm
        adjusted = np.asarray(combined, dtype=np.float64) * BOOSTS
        if not np.isfinite(adjusted).all() or adjusted.sum() <= 0:
            raise RuntimeError("Invalid model decision scores")
        scores = adjusted / adjusted.sum()
        predicted_class = int(np.argmax(adjusted))
        return {
            "class_index": predicted_class,
            "class_name": CLASS_NAMES[predicted_class],
            "adjusted_scores": scores,
            "raw_combined_probs": np.asarray(combined, dtype=np.float64),
            "densenet_probs": pd,
            "msfe_probs": pm,
            "device": str(self.device),
        }
