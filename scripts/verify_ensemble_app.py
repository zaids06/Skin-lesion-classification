"""Smoketest of the Streamlit ensemble inference on a known validation image.

Does NOT touch held-out test split, train models, or modify saved checkpoints.
Run from project root: python scripts\verify_ensemble_app.py
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from src.ensemble_inference import FrozenSkinLesionEnsemble, CLASS_NAMES

IMAGE_ID = "ISIC_0026120"  # Previously used melanoma validation example


def main():
    images_dir = ROOT / "data" / "raw" / "images"
    candidates = [images_dir / (IMAGE_ID + ext) for ext in (".jpg", ".JPG", ".jpeg", ".png")]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Validation image not found: {IMAGE_ID} in {images_dir}")
    ensemble = FrozenSkinLesionEnsemble()
    output = ensemble.predict(Image.open(path).convert("RGB"))
    assert output["adjusted_scores"].shape == (3,)
    assert np.isfinite(output["adjusted_scores"]).all()
    assert np.isclose(output["adjusted_scores"].sum(), 1, atol=1e-6)
    print("Frozen ensemble app smoke test (VALIDATION image, not held-out test)")
    print("Image:", IMAGE_ID)
    print("Device:", output["device"])
    print("Predicted class:", output["class_name"])
    print("Normalized adjusted DECISION SCORES (not calibrated probabilities):")
    for name, score in zip(CLASS_NAMES, output["adjusted_scores"]):
        print(f"  {name}: {score:.4%}")
    print("Model 1 = DenseNet121 (300x300 ImageNet normalized)")
    print("Model 2 = EfficientNet-B4 MSFE-CBAM (224x224 unnormalized)")
    print("Frozen mixing weights = 0.5/0.5, boosts = [1.0, 2.0, 2.5]")
    if output["class_index"] != 2:
        raise RuntimeError("Prediction differs from saved explainability result (expected melanoma). Check weights and preprocessing.")
    print("PASS: validation example predicted melanoma, matching earlier explainability run.")


if __name__ == "__main__":
    main()
