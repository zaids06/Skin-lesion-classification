"""One-time, frozen, lesion-disjoint test of the validation-selected two-model ensemble.

Place in E:\\skin_lesion_project\\scripts and run from project root:
    python scripts\\evaluate_frozen_ensemble_test.py

PRIMARY RULE (preselected on validation, NEVER retune using test):
  DenseNet121-300 50% + MSFE-CBAM-224 50%; class score multipliers (1, 2.0, 2.5).

No training, no checkpoint changes, no test-time optimization. Stops if a prior
output directory exists. This evaluates one previously frozen model/rule only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import densenet121

from src.dataset import SkinDataset, LABEL_MAP
from src.model_msfe_cbam import EfficientNetB4MSFECBAM

SPLITS = ROOT / "results_cbam_clean"
DENSE_CHECKPOINT = ROOT / "models" / "densenet121_300_best.pth"
MSFE_CHECKPOINT = ROOT / "models" / "msfe_cbam_balanced_best.pth"
DENSE_VAL_PROBS = ROOT / "results_densenet121_300" / "threshold_tuning" / "validation_predictions.csv"
MSFE_VAL_PROBS = ROOT / "results_msfe_cbam_balanced" / "threshold_tuning" / "validation_predictions.csv"
IMAGES = ROOT / "data" / "raw" / "images"
OUTPUT = ROOT / "results_ensemble_frozen_test"

# Pre-committed validation-selected setting. Do not change after viewing test.
DENSE_WEIGHT = 0.5
MSFE_WEIGHT = 0.5
BOOSTS = np.array([1.0, 2.0, 2.5], dtype=np.float64)
PROB_COLS = ["prob_benign", "prob_nonmelanoma", "prob_melanoma"]
EXPECTED_VAL_CM = np.array([[1009, 61, 147], [11, 138, 7], [29, 14, 113]])
EXPECTED_COUNTS = {"train": 6959, "val": 1529, "test": 1527}
CLASS_NAMES = ["Benign", "Non-melanoma", "Melanoma"]


def check_splits():
    dfs = {}
    for split, n in EXPECTED_COUNTS.items():
        path = SPLITS / f"{split}_split.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        df = pd.read_csv(path)
        if len(df) != n:
            raise ValueError(f"{split} count differs: {len(df)} vs expected {n}")
        needed = {"lesion_id", "image_id", "dx"}
        if not needed.issubset(df.columns):
            raise ValueError(f"{path} missing columns {needed - set(df.columns)}")
        if df[list(needed)].isna().any().any() or df.image_id.duplicated().any():
            raise ValueError(f"{path}: null or duplicate identifiers")
        if df.dx.map(LABEL_MAP).isna().any():
            raise ValueError(f"{path}: class labels don't match the project mapping")
        dfs[split] = df
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        for field in ["lesion_id", "image_id"]:
            if set(dfs[a][field]) & set(dfs[b][field]):
                raise ValueError(f"{field} overlaps between {a} and {b}")
    print("PASS: 6959/1529/1527 samples; lesion and image IDs disjoint.")
    return dfs["test"]


def read_saved_validation_probs(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing validation predictions: {path}")
    df = pd.read_csv(path)
    if not {"image_id", "true_label", *PROB_COLS}.issubset(df.columns):
        raise ValueError(f"{path}: expected columns missing")
    if df.image_id.isna().any() or df.image_id.duplicated().any():
        raise ValueError(f"{path}: duplicate/missing image IDs")
    p = df[PROB_COLS].to_numpy(dtype=np.float64)
    if not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(axis=1), 1, atol=1e-4):
        raise ValueError(f"Invalid probability scores in {path}")
    return df


def check_frozen_validation_rule():
    a = read_saved_validation_probs(DENSE_VAL_PROBS)
    b = read_saved_validation_probs(MSFE_VAL_PROBS)
    val = pd.read_csv(SPLITS / "val_split.csv")
    ids = val.image_id.tolist()
    if len(a) != len(ids) or len(b) != len(ids) or set(ids) != set(a.image_id) or set(ids) != set(b.image_id):
        raise ValueError("Saved model validation predictions do not match the validation split")
    a = a.set_index("image_id").loc[ids]
    b = b.set_index("image_id").loc[ids]
    expected_y = val.dx.map(LABEL_MAP).to_numpy(dtype=int)
    if not np.array_equal(a.true_label.to_numpy(), expected_y) or not np.array_equal(b.true_label.to_numpy(), expected_y):
        raise ValueError("Saved validation labels disagree with the dataset split")
    ensemble_p = DENSE_WEIGHT * a[PROB_COLS].to_numpy() + MSFE_WEIGHT * b[PROB_COLS].to_numpy()
    pred = np.argmax(ensemble_p * BOOSTS, axis=1)
    cm = confusion_matrix(expected_y, pred, labels=[0, 1, 2])
    if not np.array_equal(cm, EXPECTED_VAL_CM):
        raise RuntimeError(f"Validation sanity check FAILED. Stop before test.\nExpected:\n{EXPECTED_VAL_CM}\nGot:\n{cm}")
    recalls = cm.diagonal() / cm.sum(axis=1)
    print(f"PASS: frozen ensemble reproduces validation BMA={recalls.mean():.2%} ")
    print("      with DenseNet=0.5, MSFE=0.5 and boosts [1.0, 2.0, 2.5].")
    print("      Sanity check uses saved VALIDATION scores only.\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def predict_probs(model, df, tfm, device, batch_size):
    dataset = SkinDataset(df, str(IMAGES), tfm)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=(device.type == "cuda"))
    got_y, got_p = [], []
    model = model.to(device).eval()
    with torch.inference_mode():
        for x, y in loader:
            logits = model(x.to(device).float())
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite model outputs; abort")
            got_y.extend(y.tolist())
            got_p.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.asarray(got_y, dtype=int), np.concatenate(got_p)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Test output already exists: {OUTPUT}. Don't rerun/test-tune; preserve results.")
    for ckpt in [DENSE_CHECKPOINT, MSFE_CHECKPOINT]:
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
    if not IMAGES.is_dir():
        raise FileNotFoundError(f"Missing image directory: {IMAGES}")

    test = check_splits()
    check_frozen_validation_rule()  # fails before test if wrong ensemble conditions
    expected_y = test.dx.map(LABEL_MAP).to_numpy(dtype=int)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating FROZEN ensemble ONCE on {len(test)} test images; device={device}")
    print("The test labels will NOT be used to adjust any weight, threshold or checkpoint.\n")

    dense = densenet121(weights=None)
    dense.classifier = nn.Linear(dense.classifier.in_features, 3)
    dense.load_state_dict(torch.load(DENSE_CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
    tf_dense = transforms.Compose([
        transforms.Resize((300, 300)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    yd, pdense = predict_probs(dense, test, tf_dense, device, 2)
    del dense
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("DenseNet121 test probabilities computed.")

    msfe = EfficientNetB4MSFECBAM(cbam_checkpoint=None)
    msfe.load_state_dict(torch.load(MSFE_CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
    tf_msfe = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    ym, pmsfe = predict_probs(msfe, test, tf_msfe, device, 4)
    del msfe
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("MSFE+CBAM test probabilities computed.")

    if not np.array_equal(expected_y, yd) or not np.array_equal(expected_y, ym):
        raise RuntimeError("Labels/order differ between test predictions and split CSV")
    if pdense.shape != (len(test), 3) or pmsfe.shape != (len(test), 3):
        raise RuntimeError("Unexpected probability shapes")
    probs = DENSE_WEIGHT * pdense + MSFE_WEIGHT * pmsfe
    predictions = np.argmax(probs * BOOSTS, axis=1)
    cm = confusion_matrix(expected_y, predictions, labels=[0, 1, 2])
    counts = cm.sum(axis=1)
    if (counts == 0).any():
        raise RuntimeError("A test class is empty; cannot compute BMA")
    rec = cm.diagonal() / counts
    acc = float(np.trace(cm) / cm.sum())
    bma = float(np.mean(rec))
    print("\n=== LOCKED FROZEN ENSEMBLE — INDEPENDENT TEST RESULTS ===")
    print(f"Accuracy: {acc:.2%} | Balanced accuracy (BMA): {bma:.2%}")
    for name, recall, n in zip(CLASS_NAMES, rec, counts):
        print(f"{name}: recall={recall:.2%}, support={n}")
    print(f"Melanoma --> benign errors: {cm[2, 0]}")
    print("Confusion matrix (rows actual, columns predicted; B/NM/M):\n", cm)

    OUTPUT.mkdir(parents=True, exist_ok=False)
    pred_df = pd.DataFrame({"image_id": test.image_id, "true_label": expected_y,
                            "prediction": predictions})
    for j, cname in enumerate(["benign", "nonmelanoma", "melanoma"]):
        pred_df[f"densenet_prob_{cname}"] = pdense[:, j]
        pred_df[f"msfe_prob_{cname}"] = pmsfe[:, j]
        pred_df[f"ensemble_prob_{cname}"] = probs[:, j]
    pred_df.to_csv(OUTPUT / "test_predictions.csv", index=False)
    np.savetxt(OUTPUT / "test_confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    results = {
        "evaluation": "One-time frozen ensemble independent test; no test-set tuning",
        "dataset": "HAM10000, lesion-disjoint 3-class grouping",
        "test_count": len(test),
        "settings_selected_on_validation": {"densenet_weight": DENSE_WEIGHT,
            "msfe_weight": MSFE_WEIGHT, "boosts": BOOSTS.tolist()},
        "checkpoints": {str(x.relative_to(ROOT)): sha256_file(x) for x in [DENSE_CHECKPOINT, MSFE_CHECKPOINT]},
        "test_accuracy": acc, "test_bma": bma,
        "test_class_recalls": dict(zip(CLASS_NAMES, map(float, rec))),
        "melanoma_as_benign": int(cm[2, 0]),
        "confusion_matrix": cm.tolist(),
    }
    (OUTPUT / "test_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved output:", OUTPUT)
    print("Do NOT retune thresholds or select a new model based on these test results.")


if __name__ == "__main__":
    main()
