"""
calibrate.py — Compute the optimal anomaly threshold using the Youden J statistic.

Reads the full test set, computes scores, finds the threshold that maximises
(TPR - FPR), and saves it to threshold.json for use by inference.py and app.py.

Usage:
    python calibrate.py
    python calibrate.py --dataset path/to/mvtec --category hazelnut --memory-bank memory_bank.pt
"""

import os
import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, roc_auc_score
from tqdm import tqdm

import config
from dataset import MVTecDataset
from model import PatchCoreModel
from utils import compute_distance


def calibrate(dataset_path: str, category: str,
              memory_bank_path: str, device: str) -> float:
    """Finds and saves the optimal threshold. Returns the AUROC score."""
    print("Loading model and memory bank...")
    model = PatchCoreModel(backbone=getattr(config, 'BACKBONE', 'resnet18')).to(device)
    model.eval()

    if not os.path.exists(memory_bank_path):
        raise FileNotFoundError(
            f"Memory bank not found at '{memory_bank_path}'. Run train.py first."
        )
    memory_bank = torch.load(memory_bank_path, map_location=device, weights_only=True)

    test_dataset = MVTecDataset(dataset_path, category, is_train=False)
    test_loader  = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)

    print(f"Computing scores for {len(test_dataset)} test images...")
    scores, labels = [], []

    with torch.no_grad():
        for images, b_labels, _ in tqdm(test_loader, desc="Calibrating"):
            images = images.to(device)
            features, _ = model(images)
            features = F.normalize(features, p=2, dim=1)
            patch_distances = compute_distance(features, memory_bank, batch_size=1024)
            scores.append(patch_distances.max().item())
            labels.append(b_labels.item())

    scores = np.array(scores)
    labels = np.array(labels)

    if len(np.unique(labels)) < 2:
        print("ERROR: Need both good and defect images to calibrate.")
        return 0.0

    # Youden J statistic → optimal threshold
    fpr, tpr, thresholds = roc_curve(labels, scores)
    optimal_idx       = int(np.argmax(tpr - fpr))
    optimal_threshold = float(thresholds[optimal_idx])

    auroc = float(roc_auc_score(labels, scores))

    # Atomic-safe write to threshold.json
    payload = {"threshold": optimal_threshold, "auroc": auroc}
    tmp_path = "threshold.json.tmp"
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, "threshold.json")   # atomic on POSIX; best-effort on Windows

    print(f"\n{'='*46}")
    print(f"  Optimal Threshold : {optimal_threshold:.4f}")
    print(f"  AUROC             : {auroc:.4f}")
    print(f"{'='*46}")
    print("Saved → threshold.json")
    print(f"Tip: re-run inference.py — it will pick up the new threshold automatically.")

    return auroc


def main():
    parser = argparse.ArgumentParser(description="PatchCore-Lite Threshold Calibration")
    parser.add_argument("--dataset",     type=str, default=config.DATASET_PATH)
    parser.add_argument("--category",   type=str, default=config.CATEGORY)
    parser.add_argument("--memory-bank", type=str, default=config.MEMORY_BANK_PATH)
    args = parser.parse_args()

    print(f"Using device: {config.DEVICE}")
    calibrate(args.dataset, args.category, args.memory_bank, config.DEVICE)


if __name__ == "__main__":
    main()
