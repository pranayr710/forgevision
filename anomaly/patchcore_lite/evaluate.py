"""
evaluate.py — Standalone evaluation script for the PatchCore-Lite anomaly detection pipeline.

Loads the trained model and memory bank, iterates over the full test dataset,
computes image-level and pixel-level anomaly scores, and reports the AUROC metrics.

Usage:
    python evaluate.py
    python evaluate.py --dataset dataset --category hazelnut
"""

import os
import json
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from PIL import Image
import torchvision.transforms.functional as TF

import config
from dataset import MVTecDataset
from model import PatchCoreModel
from utils import compute_distance, generate_heatmap


def evaluate(dataset_path, category, memory_bank_path, device):
    """Runs full test-set evaluation and returns the AUROC score."""

    # ── Load model ──────────────────────────────────────────────
    print("[1/3] Loading model and memory bank...")
    model = PatchCoreModel(backbone=getattr(config, 'BACKBONE', 'resnet18')).to(device)
    model.eval()

    if not os.path.exists(memory_bank_path):
        raise FileNotFoundError(
            f"Memory bank not found at '{memory_bank_path}'. Run train.py first."
        )
    memory_bank = torch.load(memory_bank_path, map_location=device)

    # ── Load test data ──────────────────────────────────────────
    test_dataset = MVTecDataset(dataset_path, category, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)

    if len(test_dataset) == 0:
        print("ERROR: No test images found. Check your dataset path.")
        return 0.0

    print(f"[2/3] Evaluating {len(test_dataset)} test images...")

    # ── Inference loop ──────────────────────────────────────────
    scores = []
    labels = []

    all_masks = []
    all_heatmaps = []

    with torch.no_grad():
        for images, b_labels, paths in tqdm(test_loader, desc="Testing"):
            images = images.to(device)

            # Extract features (identical to training pipeline)
            features, spatial_shape = model(images)

            # L2 normalize — must match training normalization
            features = F.normalize(features, p=2, dim=1)

            # Batched distance computation (OOM-safe)
            patch_distances = compute_distance(features, memory_bank, batch_size=1024)

            # Image-level score = maximum patch anomaly distance
            image_score = patch_distances.max().item()

            scores.append(image_score)
            labels.append(b_labels.item())

            # --- Pixel-Level AUROC Logic ---
            _, heatmap_blurred = generate_heatmap(
                patch_distances, spatial_shape,
                original_image_shape=(config.CROP_SIZE, config.CROP_SIZE)
            )

            path = paths[0]
            defect_type = path.split(os.sep)[-2]

            if b_labels.item() == 0:
                mask = np.zeros((config.CROP_SIZE, config.CROP_SIZE), dtype=np.uint8)
            else:
                img_name_base = os.path.basename(path).split('.')[0]
                mask_path = os.path.join(
                    dataset_path, category, 'ground_truth',
                    defect_type, f"{img_name_base}_mask.png"
                )

                if os.path.exists(mask_path):
                    mask_img = Image.open(mask_path).convert('L')
                    mask_img = TF.resize(mask_img, config.IMAGE_SIZE,
                                         interpolation=TF.InterpolationMode.NEAREST)
                    mask_img = TF.center_crop(mask_img, config.CROP_SIZE)
                    mask = np.array(mask_img)
                    mask[mask > 0] = 1
                else:
                    mask = np.zeros((config.CROP_SIZE, config.CROP_SIZE), dtype=np.uint8)

            all_masks.append(mask.flatten())
            all_heatmaps.append(heatmap_blurred.flatten())

    # ── Compute AUROC ───────────────────────────────────────────
    scores = np.array(scores)
    labels = np.array(labels)

    num_good = int((labels == 0).sum())
    num_defect = int((labels == 1).sum())

    print(f"\n{'='*50}")
    print(f"  Test Set Summary")
    print(f"{'='*50}")
    print(f"  Good images:    {num_good}")
    print(f"  Defect images:  {num_defect}")
    print(f"  Total:          {len(labels)}")

    if num_defect == 0 or num_good == 0:
        print("  WARNING: Need both good and defect images to compute AUROC.")
        return 0.0

    auroc = roc_auc_score(labels, scores)

    pixel_auc = 0.0
    if all_masks and np.any(np.concatenate(all_masks) > 0):
        flat_masks = np.concatenate(all_masks)
        flat_heatmaps = np.concatenate(all_heatmaps)
        pixel_auc = roc_auc_score(flat_masks, flat_heatmaps)

    print(f"\n  +------------------------------+")
    print(f"  |  Image-Level AUROC: {auroc:.4f}  |")
    if pixel_auc > 0:
        print(f"  |  Pixel-Level AUROC: {pixel_auc:.4f}  |")
    print(f"  +------------------------------+")

    # Score statistics
    good_scores = scores[labels == 0]
    defect_scores = scores[labels == 1]
    print(f"\n  Score Statistics:")
    print(f"    Good   -- mean: {good_scores.mean():.4f}, max: {good_scores.max():.4f}")
    print(f"    Defect -- mean: {defect_scores.mean():.4f}, min: {defect_scores.min():.4f}")
    print(f"{'='*50}")

    # ── Score Distribution Plot ─────────────────────────────────
    os.makedirs("results", exist_ok=True)
    try:
        with open("threshold.json", "r") as f:
            threshold = json.load(f)["threshold"]
    except Exception:
        threshold = 0.80

    plt.figure()
    plt.hist(good_scores, bins=30, alpha=0.6, color='green', label='Good')
    plt.hist(defect_scores, bins=30, alpha=0.6, color='red', label='Defective')
    plt.axvline(threshold, color='black', linestyle='dashed', label='Threshold')
    plt.xlabel("Anomaly Score")
    plt.ylabel("Count")
    plt.title("Score Distribution")
    plt.legend()
    plt.savefig("results/score_distribution.png")
    plt.close()
    print("Distribution plot saved to results/score_distribution.png")

    return auroc


def main():
    parser = argparse.ArgumentParser(description="PatchCore-Lite Evaluation")
    parser.add_argument("--dataset", type=str, default=config.DATASET_PATH,
                        help="Path to MVTec AD dataset root")
    parser.add_argument("--category", type=str, default=config.CATEGORY,
                        help="MVTec category (e.g., hazelnut, screw)")
    parser.add_argument("--memory-bank", type=str, default=config.MEMORY_BANK_PATH,
                        help="Path to saved memory_bank.pt")
    args = parser.parse_args()

    device = config.DEVICE
    print(f"Using device: {device}")

    evaluate(args.dataset, args.category, args.memory_bank, device)


if __name__ == "__main__":
    main()
