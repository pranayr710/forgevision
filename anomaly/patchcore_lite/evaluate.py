"""
evaluate.py — Standalone evaluation script for the PatchCore-Lite anomaly detection pipeline.

Loads the trained model and memory bank, iterates over the full test dataset,
computes image-level and pixel-level anomaly scores, and reports AUROC metrics.

Usage:
    python evaluate.py
    python evaluate.py --dataset path/to/mvtec --category hazelnut --memory-bank memory_bank.pt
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
import cv2

import config
from dataset import MVTecDataset
from model import PatchCoreModel
from utils import compute_distance, generate_heatmap


def evaluate(dataset_path, category, memory_bank_path, device):
    """Runs full test-set evaluation and returns (image_auroc, pixel_auroc)."""

    # ── 1. Load model ───────────────────────────────────────────
    print("[1/3] Loading model and memory bank...")
    model = PatchCoreModel(backbone=getattr(config, 'BACKBONE', 'resnet18')).to(device)
    model.eval()

    if not os.path.exists(memory_bank_path):
        raise FileNotFoundError(
            f"Memory bank not found at '{memory_bank_path}'. Run train.py first."
        )
    memory_bank = torch.load(memory_bank_path, map_location=device, weights_only=True)

    # ── 2. Load test data ────────────────────────────────────────
    test_dataset = MVTecDataset(dataset_path, category, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)
    print(f"[2/3] Evaluating {len(test_dataset)} test images...")

    # ── 3. Inference loop ────────────────────────────────────────
    scores  = []
    labels  = []
    all_masks     = []
    all_raw_maps  = []  # FIX BUG #2: store RAW (un-normalized) score maps

    with torch.no_grad():
        for images, b_labels, paths in tqdm(test_loader, desc="Testing"):
            images = images.to(device)

            features, spatial_shape = model(images)
            features = F.normalize(features, p=2, dim=1)

            patch_distances = compute_distance(features, memory_bank, batch_size=1024)

            # Image-level score = maximum patch anomaly distance
            image_score = patch_distances.max().item()
            scores.append(image_score)
            labels.append(b_labels.item())

            # --- FIX BUG #2: Pixel-Level AUROC must use RAW patch distances ---
            # Resizing the raw score map spatially aligns it with the ground truth mask.
            # Using the blurred/per-image-normalized heatmap inflates pixel-AUROC because
            # normalization maps every image (even clean ones) to the full [0,1] range.
            H, W = spatial_shape
            raw_score_map = patch_distances.reshape(H, W).cpu().numpy()  # (H, W)
            # Upsample to crop size using bilinear for spatial accuracy
            raw_score_map_up = cv2.resize(
                raw_score_map,
                (config.CROP_SIZE, config.CROP_SIZE),
                interpolation=cv2.INTER_LINEAR
            )

            # Build ground truth mask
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
                    mask_img = TF.resize(
                        mask_img,
                        [config.IMAGE_SIZE, config.IMAGE_SIZE],          # FIX: pass [H,W] list, not int
                        interpolation=TF.InterpolationMode.NEAREST
                    )
                    mask_img = TF.center_crop(mask_img, config.CROP_SIZE)
                    mask = np.array(mask_img)
                    mask = (mask > 0).astype(np.uint8)
                else:
                    mask = np.zeros((config.CROP_SIZE, config.CROP_SIZE), dtype=np.uint8)

            all_masks.append(mask.flatten())
            all_raw_maps.append(raw_score_map_up.flatten())

    # ── 4. Compute metrics ───────────────────────────────────────
    scores = np.array(scores)
    labels = np.array(labels)

    num_good   = int((labels == 0).sum())
    num_defect = int((labels == 1).sum())

    print(f"\n{'='*50}")
    print(f"  Test Set Summary")
    print(f"{'='*50}")
    print(f"  Good images   : {num_good}")
    print(f"  Defect images : {num_defect}")
    print(f"  Total         : {len(labels)}")

    if num_defect == 0 or num_good == 0:
        print("  WARNING: Need both good and defect images to compute AUROC.")
        return 0.0, 0.0

    image_auroc = roc_auc_score(labels, scores)

    # Pixel AUROC — only meaningful when at least one ground-truth mask pixel is positive
    pixel_auroc = 0.0
    flat_masks    = np.concatenate(all_masks)
    flat_raw_maps = np.concatenate(all_raw_maps)
    if np.any(flat_masks > 0):
        pixel_auroc = roc_auc_score(flat_masks, flat_raw_maps)

    print(f"\n  +----------------------------------+")
    print(f"  |  Image-Level AUROC : {image_auroc:.4f}    |")
    if pixel_auroc > 0:
        print(f"  |  Pixel-Level AUROC : {pixel_auroc:.4f}    |")
    print(f"  +----------------------------------+")

    good_scores   = scores[labels == 0]
    defect_scores = scores[labels == 1]
    print(f"\n  Score Statistics:")
    print(f"    Good   -- mean: {good_scores.mean():.4f},  max: {good_scores.max():.4f}")
    print(f"    Defect -- mean: {defect_scores.mean():.4f}, min: {defect_scores.min():.4f}")
    print(f"{'='*50}")

    # ── 5. Score distribution plot ───────────────────────────────
    os.makedirs("results", exist_ok=True)
    try:
        with open("threshold.json", "r") as f:
            threshold = json.load(f)["threshold"]
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        threshold = (good_scores.max() + defect_scores.min()) / 2.0

    plt.figure()
    plt.hist(good_scores,   bins=30, alpha=0.6, color='green', label='Good')
    plt.hist(defect_scores, bins=30, alpha=0.6, color='red',   label='Defective')
    plt.axvline(threshold, color='black', linestyle='dashed', label=f'Threshold={threshold:.3f}')
    plt.xlabel("Anomaly Score")
    plt.ylabel("Count")
    plt.title(f"Score Distribution — {category} (Image AUROC: {image_auroc:.4f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/score_distribution.png", dpi=150)
    plt.close()
    print("Distribution plot saved → results/score_distribution.png")

    return image_auroc, pixel_auroc


def main():
    parser = argparse.ArgumentParser(description="PatchCore-Lite Evaluation")
    parser.add_argument("--dataset",     type=str, default=config.DATASET_PATH,
                        help="Path to MVTec AD dataset root")
    parser.add_argument("--category",   type=str, default=config.CATEGORY,
                        help="MVTec category (e.g. hazelnut, screw)")
    parser.add_argument("--memory-bank", type=str, default=config.MEMORY_BANK_PATH,
                        help="Path to saved memory_bank.pt")
    args = parser.parse_args()

    device = config.DEVICE
    print(f"Using device: {device}")

    evaluate(args.dataset, args.category, args.memory_bank, device)


if __name__ == "__main__":
    main()
