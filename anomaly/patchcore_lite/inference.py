"""
inference.py — PatchCore-Lite inference: single image, folder batch, and AUROC evaluation.

Usage:
    python inference.py --image path/to/image.png
    python inference.py --image path/to/image.png --output my_heatmap.png
    python inference.py --folder path/to/folder/ --export-csv results.csv
    python inference.py --eval
    python inference.py --help
"""

import os
import json
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import csv
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import roc_auc_score
from torchvision import transforms
from tqdm import tqdm
from torch.utils.data import DataLoader

import config
from dataset import MVTecDataset
from model import PatchCoreModel
from utils import compute_distance, generate_heatmap, overlay_heatmap


# ---------------------------------------------------------------------------
# Threshold loading — FIX BUG #3: always prefer calibrate.py output
# ---------------------------------------------------------------------------
def load_threshold(fallback: float = 0.80) -> float:
    """Read optimal threshold from threshold.json; fall back to `fallback` if missing."""
    try:
        with open("threshold.json", "r") as f:
            data = json.load(f)
        return float(data["threshold"])
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return fallback


def get_decision(image_score: float, threshold: float):
    """Return human-readable decision and confidence level."""
    is_defective = image_score > threshold
    decision = "🚨 DEFECTIVE" if is_defective else "✅ NORMAL"

    margin = image_score - threshold
    if is_defective:
        confidence = "HIGH" if margin > 0.10 else "MEDIUM"
    else:
        confidence = "HIGH (Normal)" if abs(margin) > 0.10 else "LOW (Borderline)"
    return decision, confidence


# ---------------------------------------------------------------------------
# Build the shared preprocessing transform
# ---------------------------------------------------------------------------
def build_transform():
    return transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.CenterCrop(config.CROP_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.MEAN, std=config.STD),
    ])


# ---------------------------------------------------------------------------
# Single-image inference
# ---------------------------------------------------------------------------
def run_single_image(image_path: str, model, memory_bank, device,
                     save_path: str = 'output_heatmap.png'):
    """Runs inference on one image, prints a report, and saves the heatmap overlay."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: '{image_path}'")

    # FIX BUG #3: load threshold from calibration file, not hardcoded value
    threshold = load_threshold()

    transform = build_transform()

    try:
        image = Image.open(image_path).convert('RGB')
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"Cannot open image '{image_path}': {e}") from e

    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features, spatial_shape = model(image_tensor)
        features = F.normalize(features, p=2, dim=1)
        patch_distances = compute_distance(features, memory_bank, batch_size=1024)
        image_score = patch_distances.max().item()

    decision, confidence = get_decision(image_score, threshold)

    print(f"\n{'='*42}")
    print(f"   INSPECTION REPORT")
    print(f"{'='*42}")
    print(f"   Image         : {os.path.basename(image_path)}")
    print(f"   Anomaly Score : {image_score:.4f}")
    print(f"   Threshold     : {threshold:.4f}  (from threshold.json)")
    print(f"   Decision      : {decision}")
    print(f"   Confidence    : {confidence}")
    print(f"{'='*42}\n")

    heatmap_colored, _ = generate_heatmap(patch_distances, spatial_shape)
    overlayed = overlay_heatmap(image_tensor.squeeze(0), heatmap_colored)

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    cv2.imwrite(save_path, cv2.cvtColor(overlayed, cv2.COLOR_RGB2BGR))
    print(f"Heatmap saved → {save_path}")
    return image_score


# ---------------------------------------------------------------------------
# Folder batch inference
# ---------------------------------------------------------------------------
def run_folder(folder_path: str, export_csv, model, memory_bank, device):
    """Runs inference on every image in a folder and optionally exports CSV."""
    if not os.path.isdir(folder_path):
        raise NotADirectoryError(f"Folder not found: '{folder_path}'")

    threshold = load_threshold()
    os.makedirs("heatmaps", exist_ok=True)

    valid_exts = ('.png', '.jpg', '.jpeg')
    files = sorted(f for f in os.listdir(folder_path) if f.lower().endswith(valid_exts))

    if not files:
        print(f"No images found in '{folder_path}'.")
        return

    print(f"Running inference on {len(files)} images in '{folder_path}'...")
    transform = build_transform()
    results = []

    for f in tqdm(files):
        img_path = os.path.join(folder_path, f)
        save_path = os.path.join("heatmaps", f)

        try:
            image = Image.open(img_path).convert('RGB')
        except (UnidentifiedImageError, OSError) as e:
            print(f"  Skipping {f}: {e}")
            continue

        image_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            features, spatial_shape = model(image_tensor)
            features = F.normalize(features, p=2, dim=1)
            patch_distances = compute_distance(features, memory_bank, batch_size=1024)
            image_score = patch_distances.max().item()

        decision, confidence = get_decision(image_score, threshold)

        heatmap_colored, _ = generate_heatmap(patch_distances, spatial_shape)
        overlayed = overlay_heatmap(image_tensor.squeeze(0), heatmap_colored)
        cv2.imwrite(save_path, cv2.cvtColor(overlayed, cv2.COLOR_RGB2BGR))

        results.append((f, float(image_score), decision, confidence))

    print(f"\n{'='*75}")
    print("  FOLDER INSPECTION SUMMARY")
    print(f"{'='*75}")
    print(f"  {'Filename':<22} | {'Score':<7} | {'Decision':<18} | Confidence")
    print(f"  {'-'*70}")
    for res in results:
        print(f"  {res[0]:<22} | {res[1]:.4f} | {res[2]:<18} | {res[3]}")
    print(f"{'='*75}\n")

    if export_csv:
        with open(export_csv, mode='w', newline='', encoding='utf-8') as f_csv:
            writer = csv.writer(f_csv)
            writer.writerow(['filename', 'anomaly_score', 'decision', 'confidence'])
            for res in results:
                writer.writerow(res)
        print(f"Results exported → {export_csv}")


# ---------------------------------------------------------------------------
# Test-set AUROC evaluation (quick inline version)
# ---------------------------------------------------------------------------
def evaluate_test_set(model, memory_bank, device):
    """Evaluates image-level AUROC on the full test set."""
    test_dataset = MVTecDataset(config.DATASET_PATH, config.CATEGORY, is_train=False)
    test_loader  = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)

    scores, labels = [], []
    print(f"Evaluating {len(test_dataset)} test images...")

    with torch.no_grad():
        for images, b_labels, _ in tqdm(test_loader):
            images = images.to(device)
            features, _ = model(images)
            features = F.normalize(features, p=2, dim=1)
            patch_distances = compute_distance(features, memory_bank, batch_size=1024)
            scores.append(patch_distances.max().item())
            labels.append(b_labels.item())

    labels_arr = np.array(labels)
    if len(np.unique(labels_arr)) < 2:
        print("WARNING: Cannot compute AUROC — test set needs both good and defect images.")
        return 0.0

    auroc = roc_auc_score(labels_arr, np.array(scores))
    print(f"Image-Level AUROC: {auroc:.4f}")
    return auroc


# ---------------------------------------------------------------------------
# CLI entry point — FIX HIGH PRIORITY #5: complete argparse main()
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="PatchCore-Lite Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python inference.py --image test/crack/000.png
  python inference.py --image test/crack/000.png --output heatmap.png
  python inference.py --folder test/crack/ --export-csv results.csv
  python inference.py --eval
        """
    )
    parser.add_argument('--image',       type=str, default=None,
                        help='Path to a single image for inspection.')
    parser.add_argument('--folder',      type=str, default=None,
                        help='Path to a folder of images for batch inspection.')
    parser.add_argument('--export-csv',  type=str, default=None,
                        help='(Folder mode) Export results to a CSV file.')
    parser.add_argument('--output',      type=str, default='output_heatmap.png',
                        help='Output path for the heatmap image (single-image mode).')
    parser.add_argument('--eval',        action='store_true',
                        help='Evaluate the full test set and print Image-Level AUROC.')
    parser.add_argument('--memory-bank', type=str, default=config.MEMORY_BANK_PATH,
                        help='Path to the saved memory_bank.pt file.')
    parser.add_argument('--device',      type=str, default=config.DEVICE,
                        help='Compute device (e.g. cuda, cpu).')
    args = parser.parse_args()

    if not args.image and not args.folder and not args.eval:
        parser.print_help()
        return

    # ── Load model ─────────────────────────────────────────────
    print(f"Using device: {args.device}")
    print("Loading model...")
    model = PatchCoreModel(backbone=getattr(config, 'BACKBONE', 'resnet18')).to(args.device)
    model.eval()

    # ── Load memory bank ────────────────────────────────────────
    print("Loading memory bank...")
    if not os.path.exists(args.memory_bank):
        raise FileNotFoundError(
            f"Memory bank not found at '{args.memory_bank}'. Run train.py first."
        )
    memory_bank = torch.load(args.memory_bank, map_location=args.device, weights_only=True)

    # ── Dispatch ────────────────────────────────────────────────
    if args.image:
        run_single_image(args.image, model, memory_bank, args.device, save_path=args.output)

    if args.folder:
        run_folder(args.folder, args.export_csv, model, memory_bank, args.device)

    if args.eval:
        evaluate_test_set(model, memory_bank, args.device)


if __name__ == '__main__':
    main()
