import os
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import json
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, roc_auc_score
from tqdm import tqdm

import config
from dataset import MVTecDataset
from model import PatchCoreModel
from utils import compute_distance

def calibrate(dataset_path, category, memory_bank_path, device):
    print("Loading model and memory bank...")
    model = PatchCoreModel(backbone=getattr(config, 'BACKBONE', 'resnet18')).to(device)
    model.eval()

    if not os.path.exists(memory_bank_path):
        raise FileNotFoundError(f"Memory bank not found at '{memory_bank_path}'. Run train.py first.")
    memory_bank = torch.load(memory_bank_path, map_location=device)

    test_dataset = MVTecDataset(dataset_path, category, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)

    if len(test_dataset) == 0:
        print("ERROR: No test images found. Check your dataset path.")
        return

    print(f"Evaluating {len(test_dataset)} test images for calibration...")

    scores = []
    labels = []

    with torch.no_grad():
        for images, b_labels, _ in tqdm(test_loader, desc="Calibrating"):
            images = images.to(device)

            features, _ = model(images)
            features = F.normalize(features, p=2, dim=1)

            patch_distances = compute_distance(features, memory_bank, batch_size=1024)
            image_score = patch_distances.max().item()

            scores.append(image_score)
            labels.append(b_labels.item())

    scores = np.array(scores)
    labels = np.array(labels)

    # Compute optimal threshold using Youden J stat
    fpr, tpr, thresholds = roc_curve(labels, scores)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = float(thresholds[optimal_idx])
    
    auroc = roc_auc_score(labels, scores)
    
    # Save values
    with open("threshold.json", "w") as f:
        json.dump({"threshold": optimal_threshold, "auroc": float(auroc)}, f)
        
    print(f"\n==============================================")
    print(f"Optimal Threshold : {optimal_threshold:.4f}")
    print(f"AUROC             : {auroc:.4f}")
    print(f"==============================================")
    print(f"Update ANOMALY_THRESHOLD in inference.py and app.py to: {optimal_threshold:.4f}")

def main():
    parser = argparse.ArgumentParser(description="PatchCore-Lite Calibration")
    parser.add_argument("--dataset", type=str, default=config.DATASET_PATH,
                        help="Path to MVTec AD dataset root")
    parser.add_argument("--category", type=str, default=config.CATEGORY,
                        help="MVTec category (e.g., hazelnut, screw)")
    parser.add_argument("--memory-bank", type=str, default=config.MEMORY_BANK_PATH,
                        help="Path to saved memory_bank.pt")
    args = parser.parse_args()

    device = config.DEVICE
    print(f"Using device: {device}")

    calibrate(args.dataset, args.category, args.memory_bank, device)

if __name__ == "__main__":
    main()
