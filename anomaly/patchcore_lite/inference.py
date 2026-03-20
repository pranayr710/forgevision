import os
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import csv
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms
from tqdm import tqdm
from torch.utils.data import DataLoader

import config
from dataset import MVTecDataset
from model import PatchCoreModel
from utils import compute_distance, generate_heatmap, overlay_heatmap

def get_decision(image_score, threshold=0.80):
    decision = "🚨 DEFECTIVE" if image_score > threshold else "✅ NORMAL"
    if image_score > threshold + 0.5:
        confidence = "HIGH"
    elif image_score > threshold:
        confidence = "MEDIUM"
    elif image_score < threshold - 0.2:
        confidence = "HIGH (Normal)"
    else:
        confidence = "LOW (Borderline)"
    return decision, confidence

def run_single_image(image_path, model, memory_bank, device, save_path='output_heatmap.png'):
    """Runs inference on a single image and saves the heatmap."""
    # Preprocessing
    transform = transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.CenterCrop(config.CROP_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.MEAN, std=config.STD)
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        features, spatial_shape = model(image_tensor)
        
        # [FIX] Feature Normalization (CRITICAL) - Must match training
        features = F.normalize(features, p=2, dim=1)
        
        patch_distances = compute_distance(features, memory_bank, batch_size=1024)
        
        # Image score = max patch distance
        image_score = patch_distances.max().item()
        
    # User-Friendly Output Logic
    decision, confidence = get_decision(image_score, threshold=0.80)
        
    print(f"\n========================================")
    print(f"   INSPECTION REPORT")
    print(f"========================================")
    print(f"   Anomaly Score : {image_score:.4f}")
    print(f"   Decision      : {decision}")
    print(f"   Confidence    : {confidence}")
    print(f"========================================\n")
    
    # Generate heatmap
    heatmap_colored, _ = generate_heatmap(patch_distances, spatial_shape)
    overlayed = overlay_heatmap(image_tensor.squeeze(0), heatmap_colored)
    
    # Save image
    cv2.imwrite(save_path, cv2.cvtColor(overlayed, cv2.COLOR_RGB2BGR))
    print(f"Heatmap saved to {save_path}")

def run_folder(folder_path, export_csv, model, memory_bank, device):
    os.makedirs("heatmaps", exist_ok=True)
    results = []
    
    valid_exts = ('.png', '.jpg', '.jpeg')
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_exts)]
    
    print(f"Running inference on {len(files)} images in {folder_path}...")
    
    transform = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.CenterCrop(config.CROP_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.MEAN, std=config.STD)
    ])
    
    for f in tqdm(files):
        img_path = os.path.join(folder_path, f)
        save_path = os.path.join("heatmaps", f)
        
        image = Image.open(img_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            features, spatial_shape = model(image_tensor)
            features = F.normalize(features, p=2, dim=1)
            patch_distances = compute_distance(features, memory_bank, batch_size=1024)
            image_score = patch_distances.max().item()
            
        decision, confidence = get_decision(image_score, threshold=0.80)
        
        heatmap_colored, _ = generate_heatmap(patch_distances, spatial_shape)
        overlayed = overlay_heatmap(image_tensor.squeeze(0), heatmap_colored)
        cv2.imwrite(save_path, cv2.cvtColor(overlayed, cv2.COLOR_RGB2BGR))
        
        results.append((f, float(image_score), decision, confidence))
        
    print("\n=======================================================================")
    print("                       FOLDER INSPECTION SUMMARY")
    print("=======================================================================")
    print(f"{'Filename':<20} | {'Score':<8} | {'Decision':<14} | {'Confidence'}")
    print("-" * 71)
    for res in results:
        print(f"{res[0]:<20} | {res[1]:.4f}   | {res[2]:<14} | {res[3]}")
    print("=======================================================================\n")
    
    if export_csv:
        with open(export_csv, mode='w', newline='', encoding='utf-8') as f_csv:
            writer = csv.writer(f_csv)
            writer.writerow(['filename', 'anomaly_score', 'label', 'confidence'])
            for res in results:
                writer.writerow(res)
        print(f"Results exported to {export_csv}")

def evaluate_test_set(model, memory_bank, device):
    """Evaluates the entire test set and computes AUROC."""
    test_dataset = MVTecDataset(config.DATASET_PATH, config.CATEGORY, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)
    
    if len(test_dataset) == 0:
        print("No test data found. Cannot evaluate AUROC.")
        return 0.0
        
    scores = []
    labels = []
    
    print(f"Evaluating {len(test_dataset)} test images...")
    with torch.no_grad():
        for images, b_labels, _ in tqdm(test_loader):
            images = images.to(device)
            features, spatial_shape = model(images)
            features = F.normalize(features, p=2, dim=1)
            
            patch_distances = compute_distance(features, memory_bank, batch_size=1024)
            image_score = patch_distances.max().item()
            
            scores.append(image_score)
            labels.append(b_labels.item())
            
    auroc = roc_auc_score(labels, scores)
    print(f"Test AUROC: {auroc:.4f}")
    return auroc

def main():
    parser = argparse.ArgumentParser(description='PatchCore Inference')
    parser.add_argument('--image', type=str, default=None, help='Path to an image to test')
    parser.add_argument('--folder', type=str, default=None, help='Path to a folder of images to test')
    parser.add_argument('--export_csv', type=str, default=None, help='Path to export CSV results')
    parser.add_argument('--output', type=str, default='output_heatmap.png', help='Output path for heatmap image')
    parser.add_argument('--eval', action='store_true', help='Evaluate test set for AUROC')
    args = parser.parse_args()
    
    device = config.DEVICE
    
    print("Loading model...")
    model = PatchCoreModel(backbone=getattr(config, 'BACKBONE', 'resnet18')).to(device)
    model.eval()
    
    print("Loading memory bank...")
    if not os.path.exists(config.MEMORY_BANK_PATH):
        raise FileNotFoundError(f"Memory bank missing at {config.MEMORY_BANK_PATH}. Run train.py first.")
    
    memory_bank = torch.load(config.MEMORY_BANK_PATH, map_location=device)
    memory_bank = memory_bank.to(device)  # Ensure correct device
    
    if args.image:
        print(f"Running inference on {args.image}")
        run_single_image(args.image, model, memory_bank, device, save_path=args.output)
        
    if args.folder:
        run_folder(args.folder, args.export_csv, model, memory_bank, device)
        
    if args.eval:
        evaluate_test_set(model, memory_bank, device)
        
    if not args.image and not args.folder and not args.eval:
        print("Please specify --image <path>, --folder <path>, and/or --eval. Run with -h for help.")

if __name__ == '__main__':
    main()
