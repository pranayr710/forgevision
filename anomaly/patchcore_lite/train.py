import os
import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import MVTecDataset
from model import PatchCoreModel

# [FIX] Add Reproducibility
torch.manual_seed(42)
np.random.seed(42)

def subsample_coreset(bank, ratio=0.1):
    num_samples = int(len(bank) * ratio)
    if num_samples == 0:
        return bank
    
    selected_indices = [0]
    min_distances = torch.cdist(bank[0:1], bank).squeeze(0)
    
    for _ in range(1, num_samples):
        next_idx = torch.argmax(min_distances).item()
        selected_indices.append(next_idx)
        
        new_distances = torch.cdist(bank[next_idx:next_idx+1], bank).squeeze(0)
        min_distances = torch.minimum(min_distances, new_distances)
        
    return bank[selected_indices]

def main():
    print("Initializing Data and Model...")
    
    # Dataset and DataLoader
    train_dataset = MVTecDataset(config.DATASET_PATH, config.CATEGORY, is_train=True)
    # Using smaller num_workers for compatibility across environments
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2)
    
    # Model
    model = PatchCoreModel(backbone=getattr(config, 'BACKBONE', 'resnet18'))
    model = model.to(config.DEVICE)
    model.eval()
    
    print(f"Extracting features from {len(train_dataset)} normal images...")
    memory_bank = []
    
    with torch.no_grad():
        for images, labels, _ in tqdm(train_loader):
            images = images.to(config.DEVICE)
            
            # Extract features
            features, _ = model(images)
            
            # [FIX] Feature Normalization (CRITICAL)
            features = F.normalize(features, p=2, dim=1)
            
            memory_bank.append(features.cpu())
            
    print("Concatenating features...")
    memory_bank = torch.cat(memory_bank, dim=0)
    
    print(f"Memory bank size: {memory_bank.shape}")
    
    original_size = len(memory_bank)
    memory_bank = subsample_coreset(memory_bank.cpu(), ratio=0.1)
    print(f"Coreset: {original_size} -> {len(memory_bank)} patches")
    
    # Save memory bank (ensure CPU for cross-device compatibility)
    print(f"Saving memory bank to {config.MEMORY_BANK_PATH}...")
    torch.save(memory_bank.cpu(), config.MEMORY_BANK_PATH)
    
    print("Training phase complete.")

if __name__ == '__main__':
    main()
