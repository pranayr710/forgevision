import argparse
import torch
from torch.utils.data import DataLoader
from dataset import MVTecDataset
from model import FeatureExtractor
from memory_bank import MemoryBank

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='screw_detection/screw_detection/screw', help='MVTec root dir')
    parser.add_argument('--category', type=str, default='', help='Category name')
    parser.add_argument('--output', type=str, default='./memory_bank.pt', help='Output path')
    parser.add_argument('--coreset_ratio', type=float, default=0.1, help='Ratio to sample for memory bank')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Dataset & DataLoader
    train_dataset = MVTecDataset(root_dir=args.data_dir, category=args.category, is_train=True)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    # DATA LEAKAGE CHECK
    print("Checking dataset for leakage...")
    for path in train_dataset.image_paths:
        if 'defect' in path.lower() or 'crack' in path.lower():
            raise AssertionError(f"Defective image leaked into training! Path: {path}")
    print(f"Dataset clean. Found {len(train_dataset)} normal training images.")

    # 2. Model
    model = FeatureExtractor().to(device)
    model.eval()

    # 3. Extract Features
    print("Extracting features...")
    features_list = []
    
    with torch.no_grad():
        for images, labels, paths in train_loader:
            images = images.to(device)
            features = model(images)
            # Move to CPU to save memory
            features_list.append(features.cpu())

    # 4. Build Memory Bank
    print(f"Building memory bank (ratio={args.coreset_ratio})...")
    memory_bank = MemoryBank()
    memory_bank.build_coreset(features_list, sampling_ratio=args.coreset_ratio)
    
    # 5. Save
    memory_bank.save(args.output)
    print("Training complete.")

if __name__ == '__main__':
    main()

