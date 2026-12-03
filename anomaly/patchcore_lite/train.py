"""
train.py — Build and save the PatchCore coreset memory bank from normal training images.

Usage:
    python train.py
    python train.py --dataset path/to/mvtec --category hazelnut --output memory_bank.pt
"""

import os
import argparse
import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import MVTecDataset
from model import PatchCoreModel

# Fix random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)


def subsample_coreset(bank: torch.Tensor, ratio: float = 0.1) -> torch.Tensor:
    """
    Greedy coreset subsampling (approximation to the farthest-point sampling).
    Iteratively selects the patch most distant from all already-selected patches,
    ensuring maximum coverage of the feature space with minimum redundancy.
    """
    num_samples = max(1, int(len(bank) * ratio))
    if num_samples >= len(bank):
        return bank

    selected_indices = [0]
    min_distances = torch.cdist(bank[0:1], bank).squeeze(0)

    for _ in range(1, num_samples):
        next_idx = torch.argmax(min_distances).item()
        selected_indices.append(next_idx)
        new_distances = torch.cdist(bank[next_idx:next_idx + 1], bank).squeeze(0)
        min_distances = torch.minimum(min_distances, new_distances)

    return bank[selected_indices]


def main():
    parser = argparse.ArgumentParser(description="PatchCore-Lite Training (Memory Bank Build)")
    parser.add_argument('--dataset',  type=str, default=config.DATASET_PATH,
                        help='Path to MVTec AD dataset root')
    parser.add_argument('--category', type=str, default=config.CATEGORY,
                        help='MVTec category (e.g. hazelnut, screw)')
    parser.add_argument('--output',   type=str, default=config.MEMORY_BANK_PATH,
                        help='Output path for the memory bank .pt file')
    parser.add_argument('--coreset-ratio', type=float,
                        default=getattr(config, 'CORESET_RATIO', 0.10),
                        help='Fraction of patches to retain after coreset subsampling (default 0.10)')
    args = parser.parse_args()

    print(f"Device  : {config.DEVICE}")
    print(f"Category: {args.category}")
    print(f"Dataset : {args.dataset}")

    # ── Dataset / DataLoader ─────────────────────────────────────
    train_dataset = MVTecDataset(args.dataset, args.category, is_train=True)
    train_loader  = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,   # Deterministic ordering for reproducibility
        num_workers=2,
        pin_memory=(config.DEVICE == 'cuda'),
    )

    # ── Model ────────────────────────────────────────────────────
    model = PatchCoreModel(backbone=getattr(config, 'BACKBONE', 'resnet18'))
    model = model.to(config.DEVICE)
    model.eval()

    print(f"\nExtracting features from {len(train_dataset)} normal images...")
    memory_bank = []

    with torch.no_grad():
        for images, labels, _ in tqdm(train_loader, desc="Feature extraction"):
            images = images.to(config.DEVICE)
            features, _ = model(images)          # (B*H*W, C)

            # L2-normalize so distances are scale-invariant (must match inference)
            features = F.normalize(features, p=2, dim=1)
            memory_bank.append(features.cpu())

    print("Concatenating feature bank...")
    memory_bank = torch.cat(memory_bank, dim=0)
    print(f"Full bank  : {memory_bank.shape}")

    # ── Greedy coreset subsampling ────────────────────────────────
    print(f"Running coreset subsampling (ratio={args.coreset_ratio})...")
    original_size = len(memory_bank)
    memory_bank = subsample_coreset(memory_bank, ratio=args.coreset_ratio)
    print(f"Coreset    : {original_size:,} → {len(memory_bank):,} patches")

    # ── Save to disk ─────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save(memory_bank.cpu(), args.output)
    print(f"\nMemory bank saved → {args.output}")
    print("Training complete. Run evaluate.py to compute AUROC.")


if __name__ == '__main__':
    main()
