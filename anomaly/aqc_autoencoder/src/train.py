"""
Training script for PaDiM anomaly detection model.

Fits the PaDiM model on 'good' (defect-free) training images for the
specified MVTec AD categories. The model learns the normal feature
distribution and saves the fitted parameters to disk.

Usage:
    python -m src.train --category screw --data_path data/
"""

import argparse
import time
from pathlib import Path

import yaml
from typing import List, Optional, Tuple

from src.dataset import get_dataloader
from src.model import PaDiMModel


def train_category(
    category: str,
    data_path: str,
    save_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 256,
    crop_size: int = 224,
    n_features: int = 100,
    device: str = "cpu",
    backbone_type: str = "resnet18",
    layer_indices: List[int] = None,
) -> None:
    """Train PaDiM model for a single category.

    Args:
        category: MVTec AD category name.
        data_path: Root directory of the dataset.
        save_dir: Directory to save trained model.
        batch_size: Batch size for feature extraction.
        num_workers: DataLoader worker count.
        image_size: Resize dimension.
        crop_size: Center crop dimension.
        n_features: Random feature dimensions.
        device: Torch device.
    """
    print(f"\n{'='*60}")
    print(f"  Training PaDiM for category: {category}")
    print(f"{'='*60}")

    # Create training dataloader (good images only)
    train_loader = get_dataloader(
        root=data_path,
        category=category,
        split="train",
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        crop_size=crop_size,
    )

    print(f"Backbone: {backbone_type}")
    print(f"Training samples: {len(train_loader.dataset)}")

    # Initialize and fit model
    model = PaDiMModel(
        backbone_type=backbone_type,
        n_features=n_features,
        device=device,
        layer_indices=layer_indices,
    )

    start_time = time.time()
    model.fit(train_loader)
    elapsed = time.time() - start_time
    print(f"Training completed in {elapsed:.1f}s")

    # Save model
    save_path = Path(save_dir) / f"padim_{category}.pkl"
    model.save(str(save_path))


def main() -> None:
    """Parse arguments and run training."""
    parser = argparse.ArgumentParser(
        description="Train PaDiM anomaly detection model on MVTec AD."
    )
    parser.add_argument(
        "--category", type=str, nargs="+", default=["screw"],
        help="MVTec AD categories to train on.",
    )
    parser.add_argument(
        "--data_path", type=str, default="data",
        help="Root directory of the MVTec AD dataset.",
    )
    parser.add_argument(
        "--save_dir", type=str, default="models",
        help="Directory to save trained models.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size for feature extraction.",
    )
    parser.add_argument(
        "--num_workers", type=int, default=4,
        help="Number of data loading workers.",
    )
    parser.add_argument(
        "--image_size", type=int, default=256,
        help="Resize images to this size.",
    )
    parser.add_argument(
        "--crop_size", type=int, default=224,
        help="Center crop images to this size.",
    )
    parser.add_argument(
        "--n_features", type=int, default=100,
        help="Number of random feature dimensions.",
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Device to use ('cpu' or 'cuda').",
    )
    parser.add_argument(
        "--backbone", type=str, default="resnet18",
        choices=["resnet18", "wide_resnet50_2"],
        help="Backbone model to use.",
    )
    parser.add_argument(
        "--layers", type=int, nargs="+", default=[1, 2, 3],
        help="ResNet layers to use for feature extraction.",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (overrides CLI args).",
    )
    args = parser.parse_args()

    # Load config if provided
    if args.config:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
        data_path = config.get("data", {}).get("root_path", args.data_path)
        categories = config.get("data", {}).get("categories", args.category)
        batch_size = config.get("train", {}).get("batch_size", args.batch_size)
        num_workers = config.get("train", {}).get("num_workers", args.num_workers)
        n_features = config.get("model", {}).get("n_features", args.n_features)
        save_dir = config.get("train", {}).get("save_dir", args.save_dir)
        device = config.get("inference", {}).get("device", args.device)
        backbone_type = config.get("model", {}).get("backbone", args.backbone) # Use backbone from config if available
    else:
        data_path = args.data_path
        categories = args.category
        batch_size = args.batch_size
        num_workers = args.num_workers
        n_features = args.n_features
        save_dir = args.save_dir
        device = args.device
        backbone_type = args.backbone

    for category in categories:
        train_category(
            category=category,
            data_path=data_path,
            save_dir=save_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            n_features=n_features,
            device=device,
            backbone_type=backbone_type,
            image_size=config.get("train", {}).get("image_size", args.image_size) if args.config else args.image_size,
            crop_size=config.get("train", {}).get("crop_size", args.crop_size) if args.config else args.crop_size,
            layer_indices=args.layers,
        )

    print(f"\nAll models trained and saved to '{save_dir}/'.")


if __name__ == "__main__":
    main()
