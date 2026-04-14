#!/usr/bin/env python3
"""
Inference script for AQC Anomaly Detection.

Takes a path to a test image and outputs:
1. Image-level anomaly score
2. Inference latency (ms)
3. Saved anomaly map visualization

Usage:
    python inference.py --image_path test_image.png --category screw
    python inference.py --image_path test_image.png --category screw --device cuda
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch


from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.model import PaDiMModel

from src.utils import denormalize, save_anomaly_map

from PIL import Image
from torchvision import transforms

def load_and_preprocess(
    image_path: str,
    image_size: int = 256,
    crop_size: int = 224,
) -> tuple:
    """Load and preprocess a single image for inference.

    Args:
        image_path: Path to the input image.
        image_size: Resize dimension.
        crop_size: Center crop dimension.

    Returns:
        Tuple of (preprocessed tensor, original image as numpy array).
    """
    image = Image.open(image_path).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # Also get the resized/cropped version for visualization
    viz_transform = transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(crop_size),
    ])

    tensor = transform(image)
    viz_image = np.array(viz_transform(image))

    return tensor, viz_image


def run_inference(
    image_path: str,
    category: str,
    model_dir: str = "models",
    output_dir: str = "inference_output",
    device: str = "cpu",
    sigma: float = 2.0,
    image_size: int = 256,
    crop_size: int = 224,
) -> None:
    """Run anomaly detection inference on a single image.

    Args:
        image_path: Path to the input image.
        category: Product category (determines which model to load).
        model_dir: Directory containing trained models.
        output_dir: Directory to save output visualizations.
        device: Torch device.
    """
    # Validate input
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model_path = Path(model_dir) / f"padim_{category}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. "
            f"Please train the model first: python -m src.train --category {category}"
        )

    # Load model
    print(f"Loading PaDiM model for '{category}'...")
    model = PaDiMModel(device=device)
    model.load(str(model_path))

    # Preprocess image (use model's size if possible, or fallback to CLI)
    tensor, viz_image = load_and_preprocess(
        str(image_path), 
        image_size=image_size, 
        crop_size=crop_size
    )

    # --- Timed inference ---
    # Warm-up pass (important for accurate timing)
    _ = model.predict_single(tensor)

    # Actual timed inference
    start_time = time.perf_counter()
    score, anomaly_map = model.predict_single(tensor, sigma=sigma)
    end_time = time.perf_counter()

    latency_ms = (end_time - start_time) * 1000

    # Output results
    print(f"\n{'='*50}")
    print(f"  INFERENCE RESULTS")
    print(f"{'='*50}")
    print(f"  Image       : {image_path.name}")
    print(f"  Category    : {category}")
    print(f"  Anomaly Score: {score:.4f}")
    print(f"  Latency     : {latency_ms:.2f} ms")
    print(f"{'='*50}")

    # Save anomaly map
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_name = f"{image_path.stem}_anomaly_map.png"
    output_path = output_dir / output_name

    save_anomaly_map(
        anomaly_map=anomaly_map,
        save_path=str(output_path),
        image=viz_image,
    )

    print(f"\n  Anomaly map saved to: {output_path}")

    return score, latency_ms, str(output_path)


def main() -> None:
    """Parse arguments and run inference."""
    parser = argparse.ArgumentParser(
        description="Run anomaly detection inference on a single image.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python inference.py --image_path data/screw/test/scratch_head/000.png --category screw
    python inference.py --image_path data/screw/test/scratch_head/001.png --category screw --device cuda
        """,
    )
    parser.add_argument(
        "--image_path", type=str, required=True,
        help="Path to the input image.",
    )
    parser.add_argument(
        "--category", type=str, required=True,
        help="Product category (must match a trained model).",
    )
    parser.add_argument(
        "--model_dir", type=str, default="models",
        help="Directory containing trained model files.",
    )
    parser.add_argument(
        "--output_dir", type=str, default="inference_output",
        help="Directory to save anomaly map visualizations.",
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Device for inference ('cpu' or 'cuda').",
    )
    parser.add_argument(
        "--backbone", type=str, default="resnet18",
        choices=["resnet18", "wide_resnet50_2"],
        help="Backbone model to use.",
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
        "--sigma", type=float, default=2.0,
        help="Standard deviation for Gaussian smoothing.",
    )
    args = parser.parse_args()

    run_inference(
        image_path=args.image_path,
        category=args.category,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        device=args.device,
        sigma=args.sigma,
        image_size=args.image_size,
        crop_size=args.crop_size,
    )


if __name__ == "__main__":
    main()
