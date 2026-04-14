"""
Evaluation script for PaDiM anomaly detection model.

Evaluates on the MVTec AD test set and reports:
- Image-level AUROC
- Pixel-level AUROC
- F1-Score with optimal threshold (via Youden's J statistic)

The optimal threshold is selected as the point on the ROC curve that
maximizes (TPR - FPR), also known as Youden's J statistic.  This is a
principled, data-driven approach that does not require manual tuning.

Usage:
    python -m src.evaluate --category screw --data_path data/
"""

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    auc,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm

from src.dataset import get_dataloader
from src.model import PaDiMModel
from src.utils import denormalize, plot_evaluation_results


def compute_metrics(
    image_labels: np.ndarray,
    image_scores: np.ndarray,
    pixel_masks: np.ndarray,
    pixel_maps: np.ndarray,
) -> Dict[str, float]:
    """Compute all evaluation metrics.

    Args:
        image_labels: Ground truth labels (0/1), shape (N,).
        image_scores: Predicted image-level scores, shape (N,).
        pixel_masks: Ground truth masks, shape (N, H, W).
        pixel_maps: Predicted anomaly maps, shape (N, H, W).

    Returns:
        Dictionary of metric names to values.
    """
    metrics = {}

    # Image-level metrics 

    metrics["image_auroc"] = roc_auc_score(image_labels, image_scores)

    # Optimal threshold calculation
    fpr, tpr, thresholds = roc_curve(image_labels, image_scores)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = thresholds[optimal_idx]
    # print(thresholds[:10])
    metrics["optimal_threshold"] = float(optimal_threshold)

    # F1 at optimal threshold calculation
    predicted_labels = (image_scores >= optimal_threshold).astype(int)
    metrics["image_f1"] = f1_score(image_labels, predicted_labels)

    # Additional image-level stats
    metrics["image_tpr_at_threshold"] = float(tpr[optimal_idx])
    metrics["image_fpr_at_threshold"] = float(fpr[optimal_idx])

    # --- Pixel-level metrics ---
    # Flatten for pixel-level AUROC
    flat_masks = pixel_masks.flatten()
    flat_maps = pixel_maps.flatten()
    # print(flat_masks[:15])
    # print(flat_maps[:15])
    # Only compute pixel AUROC if there are both positive and negative pixels
    if flat_masks.max() > 0 and flat_masks.min() == 0:
        metrics["pixel_auroc"] = roc_auc_score(flat_masks, flat_maps)
    else:
        metrics["pixel_auroc"] = float("nan")

    # print(metrics["pixel_auroc"])
    return metrics


def plot_roc_curve(
    labels: np.ndarray,
    scores: np.ndarray,
    auroc: float,
    optimal_threshold: float,
    title: str,
    save_path: str,
) -> None:
    """Plot and save the ROC curve with the optimal operating point marked.

    Args:
        labels: Ground truth labels.
        scores: Predicted scores.
        auroc: Area under the ROC curve.
        optimal_threshold: The chosen threshold.
        title: Plot title.
        save_path: Path to save the figure.
    """
    fpr, tpr, thresholds = roc_curve(labels, scores)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, "b-", linewidth=2, label=f"ROC (AUROC = {auroc:.4f})")
    plt.plot(
        fpr[optimal_idx], tpr[optimal_idx], "ro", markersize=10,
        label=f"Optimal (thresh={optimal_threshold:.4f})"
    )
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def evaluate_category(
    category: str,
    data_path: str,
    model_dir: str,
    results_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    device: str = "cpu",
    n_visualizations: int = 10,
    image_size: int = 256,
    crop_size: int = 224,
    layer_indices: List[int] = None,
    sigma: float = 4.0,
) -> Dict[str, float]:
    """Evaluate PaDiM model on a single category.

    Args:
        category: MVTec AD category.
        data_path: Root dataset directory.
        model_dir: Directory containing trained models.
        results_dir: Directory to save results.
        batch_size: Evaluation batch size.
        num_workers: DataLoader worker count.
        device: Torch device.
        n_visualizations: Number of samples to visualize.

    Returns:
        Dictionary of evaluation metrics.
    """
    print(f"\n{'='*60}")
    print(f"  Evaluating PaDiM for category: {category}")
    print(f"{'='*60}")

    # Load model
    model = PaDiMModel(device=device, layer_indices=layer_indices or [1, 2, 3])
    model_path = Path(model_dir) / f"padim_{category}.pkl"
    model.load(str(model_path))

    # Create test dataloader
    test_loader = get_dataloader(
        root=data_path,
        category=category,
        split="test",
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        crop_size=crop_size,
    )
    print(f"Test samples: {len(test_loader.dataset)}")

    # Run predictions
    all_labels = []
    all_scores = []
    all_masks = []
    all_maps = []
    all_images = []
    all_defect_types = []

    for batch in tqdm(test_loader, desc="Evaluating"):
        images = batch["image"]
        labels = batch["label"].numpy()
        masks = batch["mask"].squeeze(1).numpy()  # (B, H, W)

        scores, anomaly_maps = model.predict(images, sigma=sigma)

        all_labels.append(labels)
        all_scores.append(scores)
        all_masks.append(masks)
        all_maps.append(anomaly_maps)
        all_images.append(images)
        all_defect_types.extend(batch["defect_type"])

    all_labels = np.concatenate(all_labels)
    all_scores = np.concatenate(all_scores)
    all_masks = np.concatenate(all_masks)
    all_maps = np.concatenate(all_maps)
    all_images = torch.cat(all_images)

    # Compute metrics
    metrics = compute_metrics(all_labels, all_scores, all_masks, all_maps)

    # Print results
    print(f"\n{'─'*40}")
    print(f"  Results for {category}")
    print(f"{'─'*40}")
    print(f"  Image-level AUROC : {metrics['image_auroc']:.4f}")
    print(f"  Pixel-level AUROC : {metrics['pixel_auroc']:.4f}")
    print(f"  Image F1-Score    : {metrics['image_f1']:.4f}")
    print(f"  Optimal Threshold : {metrics['optimal_threshold']:.4f}")
    print(f"  TPR @ Threshold   : {metrics['image_tpr_at_threshold']:.4f}")
    print(f"  FPR @ Threshold   : {metrics['image_fpr_at_threshold']:.4f}")
    print(f"{'─'*40}")

    # Save results
    cat_results_dir = Path(results_dir) / category
    cat_results_dir.mkdir(parents=True, exist_ok=True)

    # Save metrics JSON
    with open(cat_results_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Plot ROC curve
    plot_roc_curve(
        all_labels, all_scores,
        metrics["image_auroc"], metrics["optimal_threshold"],
        f"Image-level ROC — {category}",
        str(cat_results_dir / "roc_curve.png"),
    )

    # Save sample visualizations
    viz_dir = cat_results_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Select diverse samples for visualization
    anomalous_indices = np.where(all_labels == 1)[0]
    good_indices = np.where(all_labels == 0)[0]
    n_anom = min(n_visualizations, len(anomalous_indices))
    n_good = min(max(2, n_visualizations - n_anom), len(good_indices))

    viz_indices = list(anomalous_indices[:n_anom]) + list(good_indices[:n_good])

    for i, idx in enumerate(viz_indices):
        img_np = denormalize(all_images[idx])
        gt_mask = all_masks[idx] if all_labels[idx] == 1 else None

        plot_evaluation_results(
            image=img_np,
            anomaly_map=all_maps[idx],
            gt_mask=gt_mask,
            score=all_scores[idx],
            label=all_labels[idx],
            defect_type=all_defect_types[idx],
            save_path=str(viz_dir / f"sample_{i:03d}_{all_defect_types[idx]}.png"),
        )
        plt.close("all")

    print(f"Results saved to {cat_results_dir}/")
    return metrics


def main() -> None:
    """Parse arguments and run evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate PaDiM model on MVTec AD test set."
    )
    parser.add_argument(
        "--category", type=str, nargs="+", default=["screw"],
        help="Categories to evaluate.",
    )
    parser.add_argument(
        "--data_path", type=str, default="data",
        help="Root directory of the MVTec AD dataset.",
    )
    parser.add_argument(
        "--model_dir", type=str, default="models",
        help="Directory containing trained models.",
    )
    parser.add_argument(
        "--results_dir", type=str, default="results",
        help="Directory to save evaluation results.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size for evaluation.",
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
        "--sigma", type=float, default=2.0,
        help="Standard deviation for Gaussian smoothing.",
    )
    parser.add_argument(
       "--n_visualizations", type=int, default=10,
        help="Number of samples to visualize per category.",
    )
    args = parser.parse_args()

    all_metrics = {}
    for category in args.category:
        metrics = evaluate_category(
            category=category,
            data_path=args.data_path,
            model_dir=args.model_dir,
            results_dir=args.results_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            n_visualizations=args.n_visualizations,
            image_size=args.image_size,
            crop_size=args.crop_size,
            layer_indices=args.layers,
            sigma=args.sigma,
        )
        all_metrics[category] = metrics

    # Print summary
    print(f"\n{'='*60}")
    print("  EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"{'Category':<15} {'Img AUROC':<12} {'Pix AUROC':<12} {'F1':<10}")
    print(f"{'─'*49}")
    for cat, m in all_metrics.items():
        print(f"{cat:<15} {m['image_auroc']:<12.4f} {m['pixel_auroc']:<12.4f} {m['image_f1']:<10.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
