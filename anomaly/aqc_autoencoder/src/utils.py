"""
Visualization and utility functions for the AQC anomaly detection system.

Provides helpers for:
- Denormalizing images for display
- Overlaying anomaly heatmaps on original images
- Generating evaluation result visualizations
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure

from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from typing import Optional, Tuple


def denormalize(image: torch.Tensor) -> np.ndarray:
    """Convert a normalized tensor back to a displayable uint8 image.

    Args:
        image: Tensor of shape (3, H, W), ImageNet-normalized.

    Returns:
        NumPy array of shape (H, W, 3), dtype uint8, RGB.
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    img = image.cpu().clone()
    img = img * std + mean
    img = img.clamp(0, 1)
    img = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return img


def create_anomaly_overlay(
    image: np.ndarray,
    anomaly_map: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Overlay an anomaly heatmap on an image.

    Args:
        image: Original image, shape (H, W, 3), uint8, RGB.
        anomaly_map: Anomaly scores, shape (H, W), float.
        alpha: Blending factor for the heatmap overlay.

    Returns:
        Blended image with heatmap overlay, shape (H, W, 3), uint8, RGB.
    """
    # Normalize anomaly map to [0, 255]
    amap = anomaly_map.copy()
    if amap.max() > amap.min():
        amap = (amap - amap.min()) / (amap.max() - amap.min())
    else:
        amap = np.zeros_like(amap)

    amap_uint8 = (amap * 255).astype(np.uint8)

    # Apply colormap (JET)
    heatmap = cv2.applyColorMap(amap_uint8, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = (alpha * heatmap + (1 - alpha) * image).astype(np.uint8)
    return overlay


def save_anomaly_map(
    anomaly_map: np.ndarray,
    save_path: str,
    image: Optional[np.ndarray] = None,
) -> None:
    """Save an anomaly map as a heatmap image.

    If `image` is provided, saves both the standalone heatmap and the overlay.

    Args:
        anomaly_map: Anomaly scores, shape (H, W), float.
        save_path: Output file path.
        image: Optional original image for overlay.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Normalize to [0, 255]
    amap = anomaly_map.copy()
    if amap.max() > amap.min():
        amap = (amap - amap.min()) / (amap.max() - amap.min())
    else:
        amap = np.zeros_like(amap)
    amap_uint8 = (amap * 255).astype(np.uint8)

    heatmap = cv2.applyColorMap(amap_uint8, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    if image is not None:
        overlay = create_anomaly_overlay(image, anomaly_map)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(image)
        axes[0].set_title("Original")
        axes[0].axis("off")
        axes[1].imshow(heatmap)
        axes[1].set_title("Anomaly Map")
        axes[1].axis("off")
        axes[2].imshow(overlay)
        axes[2].set_title("Overlay")
        axes[2].axis("off")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.figure(figsize=(6, 6))
        plt.imshow(heatmap)
        plt.title("Anomaly Map")
        plt.axis("off")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()


def plot_evaluation_results(
    image: np.ndarray,
    anomaly_map: np.ndarray,
    gt_mask: Optional[np.ndarray],
    score: float,
    label: int,
    defect_type: str,
    save_path: Optional[str] = None,
) -> Figure:
    """Create a comprehensive visualization of a single prediction.

    Args:
        image: Original image (H, W, 3), uint8.
        anomaly_map: Predicted anomaly map (H, W).
        gt_mask: Ground truth mask (H, W) or None.
        score: Image-level anomaly score.
        label: Ground truth label (0=good, 1=anomalous).
        defect_type: Defect type string.
        save_path: Optional path to save the figure.

    Returns:
        Matplotlib Figure.
    """
    n_cols = 4 if gt_mask is not None else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))

    status = "ANOMALOUS" if label == 1 else "GOOD"
    fig.suptitle(f"{defect_type} | {status} | Score: {score:.2f}", fontsize=14)

    axes[0].imshow(image)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    overlay = create_anomaly_overlay(image, anomaly_map)
    axes[1].imshow(overlay)
    axes[1].set_title("Anomaly Overlay")
    axes[1].axis("off")

    axes[2].imshow(anomaly_map, cmap="jet")
    axes[2].set_title("Anomaly Map")
    axes[2].axis("off")

    if gt_mask is not None:
        axes[3].imshow(gt_mask, cmap="gray")
        axes[3].set_title("Ground Truth")
        axes[3].axis("off")

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
