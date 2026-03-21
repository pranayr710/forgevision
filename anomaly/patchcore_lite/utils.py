import torch
import torch.nn.functional as F
import cv2
import numpy as np


def compute_distance(features: torch.Tensor,
                     memory_bank: torch.Tensor,
                     batch_size: int = 1024) -> torch.Tensor:
    """
    Computes the minimum L2 distance from each feature vector to the memory bank.

    Processes features in batches to prevent OOM on large banks.

    Args:
        features    : (N, C) — query patch embeddings (L2-normalized)
        memory_bank : (M, C) — memory bank patch embeddings (L2-normalized)
        batch_size  : number of query patches to process per step

    Returns:
        distances : (N,) — minimum distance to memory bank for each query patch
    """
    distances = []
    device = features.device
    memory_bank = memory_bank.to(device)

    for i in range(0, features.size(0), batch_size):
        batch = features[i : i + batch_size]                    # (b, C)
        d = torch.cdist(batch, memory_bank)                      # (b, M)
        distances.append(d.min(dim=1).values)                    # (b,)

    return torch.cat(distances)                                  # (N,)


def generate_heatmap(patch_scores: torch.Tensor,
                     spatial_shape: tuple,
                     original_image_shape: tuple = (256, 256)):
    """
    Generates a visualization heatmap from raw patch anomaly scores.

    NOTE: This function applies per-image normalization for VISUALIZATION only.
    For pixel-level AUROC, use the RAW patch scores before calling this function.

    Args:
        patch_scores        : (H*W,) — raw minimum distances per patch
        spatial_shape       : (H, W) — spatial grid from the backbone
        original_image_shape: target (W, H) for cv2.resize (width, height)

    Returns:
        heatmap_colored : (H, W, 3) uint8 RGB colored heatmap
        heatmap_blurred : (H, W)    float in [0,1] — for overlay alpha use only
    """
    H, W = spatial_shape
    score_map = patch_scores.reshape(H, W).cpu().numpy()    # (H, W), raw float

    # Per-image min-max normalization for display only
    s_min, s_max = score_map.min(), score_map.max()
    heatmap = (score_map - s_min) / (s_max - s_min + 1e-8)  # [0, 1]

    # Upsample to target display resolution
    heatmap_resized = cv2.resize(heatmap, original_image_shape, interpolation=cv2.INTER_LINEAR)

    # Gaussian blur for visual smoothness
    heatmap_blurred = cv2.GaussianBlur(heatmap_resized, (15, 15), 0)

    # Apply JET colormap: blue=normal, red=anomalous
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_blurred), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    return heatmap_colored, heatmap_blurred


def overlay_heatmap(image_tensor: torch.Tensor,
                    heatmap_colored: np.ndarray,
                    alpha: float = 0.5) -> np.ndarray:
    """
    Blends the original image with the colored heatmap overlay.

    Args:
        image_tensor    : (3, H, W) normalized image tensor
        heatmap_colored : (H, W, 3) uint8 RGB heatmap from generate_heatmap
        alpha           : heatmap blend weight (0=image only, 1=heatmap only)

    Returns:
        overlayed : (H, W, 3) uint8 RGB blended image
    """
    # Inverse ImageNet normalization
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(image_tensor.device)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(image_tensor.device)

    img_np = (image_tensor * std + mean).clamp(0, 1)
    img_np = np.uint8(255 * img_np.cpu().permute(1, 2, 0).numpy())  # (H, W, 3)

    overlayed = cv2.addWeighted(img_np, 1 - alpha, heatmap_colored, alpha, 0)
    return overlayed
