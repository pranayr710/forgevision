import torch
import cv2
import numpy as np

# [FIX] Batched Distance Computation (Prevent OOM)
def compute_distance(features, memory_bank, batch_size=1024):
    """Computes the minimum distance from features to the memory bank in batches."""
    distances = []
    
    # Ensure tensors are on the same device
    device = features.device
    memory_bank = memory_bank.to(device)
    
    for i in range(0, features.size(0), batch_size):
        batch_features = features[i:i+batch_size]
        # Calculate pairwise distance between batch and entire memory bank
        d = torch.cdist(batch_features, memory_bank)
        # Get the minimum distance to the memory bank for each patch in the batch
        distances.append(d.min(dim=1)[0])
    return torch.cat(distances)

def generate_heatmap(patch_scores, spatial_shape, original_image_shape=(256, 256)):
    """Generates a color heatmap from patch anomaly scores."""
    H, W = spatial_shape
    # Reshape patch scores -> (H, W)
    score_map = patch_scores.reshape(H, W).cpu().numpy()
    
    # [FIX] Safe Heatmap Normalization
    heatmap = (score_map - score_map.min()) / (score_map.max() - score_map.min() + 1e-8)
    
    # Upsample -> 256x256
    heatmap_resized = cv2.resize(heatmap, original_image_shape, interpolation=cv2.INTER_LINEAR)
    
    # Apply Gaussian blur
    heatmap_blurred = cv2.GaussianBlur(heatmap_resized, (15, 15), 0)
    
    # Apply OpenCV COLORMAP_JET (convert to uint8 0-255 first)
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_blurred), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    return heatmap_colored, heatmap_blurred

def overlay_heatmap(image_tensor, heatmap_colored, alpha=0.5):
    """Overlays the colormap heatmap onto the original image."""
    # Inverse normalization for the original image
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(image_tensor.device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(image_tensor.device)
    
    img_np = (image_tensor * std) + mean
    img_np = img_np.clamp(0, 1).cpu().permute(1, 2, 0).numpy()
    img_np = np.uint8(255 * img_np)
    
    # Overlay overlap
    overlayed = cv2.addWeighted(img_np, 1 - alpha, heatmap_colored, alpha, 0)
    return overlayed
