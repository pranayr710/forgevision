"""
PaDiM — Patch Distribution Modeling for Anomaly Detection.

Architecture overview:
1. A pre-trained ResNet-18 backbone extracts multi-scale features from
   layers 1–3. These capture low-level textures (layer 1) through
   mid-level semantic patterns (layer 3).
2. Features are up-sampled to a common spatial resolution and concatenated
   to form a rich per-patch descriptor vector.
3. During training (fitting), the mean and covariance of these descriptors
   are computed for each spatial position across all 'good' training images.
4. During inference, the Mahalanobis distance of each patch's descriptor
   from its learned Gaussian yields a pixel-level anomaly map.
5. The image-level anomaly score is the maximum value in the map.

Reference: Defard et al., "PaDiM: a Patch Distribution Modeling Framework
           for Anomaly Detection and Localization", ICPR 2021.
"""

import pickle


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import mahalanobis
from torchvision.models import resnet18, ResNet18_Weights, wide_resnet50_2, Wide_ResNet50_2_Weights
from tqdm import tqdm
from pathlib import Path
from typing import List, Optional, Tuple


class FeatureExtractor(nn.Module):
    """Extract intermediate features from a pre-trained ResNet-18.

    Registers forward hooks on selected layers to capture activations
    during a forward pass.
    """

    def __init__(self, backbone_type: str = "resnet18", layer_indices: List[int] = None) -> None:
        super().__init__()
        self.backbone_type = backbone_type
        self.layer_indices = layer_indices or [1, 2, 3]

        # Load selected backbone
        if backbone_type == "resnet18":
            self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        elif backbone_type == "wide_resnet50_2":
            self.backbone = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_type}")
            
        self.backbone.eval()

        # Freeze all parameters
        for param in self.backbone.parameters():
            param.requires_grad = False

        # for feature storage
        self.features = {}

        # Register hooks on selected layers to extract output of the layers
        self._hooks = []
        layer_map = {
            1: self.backbone.layer1,
            2: self.backbone.layer2,
            3: self.backbone.layer3,
            4: self.backbone.layer4,
        }
        for idx in self.layer_indices:
            hook = layer_map[idx].register_forward_hook(self._make_hook(idx))
            self._hooks.append(hook)

    def _make_hook(self, layer_idx: int):
        """Create a forward hook that stores the layer's output."""
        def hook_fn(module, input, output):
            self.features[layer_idx] = output.detach()
        return hook_fn

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Run forward pass and return multi-scale features.

        Args:
            x: Input tensor of shape (B, 3, H, W).

        Returns:
            List of feature tensors, one per selected layer.
        """
        self.features.clear()
        _ = self.backbone(x)
        return [self.features[idx] for idx in self.layer_indices]


class PaDiMModel:
    """PaDiM anomaly detection model.

    Learns a multivariate Gaussian distribution per patch position from
    'good' training images, then scores test images by Mahalanobis distance.

    Args:
        layer_indices: Which ResNet layers to use for features.
        n_features: Number of feature dimensions after random projection.
        device: Torch device ('cpu' or 'cuda').
        seed: Random seed for reproducible dimension selection.
    """

    def __init__(
        self,
        backbone_type: str = "resnet18",
        layer_indices: List[int] = None,
        n_features: int = 100,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.backbone_type = backbone_type
        self.layer_indices = layer_indices or [1, 2, 3]
        self.n_features = n_features
        self.device = torch.device(device)
        self.seed = seed
        self.input_size: Optional[Tuple[int, int]] = None   # (H_img, W_img)

        self.feature_extractor = FeatureExtractor(self.backbone_type, self.layer_indices)
        self.feature_extractor.to(self.device)

        # Fitted parameters (set during fit())
        self.patch_means: Optional[np.ndarray] = None           # (H*W, n_features)
        self.patch_covariances: Optional[np.ndarray] = None     # (H*W, n_features, n_features)
        self.patch_inv_covariances: Optional[np.ndarray] = None # (H*W, n_features, n_features)
        self.selected_dims: Optional[np.ndarray] = None         # (n_features,)
        self.spatial_size: Optional[Tuple[int, int]] = None     # (H, W) of feature map

    def _embed_batch(self, images: torch.Tensor) -> np.ndarray:
        """Extract and concatenate multi-scale features for a batch.

        Features from different layers are up-sampled to the largest spatial
        resolution and concatenated along the channel dimension.

        Args:
            images: Batch of images, shape (B, 3, H, W).

        Returns:
            Embedding array of shape (B, total_channels, H_feat, W_feat).
        """
        features = self.feature_extractor(images.to(self.device))

        # Upsampling all features to the spatial size of the first (which is largest) layer
        target_size = features[0].shape[2:]
        aligned = []
        for feat in features:
            if feat.shape[2:] != target_size:
                feat = F.interpolate(
                    feat, size=target_size, mode="bilinear", align_corners=False
                )
            aligned.append(feat)

        # Concatenation along channel dimension: (B, C_total, H, W)
        embedding = torch.cat(aligned, dim=1)
        return embedding.cpu().numpy()

    def fit(self, dataloader: torch.utils.data.DataLoader) -> None:
        """Learn the normal distribution from 'good' training images.

        Extracts features from all training images, selects a random subset
        of dimensions, and computes per-patch mean and covariance.

        Args:
            dataloader: DataLoader yielding training samples.
        """
        print("Extracting training features...")
        embeddings = []

        for batch in tqdm(dataloader, desc="Feature extraction"):
            images = batch["image"]
            emb = self._embed_batch(images)
            embeddings.append(emb)

        # (N_train, C_total, H, W)
        embeddings = np.concatenate(embeddings, axis=0)
        n_samples, total_channels, h, w = embeddings.shape
        self.spatial_size = (h, w)
        # Infer input size from dataloader sample image
        sample_img = next(iter(dataloader))["image"]
        self.input_size = (sample_img.shape[2], sample_img.shape[3])

        print(f"Embedding shape: {embeddings.shape} "
              f"({n_samples} images, {total_channels} channels, {h}×{w} patches)")

        # Random dimension selection for efficiency
        rng = np.random.RandomState(self.seed)
        n_select = min(self.n_features, total_channels)
        self.selected_dims = rng.choice(total_channels, n_select, replace=False)
        self.selected_dims.sort()

        # Select dimensions: (N, n_features, H, W)
        embeddings = embeddings[:, self.selected_dims, :, :]

        # Reshape to (H*W, N, n_features) for per-patch statistics
        embeddings = embeddings.transpose(0, 2, 3, 1)   # (N, H, W, n_features)
        embeddings = embeddings.reshape(n_samples, h * w, n_select)  # (N, H*W, n_features)
        embeddings = embeddings.transpose(1, 0, 2)        # (H*W, N, n_features)

        # Compute per-patch mean and covariance
        print("Computing patch statistics...")
        n_patches = h * w
        self.patch_means = np.zeros((n_patches, n_select), dtype=np.float32)
        self.patch_covariances = np.zeros(
            (n_patches, n_select, n_select), dtype=np.float32
        )
        self.patch_inv_covariances = np.zeros(
            (n_patches, n_select, n_select), dtype=np.float32
        )

        # Regularization term for covariance stability
        reg = 0.01 * np.eye(n_select, dtype=np.float32)

        for i in tqdm(range(n_patches), desc="Fitting Gaussians"):
            patch_features = embeddings[i]  # (N, n_features)
            self.patch_means[i] = patch_features.mean(axis=0)
            cov = np.cov(patch_features, rowvar=False) + reg
            self.patch_covariances[i] = cov
            self.patch_inv_covariances[i] = np.linalg.inv(cov)

        print("Fitting complete.")

    # To predict batch of images

    def predict(self, images: torch.Tensor, sigma: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
        """Compute anomaly scores and maps for a batch of images.

        Args:
            images: Batch of images, shape (B, 3, H, W).
            sigma: Standard deviation for Gaussian smoothing.

        Returns:
            scores: Image-level anomaly scores, shape (B,).
            maps: Pixel-level anomaly maps, shape (B, H_img, W_img).
                  H_img, W_img match the input crop size (224).
        """
        if self.patch_means is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")

        embeddings = self._embed_batch(images)  # (B, C, H, W)
        embeddings = embeddings[:, self.selected_dims, :, :]  # (B, n_feat, H, W)

        batch_size = embeddings.shape[0]
        h, w = self.spatial_size
        n_patches = h * w
        n_feat = len(self.selected_dims)

        # Reshape: (B, n_feat, H, W) → (B, H*W, n_feat)
        embeddings = embeddings.transpose(0, 2, 3, 1).reshape(batch_size, n_patches, n_feat)

        # Compute Mahalanobis distance for each patch using vectorized operations
        # dist = sqrt((x-mu)^T * Sigma^-1 * (x-mu))
        diff = embeddings - self.patch_means.reshape(1, n_patches, n_feat)
        
        # Using Einstein summation for efficiency
        # 'bid' -> batch, index, dim (diff)
        # 'idj' -> index, dim, dim (inv_cov)
        # 'bij' -> batch, index, dim (diff)
        # Result 'bi' -> batch, index (distance squared)
        dist_sq = np.einsum('bid,idj,bij->bi', diff, self.patch_inv_covariances, diff)
        dist_maps = np.sqrt(np.maximum(dist_sq, 0))

        # Reshape to spatial: (B, H, W)
        dist_maps = dist_maps.reshape(batch_size, h, w)

        # Up-sample anomaly map to input resolution
        dist_maps_tensor = torch.from_numpy(dist_maps).unsqueeze(1)  # (B, 1, H, W)
        anomaly_maps = F.interpolate(
            dist_maps_tensor, size=self.input_size, mode="bilinear", align_corners=False
        )
        anomaly_maps = anomaly_maps.squeeze(1).numpy()

        # Apply Gaussian smoothing for cleaner maps
        from scipy.ndimage import gaussian_filter
        for b in range(batch_size):
            anomaly_maps[b] = gaussian_filter(anomaly_maps[b], sigma=sigma)

        # Image-level score = max of the anomaly map
        scores = anomaly_maps.reshape(batch_size, -1).max(axis=1)

        return scores, anomaly_maps
    
    # To predict single image 

    def predict_single(self, image: torch.Tensor, sigma: float = 4.0) -> Tuple[float, np.ndarray]:
        """Predict anomaly score and map for a single image.

        Args:
            image: Single image tensor, shape (3, H, W) or (1, 3, H, W).
            sigma: Smoothing sigma.

        Returns:
            score: Image-level anomaly score (scalar).
            anomaly_map: Pixel-level anomaly map.
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)

        scores, maps = self.predict(image, sigma=sigma)
        return float(scores[0]), maps[0]

    def save(self, save_path: str) -> None:
        """Save fitted model parameters to disk.

        Args:
            save_path: Path to save the model file (.pkl).
        """
        if self.patch_means is None:
            raise RuntimeError("Cannot save an unfitted model.")

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        state = {
            "backbone_type": self.backbone_type,
            "patch_means": self.patch_means,
            "patch_covariances": self.patch_covariances,
            "patch_inv_covariances": self.patch_inv_covariances,
            "selected_dims": self.selected_dims,
            "spatial_size": self.spatial_size,
            "input_size": self.input_size,
            "layer_indices": self.layer_indices,
            "n_features": self.n_features,
            "seed": self.seed,
        }

        with open(save_path, "wb") as f:
            pickle.dump(state, f)

        print(f"Model saved to {save_path}")

    def load(self, load_path: str) -> None:
        """Load fitted model parameters from disk.

        Args:
            load_path: Path to the saved model file (.pkl).
        """
        load_path = Path(load_path)
        if not load_path.exists():
            raise FileNotFoundError(f"Model file not found: {load_path}")

        with open(load_path, "rb") as f:
            state = pickle.load(f)

        self.backbone_type = state.get("backbone_type", "resnet18")
        self.layer_indices = state["layer_indices"]
        self.feature_extractor = FeatureExtractor(self.backbone_type, self.layer_indices)
        self.feature_extractor.to(self.device)

        self.patch_means = state["patch_means"]
        self.patch_covariances = state["patch_covariances"]
        
        # Load pre-computed inverse covariance if available, otherwise compute it (backward compatibility)
        if "patch_inv_covariances" in state:
            self.patch_inv_covariances = state["patch_inv_covariances"]
        else:
            print("Legacy model detected: computing inverse covariances...")
            n_patches = self.patch_covariances.shape[0]
            self.patch_inv_covariances = np.zeros_like(self.patch_covariances)
            for i in range(n_patches):
                self.patch_inv_covariances[i] = np.linalg.inv(self.patch_covariances[i])

        self.selected_dims = state["selected_dims"]
        self.spatial_size = state["spatial_size"]
        self.input_size = state.get("input_size", (224, 224))
        self.layer_indices = state["layer_indices"]
        self.n_features = state["n_features"]
        self.seed = state["seed"]

        print(f"Model loaded from {load_path}")
