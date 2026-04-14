"""
MVTec AD Dataset Loader.

Provides a PyTorch Dataset for loading MVTec Anomaly Detection images.
Training uses only 'good' (defect-free) images; testing includes all defect
types plus their ground-truth segmentation masks.

Preprocessing strategy (industrial context):
- Resize to 256 then CenterCrop to 224: ensures consistent input for the
  pre-trained ResNet backbone without introducing border artifacts.
- ImageNet normalization: required because the backbone was pre-trained on
  ImageNet and expects the same distribution.
- No aggressive augmentation: PaDiM models stable feature distributions
  from 'good' images — heavy augmentation would blur the normality boundary.
"""

import os
from pathlib import Path
from typing import Optional, Tuple

import torch
from PIL import Image


from torch.utils.data import Dataset
from torchvision import transforms

# https://stackoverflow.com/questions/58151507/why-pytorch-officially-use-mean-0-485-0-456-0-406-and-std-0-229-0-224-0-2
# Refer this for why ImageNet mean and standard deviation is used for normalization

# ImageNet statistics for normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(
    image_size: int = 256,
    crop_size: int = 224,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (image_transform, mask_transform) for the MVTec pipeline.

    Args:
        image_size: Size to resize images to before cropping.
        crop_size: Size of the center crop (model input size).

    Returns:
        Tuple of (image transform, mask transform).
    """
    image_transform = transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    mask_transform = transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.NEAREST),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
    ])

    return image_transform, mask_transform


class MVTecDataset(Dataset):
    """MVTec Anomaly Detection dataset.

    Directory structure expected:
        
        {root}/{category}/train/good/*.png
        {root}/{category}/test/{defect_type}/*.png
        {root}/{category}/ground_truth/{defect_type}/*.png

    Args:
        root: Root directory of the MVTec AD dataset.
        category: Product category (e.g. 'screw').
        split: 'train' or 'test'.
        image_size: Resize dimension before cropping.
        crop_size: Center crop dimension (model input).
    """

    def __init__(
        self,
        root: str,
        category: str,
        split: str = "train",
        image_size: int = 256,
        crop_size: int = 224,
    ) -> None:
        assert split in ("train", "test"), f"split must be 'train' or 'test', got '{split}'"

        self.root = Path(root)
        self.category = category
        self.split = split

        self.image_transform, self.mask_transform = get_transforms(image_size, crop_size)

        self.image_paths = []
        self.mask_paths = []
        self.labels = []        # 0 = good, 1 = anomalous
        self.defect_types = []

        self._load_paths()

    def _load_paths(self) -> None:
        """Discover image and mask file paths."""
        category_dir = self.root / self.category / self.split
        gt_dir = self.root / self.category / "ground_truth"

        if not category_dir.exists():
            raise FileNotFoundError(
                f"Category directory not found: {category_dir}. "
                f"Please download the MVTec AD dataset first."
            )

        defect_types = sorted(os.listdir(category_dir))

        for defect_type in defect_types:
            defect_dir = category_dir / defect_type
            if not defect_dir.is_dir():
                continue

            is_good = (defect_type == "good")
            image_files = sorted(
                p for p in defect_dir.iterdir()
                if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")
            )

            for img_path in image_files:
                self.image_paths.append(img_path)
                self.labels.append(0 if is_good else 1)

                # if anamalous label is 1 else 0 

                self.defect_types.append(defect_type)

                # Ground truth mask (only for test anomalous images)
                if not is_good and self.split == "test":
                    mask_name = img_path.stem + "_mask" + img_path.suffix
                    mask_path = gt_dir / defect_type / mask_name
                    self.mask_paths.append(mask_path if mask_path.exists() else None)
                else:
                    self.mask_paths.append(None)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        """Return a sample dict with keys: image, label, mask, path, defect_type."""
        image = Image.open(self.image_paths[idx]).convert("RGB")
        image = self.image_transform(image)

        label = self.labels[idx]

        # Load ground truth mask if available
        if self.mask_paths[idx] is not None and self.mask_paths[idx].exists():
            mask = Image.open(self.mask_paths[idx]).convert("L")
            mask = self.mask_transform(mask)
            mask = (mask > 0.5).float()  # Binarize
        else:
            # All-zeros mask for 'good' images or missing masks
            mask = torch.zeros(1, image.shape[1], image.shape[2])

        return {
            "image": image,
            "label": label,
            "mask": mask,
            "path": str(self.image_paths[idx]),
            "defect_type": self.defect_types[idx],
        }


def get_dataloader(
    root: str,
    category: str,
    split: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 256,
    crop_size: int = 224,
) -> torch.utils.data.DataLoader:
    """Create a DataLoader for the given category and split.

    Args:
        root: Root directory of MVTec AD dataset.
        category: Product category.
        split: 'train' or 'test'.
        batch_size: Batch size.
        num_workers: Number of data loading workers.
        image_size: Resize dimension.
        crop_size: Center crop dimension.

    Returns:
        DataLoader instance.
    """
    dataset = MVTecDataset(
        root=root,
        category=category,
        split=split,
        image_size=image_size,
        crop_size=crop_size,
    )

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
