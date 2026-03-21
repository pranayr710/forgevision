import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import config


class MVTecDataset(Dataset):
    def __init__(self, root_dir, category, is_train=True):
        """
        Args:
            root_dir  : Base directory of the MVTec AD dataset.
            category  : Category folder name (e.g. 'hazelnut', 'screw').
            is_train  : If True, loads only 'train/good' images (no leakage).
                        If False, loads all test images (good + defective).
        """
        self.is_train = is_train
        self.image_paths = []
        self.labels = []  # 0 = normal, 1 = defective

        if is_train:
            img_dir = os.path.join(root_dir, category, 'train', 'good')
            if not os.path.exists(img_dir):
                raise FileNotFoundError(
                    f"Training directory not found: {img_dir}\n"
                    "Check DATASET_PATH and CATEGORY in config.py."
                )
            for img_name in sorted(os.listdir(img_dir)):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(img_dir, img_name))
                    self.labels.append(0)
        else:
            test_dir = os.path.join(root_dir, category, 'test')
            if not os.path.exists(test_dir):
                raise FileNotFoundError(
                    f"Test directory not found: {test_dir}\n"
                    "Check DATASET_PATH and CATEGORY in config.py."
                )
            for defect_type in sorted(os.listdir(test_dir)):
                defect_dir = os.path.join(test_dir, defect_type)
                if not os.path.isdir(defect_dir):
                    continue
                label = 0 if defect_type == 'good' else 1
                for img_name in sorted(os.listdir(defect_dir)):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.image_paths.append(os.path.join(defect_dir, img_name))
                        self.labels.append(label)

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"No images found in {'train' if is_train else 'test'} split "
                f"for category '{category}' at '{root_dir}'."
            )

        # FIX HIGH PRIORITY #4: Remove RandomRotation from training transform.
        # PatchCore builds a memory bank of patch embeddings that represent the true
        # distribution of normal patches. Augmenting with rotation introduces near-duplicate
        # off-distribution patches, inflating the bank and masking subtle real defects.
        # Both train and test use the SAME deterministic pipeline for consistency.
        self.transform = transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.CenterCrop(config.CROP_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.MEAN, std=config.STD),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        label = self.labels[idx]
        return image, label, img_path
