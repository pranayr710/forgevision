import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import config

class MVTecDataset(Dataset):
    def __init__(self, root_dir, category, is_train=True):
        """
        root_dir: Base directory containing MVTec dataset
        category: Category name (e.g., 'hazelnut')
        is_train: If True, load only good images for training.
                  If False, load all test images (good and defective).
        """
        self.is_train = is_train
        self.image_paths = []
        self.labels = [] # 0 for good, 1 for defect

        if is_train:
            img_dir = os.path.join(root_dir, category, 'train', 'good')
            if os.path.exists(img_dir):
                for img_name in os.listdir(img_dir):
                    if img_name.endswith(('.png', '.jpg', '.jpeg')):
                        self.image_paths.append(os.path.join(img_dir, img_name))
                        self.labels.append(0)
            else:
                print(f"Warning: Training directory {img_dir} not found.")
        else:
            test_dir = os.path.join(root_dir, category, 'test')
            if os.path.exists(test_dir):
                for defect_type in os.listdir(test_dir):
                    defect_dir = os.path.join(test_dir, defect_type)
                    if not os.path.isdir(defect_dir): continue
                    label = 0 if defect_type == 'good' else 1
                    for img_name in os.listdir(defect_dir):
                        if img_name.endswith(('.png', '.jpg', '.jpeg')):
                            self.image_paths.append(os.path.join(defect_dir, img_name))
                            self.labels.append(label)
            else:
                print(f"Warning: Test directory {test_dir} not found.")

        if self.is_train:
            self.transform = transforms.Compose([
                transforms.Resize(config.IMAGE_SIZE),
                transforms.RandomRotation(degrees=5),
                transforms.CenterCrop(config.CROP_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(mean=config.MEAN, std=config.STD)
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(config.IMAGE_SIZE),
                transforms.CenterCrop(config.CROP_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(mean=config.MEAN, std=config.STD)
            ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        label = self.labels[idx]
        return image, label, img_path
