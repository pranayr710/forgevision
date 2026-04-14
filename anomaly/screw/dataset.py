import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class MVTecDataset(Dataset):
    def __init__(self, root_dir, category='screw', is_train=True):
        self.root_dir = root_dir.rstrip('/')
        self.category = category
        self.is_train = is_train
        
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        
        self.image_paths = []
        self.labels = []
        
        if is_train:
            good_dir = os.path.join(self.root_dir, 'train/good')
            for img_name in os.listdir(good_dir):
                if img_name.lower().endswith(('.png', '.jpg')):
                    path = os.path.join(good_dir, img_name)
                    self.image_paths.append(path)
                    self.labels.append(0)
        else:
            test_dir = os.path.join(self.root_dir, 'test')
            for defect_type in os.listdir(test_dir):
                defect_dir = os.path.join(test_dir, defect_type)
                if os.path.isdir(defect_dir):
                    label = 0 if defect_type == 'good' else 1
                    for img_name in os.listdir(defect_dir):
                        if img_name.lower().endswith(('.png', '.jpg')):
                            path = os.path.join(defect_dir, img_name)
                            self.image_paths.append(path)
                            self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        return image, self.labels[idx], img_path
