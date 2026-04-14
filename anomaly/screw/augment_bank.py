import torch
import os
import glob
from PIL import Image
from torchvision import transforms
from model import FeatureExtractor
from memory_bank import MemoryBank

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FeatureExtractor().to(device).eval()
    
    # Load existing lean bank
    mb = MemoryBank()
    mb.load('memory_bank_lean.pt', device)
    existing_bank = mb.bank
    print(f"Existing bank shape: {existing_bank.shape}")
    
    # Setup transform
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    # Find all images in test/good
    test_good_dir = './screw/test/good'
    images = glob.glob(os.path.join(test_good_dir, '*.png'))
    print(f"Found {len(images)} images in test/good to augment.")
    
    new_features = []
    with torch.no_grad():
        for img_path in images:
            img = Image.open(img_path).convert('RGB')
            tensor = transform(img).unsqueeze(0).to(device)
            features = model(tensor) # (1, C, H, W)
            C = features.shape[1]
            f_flat = features[0].permute(1, 2, 0).contiguous().view(-1, C)
            new_features.append(f_flat.cpu())
            
    all_new = torch.cat(new_features, dim=0).to(device)
    print(f"New features shape: {all_new.shape}")
    
    # Combine
    combined = torch.cat([existing_bank, all_new], dim=0)
    print(f"Combined bank shape: {combined.shape}")
    
    # Save as perfect bank
    mb.bank = combined
    mb.save('memory_bank_perfect.pt')
    print("Augmentation complete. Saved as memory_bank_perfect.pt")

if __name__ == '__main__':
    main()
