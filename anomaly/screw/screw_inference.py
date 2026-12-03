import torch
import cv2
import os
import numpy as np
from PIL import Image
from torchvision import transforms
from model import FeatureExtractor
from memory_bank import MemoryBank

class ScrewDetector:
    def __init__(self, model_path=None, device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        self.model = FeatureExtractor().to(self.device).eval()
        self.mb = MemoryBank()
        
        if model_path is None:
            # Default lookup
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(base_dir, 'memory_bank_perfect.pt')
            
        print(f"[INFO] Loading memory bank from {model_path}...")
        self.mb.load(model_path, self.device)
        
        # Standard ImageNet normalization
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])
        
        self.threshold = 1.0  # Fixed Safe Threshold (0% False Positive)

    def infer(self, image_bgr):
        """
        Runs the full PatchCore anomaly detection pipeline.
        :param image_bgr: Input image in BGR format (OpenCV style).
        :return: Dict containing anomaly_score, is_defective, and visualization components.
        """
        # 1. Preprocess
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(image_rgb)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        orig_res = (image_bgr.shape[1], image_bgr.shape[0])
        
        # 2. Extract Features
        with torch.no_grad():
            features = self.model(tensor) # (1, C, H, W)
        
        B, C, H, W = features.shape
        f_flat = features[0].permute(1,2,0).contiguous().view(-1, C)
        
        # 3. PatchCore Distance Scoring
        distances = torch.cdist(f_flat, self.mb.bank, p=2) 
        topk_dist, _ = torch.topk(distances, k=9, largest=False, dim=1)
        s_star = topk_dist[:, 0]
        weight = 1.0 - (torch.exp(s_star) / torch.sum(torch.exp(topk_dist), dim=1))
        patch_scores = (s_star * weight).view(H, W).cpu().numpy()
        
        # 4. Calibration & Metric (Top 1% average)
        flattened = patch_scores.flatten()
        k_val = max(1, int(len(flattened) * 0.01))
        anomaly_score = float(np.sort(flattened)[-k_val:].mean())
        is_defective = anomaly_score > self.threshold
        
        # 5. Visualizations
        # Heatmap Generation
        scores_clamped = np.copy(patch_scores)
        clamp_threshold = np.percentile(patch_scores, 0.5)
        scores_clamped[scores_clamped < clamp_threshold] = 0 
        
        scores_resized = cv2.resize(scores_clamped, orig_res, interpolation=cv2.INTER_LANCZOS4)
        scores_blurred = cv2.GaussianBlur(scores_resized, (5, 5), 1.0)
        
        vmin = np.percentile(scores_blurred, 2.0)
        vmax = np.percentile(scores_blurred, 99.0)
        vmax = max(vmax, 0.1)
        norm_scores = np.clip((scores_blurred - vmin) / vmax * 255.0, 0, 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(norm_scores, cv2.COLORMAP_JET)
        
        # Defect Mask Generation
        mask_thresh = np.percentile(scores_blurred, 99.5)
        if not is_defective:
            mask_thresh = max(mask_thresh, np.percentile(scores_blurred, 99.8))
        mask = (scores_blurred > mask_thresh).astype(np.uint8) * 255
        
        # Noise removal & connected components
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask // 255, connectivity=8)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask = (labels == largest_label).astype(np.uint8) * 255
            
        # Suppress tiny defects (<0.3% area)
        h, w = mask.shape
        if np.sum(mask) < 0.003 * h * w:
            mask[:] = 0
            
        # Final Overlay
        alpha = np.clip(scores_blurred / vmax * 0.7, 0, 0.6)[:, :, np.newaxis]
        overlay = (image_bgr * (1 - alpha) + heatmap * alpha).astype(np.uint8)
        
        return {
            "anomaly_score": anomaly_score,
            "is_defective": is_defective,
            "overlay": overlay,
            "heatmap": heatmap,
            "mask": mask
        }

if __name__ == "__main__":
    # Quick test logic
    import sys
    if len(sys.argv) > 1:
        test_img_path = sys.argv[1]
        img = cv2.imread(test_img_path)
        if img is not None:
            detector = ScrewDetector()
            result = detector.infer(img)
            print(f"Classification: {'DEFECTIVE' if result['is_defective'] else 'NORMAL'}")
            print(f"Score: {result['anomaly_score']:.4f}")
            cv2.imwrite("result_overlay.jpg", result['overlay'])
        else:
            print("Failed to load image")
