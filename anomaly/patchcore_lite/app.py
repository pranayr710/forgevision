import os
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import gradio as gr
from PIL import Image
from torchvision import transforms

import config
from model import PatchCoreModel
from utils import compute_distance, generate_heatmap, overlay_heatmap

# ==========================================
# 1. Global Model Initialization (Optimized)
# ==========================================
print("Loading model and memory bank globally...")
device = config.DEVICE

# Load frozen model globally
model = PatchCoreModel(backbone=getattr(config, 'BACKBONE', 'resnet18')).to(device)
model.eval()

# Load memory bank globally
if not os.path.exists(config.MEMORY_BANK_PATH):
    raise FileNotFoundError(f"Memory bank {config.MEMORY_BANK_PATH} not found. Train first.")
memory_bank = torch.load(config.MEMORY_BANK_PATH, map_location=device)

# Transforms
transform = transforms.Compose([
    transforms.Resize(config.IMAGE_SIZE),
    transforms.CenterCrop(config.CROP_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=config.MEAN, std=config.STD)
])

# Define default threshold (can be adjusted during calibration)
try:
    import json
    with open("threshold.json", "r") as f:
        ANOMALY_THRESHOLD = json.load(f).get("threshold", 0.80)
except:
    ANOMALY_THRESHOLD = 0.80

# ==========================================
# 2. Gradio Inference Wrapper
# ==========================================
def predict(image, gt_mask=None):
    """Gradio inference function taking a PIL image and optional mask."""
    if image is None:
        return None, "Please upload an image.", None

    # Preprocessing
    image = image.convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        # Feature extraction
        features, spatial_shape = model(image_tensor)
        
        # Normalization
        features = F.normalize(features, p=2, dim=1)
        
        # Compute distances
        patch_distances = compute_distance(features, memory_bank, batch_size=1024)
        
        # Image Score
        image_score = patch_distances.max().item()
        
    # Generate Heatmap
    heatmap_colored, _ = generate_heatmap(patch_distances, spatial_shape)
    overlayed = overlay_heatmap(image_tensor.squeeze(0), heatmap_colored)
    
    # Decision logic
    is_defective = image_score > ANOMALY_THRESHOLD
    decision = "🚨 DEFECTIVE" if is_defective else "✅ NORMAL"
    
    # Confidence heuristic
    if image_score > ANOMALY_THRESHOLD + 0.5:
        confidence = "HIGH"
    elif image_score > ANOMALY_THRESHOLD:
        confidence = "MEDIUM"
    elif image_score < ANOMALY_THRESHOLD - 0.2:
        confidence = "HIGH (Normal)"
    else:
        confidence = "LOW (Borderline)"
        
    # Format text output
    report = (
        f"**Decision**: {decision}\n\n"
        f"**Anomaly Score**: {image_score:.4f}\n\n"
        f"**Confidence**: {confidence}\n\n"
        f"*(Threshold: {ANOMALY_THRESHOLD:.4f})*"
    )
    
    # Handle Ground Truth Mask Output
    mask_out = None
    if gt_mask is not None:
        mask_gray = gt_mask.convert('L')
        mask_resized = mask_gray.resize((config.CROP_SIZE, config.CROP_SIZE), resample=Image.NEAREST)
        mask_np = np.array(mask_resized)
        mask_uint8 = np.where(mask_np > 0, 255, 0).astype(np.uint8)
        mask_out = Image.fromarray(mask_uint8)
    
    # Gradio expects RGB images, OpenCV uses BGR natively but overlay_heatmap returns RGB
    return overlayed, report, mask_out

# ==========================================
# 3. Gradio Interface Layout
# ==========================================
with gr.Blocks(title="Self-Supervised Defect Detection") as demo:
    gr.Markdown("# 🔍 Self-Supervised Defect Detection (PatchCore-Lite)")
    gr.Markdown("Upload an image of a part to inspect it for unknown defects. The model compares it against its memory of perfect parts.")
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Upload Image for Inspection")
            gt_mask_in = gr.Image(type="pil", label="Ground Truth Mask (optional)")
            run_button = gr.Button("Analyze Image", variant="primary")
            
        with gr.Column():
            output_image = gr.Image(label="Anomaly Heatmap")
            output_text = gr.Markdown(label="Inspection Report")
            gt_mask_out = gr.Image(label="Ground Truth Mask")
            
    run_button.click(fn=predict, inputs=[input_image, gt_mask_in], outputs=[output_image, output_text, gt_mask_out])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
