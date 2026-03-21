"""
app.py — Gradio web UI for interactive defect inspection.

Launch:
    python app.py
Then open http://127.0.0.1:7860 in your browser.
"""

import os
import json
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import gradio as gr
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

import config
from model import PatchCoreModel
from utils import compute_distance, generate_heatmap, overlay_heatmap


# ── Global model initialization (loaded once at startup) ─────────────────────
print(f"Using device: {config.DEVICE}")
print("Loading model and memory bank...")

device = config.DEVICE
model = PatchCoreModel(backbone=getattr(config, 'BACKBONE', 'resnet18')).to(device)
model.eval()

if not os.path.exists(config.MEMORY_BANK_PATH):
    raise FileNotFoundError(
        f"Memory bank not found at '{config.MEMORY_BANK_PATH}'. Run train.py first."
    )
memory_bank = torch.load(config.MEMORY_BANK_PATH, map_location=device, weights_only=True)
print(f"Memory bank loaded: {memory_bank.shape}")

transform = transforms.Compose([
    transforms.Resize(config.IMAGE_SIZE),
    transforms.CenterCrop(config.CROP_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=config.MEAN, std=config.STD),
])

# Load calibrated threshold from calibrate.py output; fall back to midpoint if missing
try:
    with open("threshold.json", "r") as f:
        ANOMALY_THRESHOLD = float(json.load(f)["threshold"])
    print(f"Calibrated threshold loaded: {ANOMALY_THRESHOLD:.4f}")
except (FileNotFoundError, KeyError, json.JSONDecodeError):
    ANOMALY_THRESHOLD = 0.80
    print(f"threshold.json not found — using default threshold: {ANOMALY_THRESHOLD:.4f}")


# ── Inference function ────────────────────────────────────────────────────────
def predict(image, gt_mask=None):
    """Gradio inference callback. Returns: heatmap overlay, text report, GT mask."""
    if image is None:
        return None, "⚠️ Please upload an image to inspect.", None

    try:
        image = image.convert('RGB')
    except (AttributeError, UnidentifiedImageError) as e:
        return None, f"⚠️ Invalid image input: {e}", None

    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features, spatial_shape = model(image_tensor)
        features = F.normalize(features, p=2, dim=1)
        patch_distances = compute_distance(features, memory_bank, batch_size=1024)
        image_score = patch_distances.max().item()

    # Decision
    is_defective = image_score > ANOMALY_THRESHOLD
    decision     = "🚨 DEFECTIVE" if is_defective else "✅ NORMAL"
    margin       = image_score - ANOMALY_THRESHOLD
    if is_defective:
        confidence = "HIGH" if margin > 0.10 else "MEDIUM"
    else:
        confidence = "HIGH (Normal)" if abs(margin) > 0.10 else "LOW (Borderline)"

    # Heatmap overlay
    heatmap_colored, _ = generate_heatmap(patch_distances, spatial_shape)
    overlayed = overlay_heatmap(image_tensor.squeeze(0), heatmap_colored)

    report = (
        f"**Decision**: {decision}\n\n"
        f"**Anomaly Score**: `{image_score:.4f}`\n\n"
        f"**Threshold**: `{ANOMALY_THRESHOLD:.4f}` *(from calibrate.py)*\n\n"
        f"**Confidence**: {confidence}"
    )

    # Optional GT mask pass-through for side-by-side comparison
    mask_out = None
    if gt_mask is not None:
        try:
            mask_out = gt_mask.convert('L').resize(
                (config.CROP_SIZE, config.CROP_SIZE), resample=Image.NEAREST
            )
        except Exception:
            mask_out = None

    return overlayed, report, mask_out


# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(title="Self-Supervised Defect Detection") as demo:
    gr.Markdown("# 🔍 Self-Supervised Defect Detection — PatchCore-Lite")
    gr.Markdown(
        "Upload a part image to check for surface defects. "
        "The model compares against its memory of **perfect parts only** — no defect labels needed."
    )

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="📸 Part Image (Required)")
            gt_mask_in  = gr.Image(type="pil", label="🏁 Ground Truth Mask (Optional — white = defect)")
            run_button  = gr.Button("🔍 Analyze", variant="primary")

        with gr.Column():
            output_image = gr.Image(label="Anomaly Heatmap")
            output_text  = gr.Markdown(label="Inspection Report")
            gt_mask_out  = gr.Image(label="Ground Truth Mask")

    run_button.click(
        fn=predict,
        inputs=[input_image, gt_mask_in],
        outputs=[output_image, output_text, gt_mask_out]
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
