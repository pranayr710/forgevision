import os
import json
import base64
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from io import BytesIO
from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
import uvicorn

import config
from model import PatchCoreModel
from utils import compute_distance, generate_heatmap, overlay_heatmap

# ── API Initialization ──
app = FastAPI(title="DefectAI API", version="1.0.0")

# Enable CORS so the GitHub Pages frontend can access this backend from anywhere
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins (e.g. your github.io domain)
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (POST, GET, etc.)
    allow_headers=["*"],  # Allows all headers
)

# Define API routes first

print(f"Using device: {config.DEVICE}")
print("Initializing model...")

device = config.DEVICE
model = PatchCoreModel(backbone=getattr(config, 'BACKBONE', 'resnet18')).to(device)
model.eval()

print("Loading memory bank...")
if not os.path.exists(config.MEMORY_BANK_PATH):
    print(f"⚠️ Warning: Memory bank not found at '{config.MEMORY_BANK_PATH}'. Run train.py first.")
    memory_bank = None
else:
    memory_bank = torch.load(config.MEMORY_BANK_PATH, map_location=device, weights_only=True)
    print(f"Memory bank loaded: {memory_bank.shape}")

transform = transforms.Compose([
    transforms.Resize(config.IMAGE_SIZE),
    transforms.CenterCrop(config.CROP_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=config.MEAN, std=config.STD),
])

# Load calibrated threshold
try:
    with open("threshold.json", "r") as f:
        ANOMALY_THRESHOLD = float(json.load(f)["threshold"])
except (FileNotFoundError, KeyError, json.JSONDecodeError):
    ANOMALY_THRESHOLD = 0.80

@app.post("/api/inspect")
async def inspect_image(file: UploadFile = File(...)):
    if memory_bank is None:
        return {"error": "Memory bank not available. Server must run train.py first."}

    contents = await file.read()
    try:
        image = Image.open(BytesIO(contents)).convert('RGB')
    except UnidentifiedImageError:
        return {"error": "Invalid image format."}

    image_tensor = transform(image).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        features, spatial_shape = model(image_tensor)
        features = F.normalize(features, p=2, dim=1)
        patch_distances = compute_distance(features, memory_bank, batch_size=1024)
        image_score = patch_distances.max().item()

    # Decision
    is_defective = image_score > ANOMALY_THRESHOLD
    margin = image_score - ANOMALY_THRESHOLD
    if is_defective:
        confidence = "High" if margin > 0.10 else "Medium"
    else:
        confidence = "High (Normal)" if abs(margin) > 0.10 else "Low (Borderline)"

    # AI-Generated Binary Prediction Mask (Black & White Explanation)
    # 1. Threshold the raw distance map
    binary_map = (patch_distances > ANOMALY_THRESHOLD).float() * 255.0
    binary_map = binary_map.reshape(spatial_shape).cpu().numpy().astype(np.uint8)
    # 2. Resize to match the original cropped image
    resized_binary_mask = cv2.resize(binary_map, (config.CROP_SIZE, config.CROP_SIZE), interpolation=cv2.INTER_NEAREST)
    # 3. Encode to base64
    _, mask_buffer = cv2.imencode('.png', resized_binary_mask)
    ai_mask_base64 = base64.b64encode(mask_buffer).decode('utf-8')

    # Heatmap Generation
    heatmap_colored, _ = generate_heatmap(patch_distances, spatial_shape)
    overlayed = overlay_heatmap(image_tensor.squeeze(0), heatmap_colored)

    # Convert overlay back to base64
    _, buffer = cv2.imencode('.png', cv2.cvtColor(overlayed, cv2.COLOR_RGB2BGR))
    base64_img = base64.b64encode(buffer).decode('utf-8')

    return {
        "score": round(image_score, 4),
        "threshold": round(ANOMALY_THRESHOLD, 4),
        "decision": "DEFECTIVE" if is_defective else "NORMAL",
        "confidence": confidence,
        "heatmap": f"data:image/png;base64,{base64_img}",
        "binary_mask": f"data:image/png;base64,{ai_mask_base64}"
    }

app.mount("/", StaticFiles(directory="docs", html=True), name="static")

if __name__ == "__main__":
    print("\n🚀 Server launching at http://127.0.0.1:8000")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
