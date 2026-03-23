---
title: Defect AI
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
python_version: "3.10"
---

# Self-Supervised Defect Detection (PatchCore-Lite)

An end-to-end **"Label-Free"** computer vision pipeline for detecting unknown surface defects, training **exclusively** on images of perfect parts.

---

## 🧠 Core Concept

> The model never sees a single defect during training. Instead, it memorizes the **spatial feature distribution of normal surfaces**. At test time, any region whose features deviate significantly from this learned distribution is flagged as anomalous.

In short: **Defects = deviations in feature space**, not a classification problem.

---

## 🔬 Why PatchCore-Lite Works

| Property | Explanation |
|---|---|
| **No defect labels needed** | Trains only on "good" images — no annotation cost. |
| **Detects unknown anomalies** | Because it models *normalcy*, it catches *any* deviation — scratches, dents, cracks, holes — even types never seen before. |
| **Nearest-neighbor matching** | Uses a memory bank of patch-level features from normal images. Test patches far from any neighbor are anomalous. |

---

## 📁 Project Structure

```
project/
├── config.py          # Device, paths, backbone, hyperparameters
├── dataset.py         # MVTec AD PyTorch Dataset + augmentations
├── model.py           # Frozen feature extractor (ResNet18 / DINOv2)
├── train.py           # Builds and saves the coreset memory bank
├── inference.py       # Single-image / folder heatmap generation + CSV export
├── evaluate.py        # Image-level & pixel-level AUROC evaluation
├── calibrate.py       # Optimal threshold via Youden J statistic
├── app.py             # Gradio web UI for interactive inspection
├── utils.py           # Distance computation, heatmap rendering
├── requirements.txt   # Python dependencies
├── results/           # Generated heatmaps & score distribution plot
└── README.md
```

---

## ⚙️ Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
Download the [MVTec AD Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) and extract the **hazelnut** category so the structure looks like:
```
dataset/
└── hazelnut/
    ├── train/
    │   └── good/          ← only normal images
    └── test/
        ├── good/          ← normal test images
        ├── crack/         ← defect type 1
        ├── cut/           ← defect type 2
        ├── hole/          ← defect type 3
        └── print/         ← defect type 4
```

---

## 🚀 Usage

### Step 1 — Train (Build Memory Bank)
```bash
python train.py
```
Extracts patch features from all good images and saves `memory_bank.pt`.

### Step 2 — Evaluate (Compute AUROC)
```bash
python evaluate.py
```
Runs all test images and prints the **Image-Level AUROC** score.

### Step 3 — Inference (Single Image)
```bash
python inference.py --image dataset/hazelnut/test/crack/000.png
python inference.py --image dataset/hazelnut/test/crack/000.png --output my_heatmap.png
```
Outputs:
- **Anomaly score** (printed to console)
- **Heatmap image** saved to `output_heatmap.png` (or custom path)

---

## 📊 Performance

| Metric | Value |
|---|---|
| **Image-Level AUROC** | **0.9971** (hazelnut category) |
| Training time | ~10–20 min (Google Colab / single GPU) |
| Inference time | < 1 second per image |

| Backbone      | Image AUROC | Notes                  |
|---------------|-------------|------------------------|
| ResNet18      | 0.9971      | Fast, lightweight       |
| DINOv2-ViTS14 | TBD         | Run with BACKBONE=dinov2|

---

## 🖼️ Example Results

> Generate these files first by running:
> ```
> python inference.py --image dataset/hazelnut/test/good/000.png --output results/heatmap_good.png
> python inference.py --image dataset/hazelnut/test/crack/000.png --output results/heatmap_crack.png
> python inference.py --image dataset/hazelnut/test/hole/000.png --output results/heatmap_hole.png
> ```

### Good Image — Low Activation (No Defect)
```
Input: test/good/000.png
Anomaly Score: 0.7778
Result: Uniform cool blue — no anomaly detected.
```
![Normal hazelnut heatmap](results/heatmap_good.png)
Normal hazelnut: Low-intensity blue heatmap (no red regions)

### Defect Image — Crack Detected
```
Input: test/crack/000.png
Anomaly Score: 0.8465
Result: Bright red concentrated on the crack location.
```
![Heatmap showing a crack](results/heatmap_crack.png)
Hazelnut with crack: Intense red overlay precisely on the crack

### Defect Image — Hole Detected
```
Input: test/hole/000.png
Anomaly Score: 0.8681
Result: Sharp red hotspot on the hole area.
```
![Heatmap showing a hole](results/heatmap_hole.png)
Hazelnut with hole: Focused red highlight on the hole

---

## 🛡️ Key Implementation Details

- **Feature Normalization**: L2 normalization applied before memory bank storage and before distance computation to ensure scale-invariant matching.
- **Balanced Feature Fusion**: `layer3` features are scaled by `0.5` before concatenation with `layer2`, preventing deeper semantic features from dominating fine-grained texture signals.
- **Batched Distance Computation**: `torch.cdist` is run in configurable batches (default 1024) to prevent OOM on standard GPUs.
- **Safe Heatmap Normalization**: Division-by-zero guarded with `1e-8` epsilon.
- **Cross-Device Compatibility**: Memory bank is saved on CPU and loaded to the correct device at runtime.
- **Reproducibility**: Fixed seeds (`torch.manual_seed(42)`, `np.random.seed(42)`).

---

## 📜 License

This project is for educational and research purposes.
