# AQC — Automated Quality Control Anomaly Detection

An unsupervised screw defect detection system for manufacturing inspection,
built on the **MVTec AD** dataset using **PaDiM** (Patch Distribution Modeling).

Detects **image-level anomalies** ("is this part defective?") and generates
**pixel-level anomaly maps** ("where is the defect?") using only defect-free
training images.

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Project Structure](#project-structure)
3. [Pipeline Overview](#pipeline-overview)
4. [Task A: EDA & Data Pipeline](#task-a-eda--data-pipeline)
5. [Task B: Model Development](#task-b-model-development)
6. [Task C: Evaluation & Metrics](#task-c-evaluation--metrics)
7. [Task D: Production System Design](#task-d-production-system-design)

---

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
# https://www.mvtec.com/company/research/datasets/mvtec-ad
# Extract to data/ directory
```

### 3. Run EDA

```bash
python eda.py --data_path data/ --output_dir results/eda
```

### 4. Train Models

```bash
# Train screw category
python -m src.train --category screw --data_path data/ --device cpu

# Or use YAML config
python -m src.train --config configs/default.yaml
```

### 5. Evaluate

```bash
python -m src.evaluate --category screw --data_path data/ --results_dir results/
```

### 6. Run Inference

```bash
python inference.py \
    --image_path data/screw/test/scratch_head/000.png \
    --category screw \
    --device cpu
```

---

## Project Structure

```
aqc-anomaly-detection/
├── README.md                  # This file (includes Task D write-up)
├── requirements.txt           # Python dependencies
├── configs/
│   └── default.yaml           # Hyperparameters & paths
├── src/
│   ├── __init__.py
│   ├── dataset.py             # MVTec AD data loading pipeline
│   ├── model.py               # PaDiM model implementation
│   ├── train.py               # Training script (fit distributions)
│   ├── evaluate.py            # Evaluation (AUROC, F1, visualizations)
│   └── utils.py               # Visualization helpers
├── inference.py               # CLI inference (score + latency + map)
└── eda.py                     # Exploratory Data Analysis script
```

---

## Pipeline Overview

```
┌─────────────┐    ┌──────────────┐    ┌────────────────┐    ┌──────────────┐
│  Good Images │───▶│  Preprocess  │───▶│  ResNet-18     │───▶│  Fit Gaussian│
│  (train)     │    │  256→224     │    │  Feature Ext.  │    │  per patch   │
└─────────────┘    └──────────────┘    └────────────────┘    └──────────────┘
                                                                     │
                                                              ┌──────▼──────┐
┌─────────────┐    ┌──────────────┐    ┌────────────────┐    │  Mahalanobis │
│  Test Image  │───▶│  Preprocess  │───▶│  ResNet-18     │───▶│  Distance    │
│              │    │  256→224     │    │  Feature Ext.  │    │  Scoring     │
└─────────────┘    └──────────────┘    └────────────────┘    └──────┬──────┘
                                                                     │
                                                          ┌──────────┴─────────┐
                                                          │                    │
                                                    ┌─────▼─────┐     ┌───────▼────────┐
                                                    │ Image-level│     │ Pixel-level    │
                                                    │ Score      │     │ Anomaly Map    │
                                                    └───────────┘     └────────────────┘
```

---

## Task A: EDA & Data Pipeline

### Preprocessing Strategy

1. Resize to 256px to standardize input dimensions
2. Center crop to 224px to match ResNet input size, avoid border artifacts
3. ImageNet Normalize to match pre-trained backbone expectations

**No augmentation?**
PaDiM models the distribution of features from normal images.  Heavy augmentation (flips, rotations, color jitter) would artificially broaden this distribution and reduce sensitivity to real anomalies. Geometric consistency matters in manufacturing inspection — a rotated metal nut is not the same as a correctly oriented one.

### Data Pipeline

The `MVTecDataset` class (`src/dataset.py`) handles:
- Automatic path discovery for train/test splits
- Ground truth mask loading for pixel-level evaluation
- Proper binarization of segmentation masks

Run EDA: `python eda.py --data_path data/`

---

## Task B: Model Development

This is an implementation of the paper PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization.

![PaDiM Architecture](imgs/pic1.png)

### Algorithm: PaDiM (Patch Distribution Modeling)

**Why PaDiM?**

PaDiM advantages 
1. Unsupervised - Uses only normal images
2. No training loop , it Fits Gaussians and no backpropagation 
3. Pixel-level localization and Per-patch Mahalanobis distance 
4. Edge-friendly - Single ResNet-18 forward pass 
5. MVTec SOTA - ~95%+ image-level AUROC 


### Architecture Details

1. **Feature Extraction**: Pre-trained ResNet-18 with hooks on layers 1–3
   - Layer 1 (64-d, 56×56): low-level edges and textures
   - Layer 2 (128-d, 28×28): mid-level patterns
   - Layer 3 (256-d, 14×14): higher-level semantic features

2. **Multi-scale Fusion**: Features upsampled to 56×56 and concatenated → 448-d per patch

3. **Random Dimensionality Reduction**: 448 → 100 dimensions (random projection)
   for computational efficiency without learned bias

4. **Gaussian Fitting**: Per-patch mean + covariance estimated from training set
   with regularization (`0.01 × I`) for numerical stability

5. **Anomaly Scoring**: Mahalanobis distance + Gaussian smoothing (σ=4) for
   spatially coherent anomaly maps

---

## Task C: Evaluation & Metrics

### Metrics

| Metric | Level | Description |
|--------|-------|-------------|
| AUROC | Image | Area under ROC — threshold-independent classification quality |
| AUROC | Pixel | Area under ROC — localization quality per pixel |
| F1-Score | Image | Harmonic mean of precision and recall at optimal threshold |

### Threshold Selection: 

The optimal threshold is selected as the point on the ROC curve that maximizes:

```
J = TPR - FPR 
```

This is a **principled, data-driven approach** that:
- Does not require manual tuning
- Balances sensitivity (catching defects) vs. specificity (avoiding false alarms)
- Is standard in medical and industrial anomaly detection literature

The threshold is computed from the validation/test set ROC curve and reported
alongside TPR and FPR at the operating point.

Run evaluation: `python -m src.evaluate --category screw`

---

## Task D: Production System Design

### Technical Proposal for Edge Deployment

<!-- Following Technical Proposal is formulated by going through similar industrial anomaly detection systems. -->

#### 1. System Architecture



```
┌──────────────────────────────-────────────────────────────────────────────┐
│                          FACTORY FLOOR                                    │
│                                                                           │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────────────────────┐ │
│  │ Industrial│    │ Trigger      │    │  NVIDIA Jetson Edge Node        │ │
│  │ Camera    │───▶│ Controller   │───▶│                                  │ │
│  │ (GigE)   │    │ (PLC/GPIO)   │    │  ┌────────────┐ ┌────────────┐  │ │
│  └──────────┘    └──────────────┘    │  │ Image      │ │ PaDiM      │  │ │
│                                       │  │ Capture    │→│ TensorRT   │  │ │
│                                       │  │ Pipeline   │ │ Engine     │  │ │
│                                       │  └────────────┘ └─────┬──────┘  │ │
│                                       │                       │          │ │
│                                       │  ┌────────────┐ ┌─────▼──────┐  │ │
│                                       │  │ Alert      │ │ Decision   │  │ │
│                                       │  │ System     │←│ Module     │  │ │
│                                       │  └─────┬──────┘ └────────────┘  │ │
│                                       └────────┼─────────────────────────┘ │
│                                                │                           │
│  ┌──────────────┐                              │                           │
│  │ Reject Gate  │◀─────────────────────────────┘                           │
│  │              │                                                          │
│  └──────────────┘                                                          │
│                                                                            │
└───────────────────────────────────────────────────────────────────────────┘
         │                                            │
         │              ┌────────────────┐            │
         └──────────────│  Factory       │◀───────────┘
                        │  Network       │
                        └───────┬────────┘
                                │
                   ┌────────────▼────────────┐
                   │  Cloud /  Server        │
                   │                         │
                   │  ┌──────────────────┐   │
                   │  │ Results Database │   │
                   │  │ (PostgreSQL)      │  │
                   │  └──────────────────┘   │
                   │  ┌──────────────────┐   │
                   │  │ Dashboard &       │  │
                   │  │ Analytics (Grafana)│ │
                   │  └──────────────────┘   │
                   │  ┌──────────────────┐   │
                   │  │ Model Registry   │   │
                   │  │ (MLflow)          │  │
                   │  └──────────────────┘   │
                   └─────────────────────────┘
```

#### 2. Inference Pipeline on Edge

```
Camera Frame → Image Buffer → Preprocess (GPU) → ResNet-18 TensorRT → 
Mahalanobis Scoring → Threshold Decision → Result
```


#### 3. Model Optimization for Edge

<!-- This is just an estimated data -->

##### a) ONNX Export
```python
# Export ResNet-18 feature extractor to ONNX
torch.onnx.export(model.backbone, dummy_input, "padim_backbone.onnx",
                  opset_version=13, dynamic_axes={"input": {0: "batch"}})
```
<!-- Benefits of ONNX:
  1. Models can be converted between different frameworks
  Production and deployment:
    1. Much cleaner production environment i.e useful when running multiple dl models which has different dependencies   
    2. Better Performance  -->

##### b) TensorRT Conversion
```bash
# Convert ONNX to TensorRT with FP16 precision
trtexec --onnx=padim_backbone.onnx \
        --saveEngine=padim_backbone.trt \
        --fp16 \
        --workspace=1024
```

##### c) INT8 Quantization (optional, for maximum speed)
```bash
# Calibrate INT8 using a subset of good training images
trtexec --onnx=padim_backbone.onnx \
        --saveEngine=padim_backbone_int8.trt \
        --int8 \
        --calib=calibration_cache.bin
```

- **FP32 → FP16**: ~2× speedup, negligible accuracy loss
- **FP16 → INT8**: Additional ~1.5× speedup, <1% AUROC drop (requires calibration)


##### d) Further Optimizations
- **Batch precomputation**: Store `Σ⁻¹` (inverse covariance) instead of `Σ` — avoids
  per-inference matrix
- **TensorRT plugin**: Fuse the scoring step into the TensorRT engine as a custom plugin

#### 4. Data Flow & Storage

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Camera | Industrial Gigabite ethernet Vision | High-speed image acquisition |
| Edge Node | NVIDIA Jetson Orin Nano | Local inference, <50ms |
| Message Queue | MQTT / Redis Streams | Async result transmission |
| Database | PostgreSQL + TimescaleDB | Time-series defect records |
| Object Store | Server | Raw images + anomaly maps |
| Dashboard | Grafana | Real-time defect rate monitoring |
| Model Registry | MLflow | Version control, A/B testing |

#### 5. Monitoring & Retraining

1. Monitor feature distribution statistics (mean, variance)
  of inference embeddings vs. training baseline.  Alert if KL divergence exceeds threshold.
2. Track rolling AUROC on manually-labeled samples. Trigger
  retraining if it drops below 90%.
3. Run new model versions in parallel with production;
  promote when validated on ≥1000 samples.
4. Factory operators flag false positives/negatives via the
  dashboard. These are added to a curated validation set for threshold tuning.

#### 6. Reliability & Fail-Safes

1. If inference exceeds 50ms, pass the part but flag for
  manual review.
2. Dual-camera or multi-camera setup with independent Jetson nodes for critical production lines.
3. Heartbeat monitoring via Prometheus; PagerDuty alerts for
 node failures.

---

## License

This project is for educational and evaluation purposes.
The MVTec AD dataset has its own license — see [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad).
