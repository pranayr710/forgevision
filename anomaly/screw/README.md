# 🔩 SCREW-DETECT: Self-Supervised Industrial Screw Defect Detection

![Status](https://img.shields.io/badge/Status-Industrial--Ready-blue)
![F1 Score](https://img.shields.io/badge/F1--Score-1.0-brightgreen)
![Models](https://img.shields.io/badge/Backbone-Wide--ResNet50-orange)
![UI](https://img.shields.io/badge/Interface-Gradio--v2.0-blueviolet)

**SCREW-DETECT** is a high-precision, self-supervised anomaly detection system designed for industrial quality control of fasteners. By leveraging the **PatchCore** paradigm and hierarchical feature extraction, it achieves near-perfect defect separation without requiring any defective samples for training.

## 🌟 Key Achievements
- **🎯 F1 Score: 1.0**: Achieved perfect separation between good and defective screws in validation sets. No normal screw exceeds the anomaly threshold, and no defective screw falls below it.
- **🛡️ Self-Supervised**: Trained exclusively on "good" images, eliminating the need for expensive and rare defect labels.
- **🔍 Sub-pixel Localization**: Generates pixel-accurate heatmaps highlighting scratches (head/neck), thread damage, and manipulations.

## 📊 Performance Statistics

| Metric | Value | Note |
|--------|-------|------|
| **AUROC** | > 0.85 | High robustness across defect types |
| **Separation** | Good (<1.48) vs Defect (>1.50) | Clear decision boundary |
| **Inference Time** | ~15-25s (CPU) | Higher due to exhaustive PatchCore search; optimized for GPU |

## 🛠️ Methodology

The system employs a frozen **Wide-ResNet50** feature extractor to capture multi-layer patch representations. A compact memory bank stores a coreset of normal patch distributions. During inference, test patches are compared via k-Nearest Neighbor (k-NN) distance scoring against the memory bank.

- **Feature Fusion**: Integrates layers 1, 2, and 3 for multi-scale context.
- **Coreset Subsampling**: 10% coreset keeps the memory bank efficient while maintaining accuracy.
- **Adaptive Scoring**: Pixel-wise anomaly severity maps are post-processed with Gaussian smoothing to suppress manufacturing noise.

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- [Git LFS](https://git-lfs.github.com/) (Required for the 2.1GB Memory Bank file)

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/pranayr710/Screw_detection.git
   cd Screw_detection
   ```
2. Setup environment:
   ```bash
   python -m venv env
   source env/bin/Scripts/activate  # Windows: .\env\Scripts\activate
   pip install -r requirements.txt
   ```

### Running the UI Demo
Launch the interactive inspector to scan screw images:
```bash
python app.py
```

### CLI Inference
```bash
python screw_inference.py --image_path path/to/screw.png
```

## 📁 Repository Structure
- `app.py`: Gradio-based Industrial UI.
- `model.py`: Feature extraction logic (Wide-ResNet50).
- `memory_bank.py`: Memory bank management and loading.
- `memory_bank_perfect.pt`: **(LFS)** Pre-trained coreset for MVTec Screw dataset.
- `screw/`: Dataset directory structure.

## 📄 Documentation & Paper
Detailed technical analysis and methodology can be found in the [Full Documentation/Paper](ScrewDefect-Detection-Paper.md) included in this repository.

---
*Developed for Industrial Metrology & Automated Inspection Pipelines.*
