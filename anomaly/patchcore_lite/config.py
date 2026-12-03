import torch

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ── Paths ────────────────────────────────────────────────────────────────────
# These are the DEFAULT values used when no CLI argument is supplied.
# Override at the command line with --dataset, --category, --memory-bank.
# Example:
#   python train.py --dataset /data/mvtec --category screw
#   python evaluate.py --dataset /data/mvtec --category hazelnut
DATASET_PATH     = 'defect-detection/data/mvtec'   # MVTec AD root directory
CATEGORY         = 'hazelnut'                       # Active category
MEMORY_BANK_PATH = 'memory_bank.pt'                 # Saved coreset memory bank

# ── Model ────────────────────────────────────────────────────────────────────
BACKBONE = 'resnet18'   # 'resnet18'  |  'dinov2'

# ── Preprocessing ─────────────────────────────────────────────────────────────
IMAGE_SIZE = 288   # Resize shorter side to this value before cropping
CROP_SIZE  = 256   # Final square crop (standard PatchCore protocol)

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE        = 32    # Images per batch during feature extraction
CORESET_RATIO     = 0.10  # Fraction of patches to keep after greedy coreset

# ── ImageNet Normalization ────────────────────────────────────────────────────
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
