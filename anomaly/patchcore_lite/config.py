import torch

# ── Device ──────────────────────────────────────────────────
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ── Paths ───────────────────────────────────────────────────
DATASET_PATH = 'defect-detection/data/mvtec'  # MVTec AD dataset root
CATEGORY = 'hazelnut'
MEMORY_BANK_PATH = 'memory_bank.pt'

# ── Model ───────────────────────────────────────────────────
BACKBONE = 'resnet18'  # Options: 'resnet18', 'dinov2'

# ── Hyperparameters ─────────────────────────────────────────
IMAGE_SIZE = 288
CROP_SIZE = 256
BATCH_SIZE = 32

# ── Normalization (ImageNet) ────────────────────────────────
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
