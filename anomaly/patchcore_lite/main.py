"""
main.py — Quick-start CLI for single-image defect inspection.

Usage:
    python main.py path/to/image.png
    python main.py path/to/image.png path/to/output_heatmap.png
"""

import os
import sys
import torch

import config
from model import PatchCoreModel
from inference import run_single_image


def main():
    if len(sys.argv) < 2:
        print("\n❌  Usage: python main.py <image_path> [output_heatmap.png]")
        print("   Example: python main.py defect-detection/data/mvtec/hazelnut/test/hole/000.png\n")
        sys.exit(1)

    image_path = sys.argv[1]

    if not os.path.exists(image_path):
        print(f"\n❌  File not found: '{image_path}'\n")
        sys.exit(1)

    if not os.path.exists(config.MEMORY_BANK_PATH):
        print(f"\n❌  Memory bank not found at '{config.MEMORY_BANK_PATH}'.")
        print("    Run 'python train.py' first.\n")
        sys.exit(1)

    # Determine output path
    if len(sys.argv) >= 3:
        output_path = sys.argv[2]
    else:
        os.makedirs("heatmaps", exist_ok=True)
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join("heatmaps", f"heatmap_{base_name}.png")

    device = config.DEVICE
    print(f"🔄  Initializing model on {device}...")

    model = PatchCoreModel(backbone=getattr(config, 'BACKBONE', 'resnet18')).to(device)
    model.eval()

    print("📥  Loading memory bank...")
    memory_bank = torch.load(config.MEMORY_BANK_PATH, map_location=device, weights_only=True)

    print(f"🚀  Inspecting: {image_path}")
    run_single_image(image_path, model, memory_bank, device, save_path=output_path)

    print(f"✅  Done! Heatmap saved → {output_path}\n")


if __name__ == "__main__":
    main()
