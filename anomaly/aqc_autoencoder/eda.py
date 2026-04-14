#!/usr/bin/env python3
"""
Exploratory Data Analysis for MVTec AD Dataset.

Generates comprehensive statistics and visualizations for the selected
categories (screw), including:
- Dataset size and split statistics
- Image dimension analysis
Output: Saves all figures to results/eda/

Usage:
    python eda.py --data_path data/ --output_dir results/eda
"""

import argparse
import os
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image

sns.set_theme(style="whitegrid")


def analyze_category(category: str, data_path: str, output_dir: str) -> dict:
    """Run full EDA for a single category.

    Args:
        category: MVTec AD category name.
        data_path: Root dataset directory.
        output_dir: Directory to save EDA outputs.

    Returns:
        Dictionary of analysis results.
    """
    cat_dir = Path(data_path) / category
    out_dir = Path(output_dir) / category
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  EDA — {category}")
    print(f"{'='*60}")

    results = {"category": category}

    # Dataset Statistics 
    print("\n1. Dataset Statistics")
    train_dir = cat_dir / "train"
    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"

    # Count training images
    train_good = list((train_dir / "good").glob("*.png"))
    results["n_train"] = len(train_good)
    print(f"   Training (good): {len(train_good)} images")

    # Count test images by defect type
    test_counts = {}
    for defect_dir in sorted(test_dir.iterdir()):
        if defect_dir.is_dir():
            imgs = list(defect_dir.glob("*.png"))
            test_counts[defect_dir.name] = len(imgs)
            label = "✓ good" if defect_dir.name == "good" else f"✗ {defect_dir.name}"
            print(f"   Test ({label}): {len(imgs)} images")

    results["test_counts"] = test_counts
    results["n_test"] = sum(test_counts.values())
    results["n_test_good"] = test_counts.get("good", 0)
    results["n_test_anomalous"] = results["n_test"] - results["n_test_good"]

    print(f"   Total test: {results['n_test']} "
          f"({results['n_test_good']} good, {results['n_test_anomalous']} anomalous)")

    #Class Distribution Plot


    fig, ax = plt.subplots(figsize=(10, 5))
    types = list(test_counts.keys())
    counts = list(test_counts.values())
    colors = ["#2ecc71" if t == "good" else "#e74c3c" for t in types]

    bars = ax.bar(types, counts, color=colors, edgecolor="white", linewidth=1.5)
    ax.set_title(f"{category} — Test Set Class Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Defect Type")
    ax.set_ylabel("Number of Images")
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(count), ha="center", va="bottom", fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close()

    #Image Dimensions 
    
    print("\n2. Image Properties")
    
    sample_img = Image.open(train_good[0])
    results["image_size"] = sample_img.size
    results["image_mode"] = sample_img.mode
    print(f"   Image size: {sample_img.size}")
    print(f"   Image mode: {sample_img.mode}")

    return results

   
 

def main() -> None:
    """Run EDA for all categories."""
    parser = argparse.ArgumentParser(description="MVTec AD Exploratory Data Analysis")
    parser.add_argument("--data_path", type=str, default="data",
                        help="Root dataset directory.")
    parser.add_argument("--output_dir", type=str, default="results/eda",
                        help="Output directory for EDA results.")
    parser.add_argument("--categories", type=str, nargs="+",
                        default=["screw"],
                        help="Categories to analyze.")
    args = parser.parse_args()

    all_results = {}
    for category in args.categories:
        try:
            results = analyze_category(category, args.data_path, args.output_dir)
            all_results[category] = results

            print(results)
        except FileNotFoundError as e:
            print(f"\n  ERROR: {e}")
            print(f"  Skipping category '{category}'. Please download the dataset first:")
            print(f"    python download_dataset.py --categories {category}")

    # Summary of the results

    if all_results:
        print(f"\n{'='*60}")
        print(f"  EDA SUMMARY")
        print(f"{'='*60}")
        for cat, res in all_results.items():
            print(f"\nCategory: {cat}")
            print(f"Value: {res}")
            if res is None:
                print("  No data available (processing failed)")
                continue

            print(f"\n  {cat}:")
            print(f"    Image size: {res.get('image_size', 'N/A')}")
            print(f"    Training:   {res.get('n_train', 0)} good images")
            print(f"    Testing:    {res.get('n_test', 0)} images "
                  f"({res.get('n_test_good', 0)} good, "
                  f"{res.get('n_test_anomalous', 0)} anomalous)")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
