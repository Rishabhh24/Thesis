"""
============================================================
 setup_dataset.py - Dataset Download & Organization Helper
 AI Construction Site Safety System
============================================================

This script helps you download free public datasets and
organize them into the folder structure needed for training.

RECOMMENDED DATASETS (all free):
─────────────────────────────────────────────────────────────

1. KAGGLE — Safety Helmet and Reflective Jacket (BEST FOR THIS PROJECT)
   URL:  https://www.kaggle.com/datasets/niravnaik/safety-helmet-and-reflective-jacket
   Size: ~2,000 images, pre-labeled helmet/vest classes
   How:  Download from Kaggle → run this script to reorganize

2. KAGGLE — Hard Hat Workers Dataset
   URL:  https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection
   Size: 5,000+ images with annotations
   How:  Download → extract → run this script

3. ROBOFLOW — Construction Safety (HelmetVest)
   URL:  https://universe.roboflow.com/data-u4eek/helmetvest/dataset/7
   Size: ~2,200+ images, 4 classes (Helmet, NoHelmet, Vest, NoVest)
   How:  Export as "Folder" format → run this script

4. GITHUB — Safety Helmet Wearing Dataset (SHWD)
   URL:  https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset
   Size: 7,581 images (helmet / no-helmet)
   How:  Clone repo → run this script

5. CONSTRUCTION-PPE (Ultralytics)
   URL:  https://docs.ultralytics.com/datasets/detect/construction-ppe/
   Size: Large, 12 classes including missing-PPE variants
   How:  Download via ultralytics → run this script

FOR FALL RISK / MACHINERY:
   - Search Kaggle for "construction site aerial" or "fall protection"
   - Use Google Images + a scraper (e.g., google-images-download)
   - Capture frames from YouTube construction videos (search
     "construction site safety video" or "drone construction footage")

─────────────────────────────────────────────────────────────

Usage:
  python setup_dataset.py --source /path/to/downloaded/dataset
  python setup_dataset.py --source /path/to/images --split 0.8
  python setup_dataset.py --check          # Verify current dataset
  python setup_dataset.py --generate-dummy  # Create dummy images for testing
"""

import os
import sys
import shutil
import random
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def check_dataset():
    """Check current dataset status and print a report."""
    print("\n" + "=" * 60)
    print("  DATASET STATUS CHECK")
    print("=" * 60)

    total_images = 0
    all_ok = True

    for split, base_dir in [("TRAIN", config.TRAIN_DIR), ("VAL", config.VAL_DIR)]:
        print(f"\n  {split} ({base_dir}):")
        for model_key, model_cfg in config.MODELS.items():
            for cls in model_cfg["classes"]:
                cls_dir = os.path.join(base_dir, cls)
                if os.path.exists(cls_dir):
                    n = len([
                        f for f in os.listdir(cls_dir)
                        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
                    ])
                    total_images += n
                    status = "✓" if n >= 50 else "⚠ LOW" if n > 0 else "✗ EMPTY"
                    print(f"    {cls:<20} {n:>5} images  {status}")
                    if n < 50:
                        all_ok = False
                else:
                    print(f"    {cls:<20}     0 images  ✗ MISSING DIR")
                    all_ok = False

    print(f"\n  Total images: {total_images}")
    if all_ok:
        print("  ✓ Dataset looks good! Ready to train.")
    else:
        print("  ⚠ Some classes need more images. Aim for 200+ per class for best results.")
        print("    Minimum ~50 per class for transfer learning to work.")
    print()
    return all_ok


def organize_from_folder(source_dir, train_ratio=0.8):
    """
    Organize images from a flat or semi-structured source folder
    into the required train/val directory structure.

    Looks for common patterns:
      - Subfolders named helmet, no_helmet, vest, no_vest, etc.
      - YOLO-style label files
      - Flat folder (will prompt for manual classification)

    Args:
        source_dir: Path to downloaded dataset
        train_ratio: Fraction of images for training (rest → validation)
    """
    source = Path(source_dir)
    if not source.exists():
        print(f"  ✗ Source not found: {source_dir}")
        return

    print(f"\n  Scanning source: {source_dir}")

    # Mapping of common folder/file names to our class names
    CLASS_MAPPING = {
        # Hard hat
        "helmet": "hardhat",
        "hard_hat": "hardhat",
        "hardhat": "hardhat",
        "hat": "hardhat",
        "with_helmet": "hardhat",
        "Helmet": "hardhat",

        "no_helmet": "no_hardhat",
        "nohelmet": "no_hardhat",
        "no_hardhat": "no_hardhat",
        "without_helmet": "no_hardhat",
        "NoHelmet": "no_hardhat",

        # Vest
        "vest": "vest",
        "safety_vest": "vest",
        "reflective_vest": "vest",
        "Vest": "vest",
        "with_vest": "vest",

        "no_vest": "no_vest",
        "novest": "no_vest",
        "without_vest": "no_vest",
        "NoVest": "no_vest",

        # Fall risk
        "fall_risk": "fall_risk",
        "danger": "fall_risk",
        "unsafe": "fall_risk",
        "risk": "fall_risk",

        "safe": "safe",
        "no_risk": "safe",

        # Machinery
        "machinery": "machinery",
        "equipment": "machinery",
        "crane": "machinery",
        "excavator": "machinery",

        "no_machinery": "no_machinery",
        "empty": "no_machinery",
    }

    # Find image-containing subfolders
    found_classes = {}
    for subdir in sorted(source.iterdir()):
        if subdir.is_dir():
            dirname = subdir.name
            mapped = CLASS_MAPPING.get(dirname)
            if mapped:
                images = list(subdir.glob("*.jpg")) + list(subdir.glob("*.jpeg")) + \
                         list(subdir.glob("*.png")) + list(subdir.glob("*.bmp"))
                if images:
                    found_classes[mapped] = images
                    print(f"    Found: {dirname}/ → {mapped} ({len(images)} images)")

    if not found_classes:
        print("  ⚠ Could not auto-detect class folders.")
        print("    Please organize images into subfolders named:")
        print("    hardhat/, no_hardhat/, vest/, no_vest/, fall_risk/, safe/, machinery/, no_machinery/")
        return

    # Copy and split into train/val
    print(f"\n  Splitting {train_ratio:.0%} train / {1-train_ratio:.0%} val...")

    for cls_name, image_list in found_classes.items():
        random.shuffle(image_list)
        split_idx = int(len(image_list) * train_ratio)
        train_images = image_list[:split_idx]
        val_images = image_list[split_idx:]

        # Create target dirs
        train_dir = os.path.join(config.TRAIN_DIR, cls_name)
        val_dir = os.path.join(config.VAL_DIR, cls_name)
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)

        for img_path in train_images:
            shutil.copy2(str(img_path), train_dir)
        for img_path in val_images:
            shutil.copy2(str(img_path), val_dir)

        print(f"    {cls_name}: {len(train_images)} train + {len(val_images)} val")

    print(f"\n  ✓ Dataset organized successfully!")
    check_dataset()


def generate_dummy_images(n_per_class=20):
    """
    Generate tiny dummy images for testing the pipeline.
    These are NOT real training data — just colored noise for
    verifying the code runs end-to-end.
    """
    try:
        import numpy as np
        from PIL import Image as PILImage
    except ImportError:
        print("  Need numpy and Pillow: pip install numpy Pillow")
        return

    print(f"\n  Generating {n_per_class} dummy images per class (for testing only)...")

    for split in ["train", "val"]:
        base = config.TRAIN_DIR if split == "train" else config.VAL_DIR
        n = n_per_class if split == "train" else max(5, n_per_class // 4)

        for model_key, model_cfg in config.MODELS.items():
            for cls in model_cfg["classes"]:
                cls_dir = os.path.join(base, cls)
                os.makedirs(cls_dir, exist_ok=True)

                for i in range(n):
                    # Generate random colored image
                    img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                    img = PILImage.fromarray(img_array)
                    img.save(os.path.join(cls_dir, f"dummy_{cls}_{i:04d}.jpg"))

        print(f"    {split}: {n} images per class")

    print(f"\n  ✓ Dummy dataset created. Use --check to verify.")
    print("  ⚠ Replace with real images before actual training!")
    check_dataset()


def main():
    parser = argparse.ArgumentParser(
        description="Dataset Setup Helper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python setup_dataset.py --check
  python setup_dataset.py --source ~/Downloads/safety-helmet-dataset/
  python setup_dataset.py --source ~/Downloads/dataset/ --split 0.85
  python setup_dataset.py --generate-dummy
        """,
    )
    parser.add_argument("--check", action="store_true", help="Check current dataset status")
    parser.add_argument("--source", type=str, help="Path to downloaded dataset to organize")
    parser.add_argument("--split", type=float, default=0.8, help="Train/val split ratio (default: 0.8)")
    parser.add_argument("--generate-dummy", action="store_true", help="Generate dummy images for testing")
    args = parser.parse_args()

    if args.check:
        check_dataset()
    elif args.source:
        organize_from_folder(args.source, train_ratio=args.split)
    elif args.generate_dummy:
        generate_dummy_images()
    else:
        # Print dataset guide
        print(__doc__)
        print("\n  Quick start:")
        print("    1. Download a dataset from one of the URLs above")
        print("    2. Run: python setup_dataset.py --source /path/to/download/")
        print("    3. Run: python setup_dataset.py --check")
        print("    4. Run: python train.py --model all")
        print()


if __name__ == "__main__":
    main()
