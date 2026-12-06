import os
import shutil
import random
import yaml
from pathlib import Path
from collections import defaultdict

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image



DATA_ROOT       = Path("./data")
RAW_IMAGES_DIR  = DATA_ROOT / "raw_images"   
RAW_LABELS_DIR  = DATA_ROOT / "raw_labels"   
SPLIT_RATIO     = (0.80, 0.10, 0.10)         
RANDOM_SEED     = 42

CLASS_NAMES = [
    "hardhat", "NO-hardhat", "vest", "NO-vest",
    "person", "machinery", "vehicle", "safety-cone"
]


ROBOFLOW_API_KEY  = ""         
ROBOFLOW_WORKSPACE = ""         
ROBOFLOW_PROJECT   = ""         
ROBOFLOW_VERSION   = 1



def download_from_roboflow():
    """Download dataset directly from Roboflow in YOLOv11 format."""
    if not ROBOFLOW_API_KEY:
        print("⚠️  Roboflow API key not set — skipping download.")
        return False

    from roboflow import Roboflow
    print("📦 Downloading dataset from Roboflow...")
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    dataset = project.version(ROBOFLOW_VERSION).download("yolov11", location=str(DATA_ROOT))
    print(f"✅ Downloaded to: {DATA_ROOT}")
    return True



def split_dataset():
    """
    Splits images + labels from raw_images/ and raw_labels/
    into train / val / test folders.
    """
    if not RAW_IMAGES_DIR.exists():
        print(f"⚠️  {RAW_IMAGES_DIR} not found — skipping split.")
        return False

    image_files = list(RAW_IMAGES_DIR.glob("*.jpg")) + \
                  list(RAW_IMAGES_DIR.glob("*.jpeg")) + \
                  list(RAW_IMAGES_DIR.glob("*.png"))

    if not image_files:
        print(" No images found in raw_images/ — skipping split.")
        return False

    random.seed(RANDOM_SEED)
    random.shuffle(image_files)

    n = len(image_files)
    n_train = int(n * SPLIT_RATIO[0])
    n_val   = int(n * SPLIT_RATIO[1])

    splits = {
        "train": image_files[:n_train],
        "val":   image_files[n_train:n_train + n_val],
        "test":  image_files[n_train + n_val:],
    }

    print(f"\n Splitting {n} images → "
          f"train:{len(splits['train'])} | val:{len(splits['val'])} | test:{len(splits['test'])}")

    for split, files in splits.items():
        img_out = DATA_ROOT / "images" / split
        lbl_out = DATA_ROOT / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in files:
            shutil.copy(img_path, img_out / img_path.name)
            lbl_path = RAW_LABELS_DIR / (img_path.stem + ".txt")
            if lbl_path.exists():
                shutil.copy(lbl_path, lbl_out / lbl_path.name)
            else:
                print(f"  Missing label for: {img_path.name}")

    print("✅ Dataset split complete.")
    return True



def validate_dataset():
    """
    Checks that:
    - Every image has a corresponding label file
    - Labels are valid YOLO format
    - No corrupt images
    - Prints class distribution
    """
    print("\n🔍 Validating dataset...")

    errors = []
    class_counts = defaultdict(int)
    total_images = 0
    corrupt_images = 0

    for split in ["train", "val", "test"]:
        img_dir = DATA_ROOT / "images" / split
        lbl_dir = DATA_ROOT / "labels" / split

        if not img_dir.exists():
            print(f"  {img_dir} does not exist — skipping.")
            continue

        images = list(img_dir.glob("*.jpg")) + \
                 list(img_dir.glob("*.jpeg")) + \
                 list(img_dir.glob("*.png"))

        print(f"\n  [{split.upper()}] {len(images)} images")
        total_images += len(images)

        for img_path in images:
            # Check image is readable
            try:
                img = Image.open(img_path)
                img.verify()
            except Exception:
                errors.append(f"Corrupt image: {img_path}")
                corrupt_images += 1
                continue

            # Check label exists
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            if not lbl_path.exists():
                errors.append(f"Missing label: {lbl_path}")
                continue

            # Validate label format
            with open(lbl_path) as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) != 5:
                        errors.append(f"Bad label format in {lbl_path} line {line_num}: '{line}'")
                        continue
                    try:
                        cls_id = int(parts[0])
                        coords = [float(p) for p in parts[1:]]
                        assert all(0.0 <= c <= 1.0 for c in coords), "coords out of range"
                        assert 0 <= cls_id < len(CLASS_NAMES), f"class id {cls_id} out of range"
                        class_counts[CLASS_NAMES[cls_id]] += 1
                    except (ValueError, AssertionError) as e:
                        errors.append(f"Invalid label in {lbl_path} line {line_num}: {e}")

    # ── Report ──────────────────────────────────────────────
    print(f"\n Total images: {total_images}")
    print(f"   Corrupt images: {corrupt_images}")
    print(f"   Validation errors: {len(errors)}")

    if errors:
        print("\n Errors found:")
        for e in errors[:20]:
            print(f"   • {e}")
        if len(errors) > 20:
            print(f"   ... and {len(errors) - 20} more")
    else:
        print(" No errors found!")

    print("\n Class distribution:")
    total_annotations = sum(class_counts.values())
    for cls_name, count in sorted(class_counts.items(), key=lambda x: -x[1]):
        bar = "█" * int(30 * count / max(class_counts.values()))
        pct = 100 * count / max(total_annotations, 1)
        print(f"   {cls_name:<15} {bar:<30} {count:>5} ({pct:.1f}%)")

    return len(errors) == 0



def visualize_samples(n_samples: int = 6):
    """Draw bounding boxes on random training images for sanity check."""
    img_dir = DATA_ROOT / "images" / "train"
    lbl_dir = DATA_ROOT / "labels" / "train"

    if not img_dir.exists():
        return

    images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    if not images:
        return

    samples = random.sample(images, min(n_samples, len(images)))

    COLORS = [
        "#FF6B6B", "#FF4500", "#4CAF50", "#2196F3",
        "#9C27B0", "#FF9800", "#00BCD4", "#FFEB3B"
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("Dataset Sample Verification", fontsize=16, fontweight="bold")

    for ax, img_path in zip(axes.flat, samples):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        ax.imshow(img)
        ax.set_title(img_path.name, fontsize=8)
        ax.axis("off")

        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if lbl_path.exists():
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cls_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:])
                    x1 = (cx - bw / 2) * w
                    y1 = (cy - bh / 2) * h
                    color = COLORS[cls_id % len(COLORS)]
                    rect = patches.Rectangle(
                        (x1, y1), bw * w, bh * h,
                        linewidth=2, edgecolor=color, facecolor="none"
                    )
                    ax.add_patch(rect)
                    label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
                    ax.text(x1, y1 - 4, label, color=color, fontsize=7, fontweight="bold")

    plt.tight_layout()
    out_path = DATA_ROOT / "sample_verification.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n  Sample visualization saved to: {out_path}")
    plt.show()


def main():
    print("=" * 60)
    print("  Construction Safety AI — Dataset Preparation")
    print("=" * 60)


    if not download_from_roboflow():
        split_dataset()

    valid = validate_dataset()

    if valid:
        visualize_samples()
        print("\n Dataset is ready!")
        print("   Next step: python scripts/02_train_yolo.py")
    else:
        print("\n Fix the errors above before proceeding.")


if __name__ == "__main__":
    main()
