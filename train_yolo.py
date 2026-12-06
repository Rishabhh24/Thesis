"""
============================================================
 train_yolo.py - YOLOv8 Training Pipeline
 AI Construction Site Safety System
============================================================

Trains a custom YOLOv8 model on construction site safety data.

DATASET FORMAT:
  YOLOv8 expects images + labels in YOLO format:
    images/train/img001.jpg
    labels/train/img001.txt   ← one line per object: class_id cx cy w h

  Each .txt label line: <class_id> <x_center> <y_center> <width> <height>
  All values normalized [0, 1] relative to image dimensions.

  If you have classification-style folders (hardhat/, no_hardhat/),
  this script can convert them to YOLO detection format.

Usage:
  python train_yolo.py                           # Train with default settings
  python train_yolo.py --epochs 50 --batch 16    # Custom epochs/batch
  python train_yolo.py --model yolov8s.pt        # Use YOLOv8-small (bigger)
  python train_yolo.py --resume                  # Resume interrupted training
  python train_yolo.py --from-folders            # Convert classification folders → YOLO format
"""

import os
import sys
import shutil
import yaml
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


# ─── YOLO DATASET CONFIGURATION ──────────────────────────────────────────────

YOLO_DATA_DIR = os.path.join(config.DATA_DIR, "yolo_dataset")
YOLO_YAML_PATH = os.path.join(config.DATA_DIR, "safety_dataset.yaml")

YOLO_CLASSES_MAP = {
    "hardhat": 0,
    "no_hardhat": 1,
    "vest": 2,
    "no_vest": 3,
    "fall_risk": 4,
    "safe": 5,
    "machinery": 6,
    "person": 7,
}

YOLO_CLASS_NAMES = list(YOLO_CLASSES_MAP.keys())


def generate_dataset_yaml():
    """
    Generate the YOLO dataset YAML configuration file.
    This tells YOLOv8 where to find images and what classes exist.
    """
    yaml_content = {
        "path": os.path.abspath(YOLO_DATA_DIR),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(YOLO_CLASS_NAMES)},
    }

    with open(YOLO_YAML_PATH, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)

    print(f"  ✓ Dataset YAML saved: {YOLO_YAML_PATH}")
    print(f"    Classes: {YOLO_CLASS_NAMES}")
    return YOLO_YAML_PATH


def convert_classification_to_yolo():
    """
    Convert classification-style folder structure to YOLO detection format.

    FROM (classification):
        data/train/hardhat/img001.jpg
        data/train/no_hardhat/img002.jpg

    TO (YOLO detection):
        data/yolo_dataset/images/train/img001.jpg
        data/yolo_dataset/labels/train/img001.txt  → "0 0.5 0.5 1.0 1.0"

    NOTE: Since classification images show the full object, we use the
    entire image as the bounding box (0.5 0.5 1.0 1.0 = centered, full frame).
    For production, you'd use proper bounding box annotations.
    """
    print("\n  Converting classification folders → YOLO detection format...")

    for split in ["train", "val"]:
        src_base = config.TRAIN_DIR if split == "train" else config.VAL_DIR
        img_dir = os.path.join(YOLO_DATA_DIR, "images", split)
        lbl_dir = os.path.join(YOLO_DATA_DIR, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        count = 0
        for cls_name, cls_id in YOLO_CLASSES_MAP.items():
            cls_dir = os.path.join(src_base, cls_name)
            if not os.path.exists(cls_dir):
                continue

            for img_file in os.listdir(cls_dir):
                if not img_file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    continue

                # Copy image
                src_path = os.path.join(cls_dir, img_file)
                # Prefix with class to avoid name collisions
                new_name = f"{cls_name}_{img_file}"
                dst_img = os.path.join(img_dir, new_name)
                shutil.copy2(src_path, dst_img)

                # Create label file (full-frame bounding box)
                label_name = os.path.splitext(new_name)[0] + ".txt"
                dst_lbl = os.path.join(lbl_dir, label_name)
                with open(dst_lbl, "w") as f:
                    # class_id  x_center  y_center  width  height (all normalized)
                    f.write(f"{cls_id} 0.5 0.5 1.0 1.0\n")

                count += 1

        print(f"    {split}: {count} images converted")

    print(f"  ✓ YOLO dataset created at: {YOLO_DATA_DIR}")
    return YOLO_DATA_DIR


def validate_yolo_dataset():
    """Check that the YOLO dataset has images and labels."""
    ok = True
    for split in ["train", "val"]:
        img_dir = os.path.join(YOLO_DATA_DIR, "images", split)
        lbl_dir = os.path.join(YOLO_DATA_DIR, "labels", split)

        if not os.path.exists(img_dir):
            print(f"  ✗ Missing: {img_dir}")
            ok = False
            continue

        n_imgs = len([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        n_lbls = len([f for f in os.listdir(lbl_dir) if f.endswith(".txt")]) if os.path.exists(lbl_dir) else 0

        status = "✓" if n_imgs >= 20 else "⚠ LOW"
        print(f"    {split}: {n_imgs} images, {n_lbls} labels  {status}")

        if n_imgs == 0:
            ok = False

    return ok


def train_yolo(
    base_model="yolov8n.pt",
    epochs=50,
    batch_size=16,
    img_size=640,
    resume=False,
    from_folders=False,
):
    """
    Train YOLOv8 on the construction safety dataset.

    Args:
        base_model: Pretrained model to start from
                    'yolov8n.pt' = nano (fastest, least accurate)
                    'yolov8s.pt' = small (good balance)
                    'yolov8m.pt' = medium (better accuracy)
        epochs: Number of training epochs
        batch_size: Batch size
        img_size: Input image size
        resume: Resume from last checkpoint
        from_folders: Convert classification folders before training
    """
    if not YOLO_AVAILABLE:
        print("  ✗ Install ultralytics: pip install ultralytics")
        return

    print("\n" + "=" * 60)
    print("  YOLOv8 TRAINING — CONSTRUCTION SITE SAFETY")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # Convert classification folders if requested
    if from_folders:
        convert_classification_to_yolo()

    # Generate dataset YAML
    yaml_path = generate_dataset_yaml()

    # Validate dataset
    print(f"\n  Checking dataset...")
    if not validate_yolo_dataset():
        print("\n  ✗ Dataset not ready. Options:")
        print("    1. Run: python setup_dataset.py --source /path/to/data")
        print("    2. Then: python train_yolo.py --from-folders")
        print("    3. Or place YOLO-format data in: data/yolo_dataset/")
        return

    # Load model
    print(f"\n  Base model: {base_model}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {img_size}")

    model = YOLO(base_model)

    # Train
    print(f"\n  Starting training...\n")
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        patience=15,              # Early stopping patience
        save=True,
        save_period=10,           # Save checkpoint every 10 epochs
        device="0" if _has_gpu() else "cpu",
        workers=4,
        project=os.path.join(config.BASE_DIR, "runs"),
        name="yolov8_safety",
        exist_ok=True,
        pretrained=True,
        optimizer="Adam",
        lr0=0.001,
        lrf=0.01,                 # Final LR = lr0 * lrf
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        box=7.5,                  # Box loss gain
        cls=0.5,                  # Classification loss gain
        hsv_h=0.015,              # Hue augmentation
        hsv_s=0.7,                # Saturation augmentation
        hsv_v=0.4,                # Value augmentation
        degrees=10,               # Rotation augmentation
        translate=0.1,
        scale=0.5,
        flipud=0.0,               # No vertical flip (not natural for people)
        fliplr=0.5,               # Horizontal flip
        mosaic=1.0,               # Mosaic augmentation
        mixup=0.1,                # Mixup augmentation
        verbose=True,
        resume=resume,
    )

    # Copy best weights to our model directory
    best_weights = os.path.join(config.BASE_DIR, "runs", "yolov8_safety", "weights", "best.pt")
    save_path = os.path.join(config.MODEL_DIR, "yolov8_safety.pt")

    if os.path.exists(best_weights):
        shutil.copy2(best_weights, save_path)
        print(f"\n  ✓ Best weights saved to: {save_path}")

    # Validate
    print(f"\n  Running validation...")
    metrics = model.val(data=yaml_path, verbose=True)

    print(f"\n{'='*60}")
    print(f"  TRAINING COMPLETE")
    print(f"  mAP@50:    {metrics.box.map50:.4f}")
    print(f"  mAP@50-95: {metrics.box.map:.4f}")
    print(f"  Model:     {save_path}")
    print(f"  Finished:  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    return model, results, metrics


def _has_gpu():
    """Check GPU availability."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def export_model(model_path=None, format="onnx"):
    """
    Export trained model to other formats for deployment.

    Args:
        model_path: Path to .pt weights
        format: 'onnx', 'torchscript', 'tflite', 'engine' (TensorRT)
    """
    path = model_path or os.path.join(config.MODEL_DIR, "yolov8_safety.pt")
    if not os.path.exists(path):
        print(f"  ✗ Model not found: {path}")
        return

    model = YOLO(path)
    export_path = model.export(format=format)
    print(f"  ✓ Exported to {format}: {export_path}")
    return export_path


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 Safety Detection Model")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                        help="Base model: yolov8n.pt, yolov8s.pt, yolov8m.pt")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--img-size", type=int, default=640, help="Image size")
    parser.add_argument("--resume", action="store_true", help="Resume training")
    parser.add_argument("--from-folders", action="store_true",
                        help="Convert classification folders to YOLO format first")
    parser.add_argument("--export", type=str, default=None,
                        choices=["onnx", "torchscript", "tflite"],
                        help="Export trained model to format")
    args = parser.parse_args()

    if args.export:
        export_model(format=args.export)
    else:
        train_yolo(
            base_model=args.model,
            epochs=args.epochs,
            batch_size=args.batch,
            img_size=args.img_size,
            resume=args.resume,
            from_folders=args.from_folders,
        )


if __name__ == "__main__":
    main()
