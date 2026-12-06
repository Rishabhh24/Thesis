"""
============================================================
 train.py - Model Training Pipeline
 AI Construction Site Safety System
============================================================

Usage:
  python train.py --model all          # Train all 4 models
  python train.py --model hardhat      # Train only hard hat model
  python train.py --model vest         # Train only vest model
  python train.py --model fall_risk    # Train only fall risk model
  python train.py --model machinery    # Train only machinery model
  python train.py --model all --no-finetune  # Phase 1 only (faster)
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from datetime import datetime

import config
from models.base_model import SafetyCNN
from utils.data_loader import get_data_generators, get_tf_dataset
from utils.visualization import plot_training_history, plot_confusion_matrix, plot_roc_curve


def check_gpu():
    """Check and print GPU availability."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"\n  ✓ GPU detected: {len(gpus)} device(s)")
        for gpu in gpus:
            print(f"    - {gpu.name}")
        # Allow memory growth to avoid OOM
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("\n  ⚠ No GPU detected — training will use CPU (slower)")
    return len(gpus) > 0


def validate_dataset(model_key):
    """Check that dataset directories exist and contain images."""
    model_cfg = config.MODELS[model_key]
    classes = model_cfg["classes"]

    for split, base_dir in [("train", config.TRAIN_DIR), ("val", config.VAL_DIR)]:
        for cls in classes:
            cls_dir = os.path.join(base_dir, cls)
            if not os.path.exists(cls_dir):
                print(f"\n  ✗ Missing directory: {cls_dir}")
                print(f"    Create it and add images for class '{cls}'")
                return False

            n_images = len([
                f for f in os.listdir(cls_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
            ])
            if n_images == 0:
                print(f"\n  ✗ No images found in: {cls_dir}")
                print(f"    Add training images for class '{cls}'")
                return False

            print(f"    {split}/{cls}: {n_images} images")

    return True


def train_single_model(model_key, fine_tune=True):
    """
    Train a single safety detection model.

    Args:
        model_key: Key from config.MODELS
        fine_tune: Whether to do Phase 2 fine-tuning
    """
    model_cfg = config.MODELS[model_key]
    print(f"\n{'='*60}")
    print(f"  TRAINING: {model_cfg['name']}")
    print(f"  Classes: {model_cfg['classes']}")
    print(f"  Save path: {model_cfg['save_path']}")
    print(f"{'='*60}")

    # Validate dataset
    print(f"\n  Checking dataset...")
    if not validate_dataset(model_key):
        print(f"\n  ✗ Dataset validation failed for '{model_key}'. Skipping.")
        return None

    # Load data
    print(f"\n  Loading data with augmentation...")
    try:
        train_ds, val_ds = get_tf_dataset(model_key)
    except Exception as e:
        print(f"  ✗ Error loading data: {e}")
        print(f"  Falling back to ImageDataGenerator...")
        train_ds, val_ds = get_data_generators(model_key)

    # Build and train model
    cnn = SafetyCNN(model_key)
    cnn.build()

    # Phase 1: Train head only
    history1 = cnn.train_phase1(train_ds, val_ds, epochs=config.EPOCHS)

    # Phase 2: Fine-tune (optional)
    if fine_tune:
        history2 = cnn.train_phase2(train_ds, val_ds, epochs=config.FINE_TUNE_EPOCHS)

    # Save training plots
    print(f"\n  Generating training plots...")
    try:
        plot_training_history(history1, model_cfg["name"])
    except Exception as e:
        print(f"  ⚠ Could not generate plots: {e}")

    # Evaluate on validation set
    print(f"\n  Evaluating model...")
    cnn.evaluate(val_ds)

    # Generate confusion matrix and ROC curve
    try:
        print(f"  Generating evaluation plots...")
        y_true = []
        y_pred_probs = []

        for images, labels in val_ds:
            preds = cnn.model.predict(images, verbose=0)
            y_true.extend(labels.numpy().flatten())
            y_pred_probs.extend(preds.flatten())

        y_true = np.array(y_true)
        y_pred_probs = np.array(y_pred_probs)
        y_pred = (y_pred_probs >= 0.5).astype(int)

        plot_confusion_matrix(y_true, y_pred, model_cfg["classes"], model_cfg["name"])
        plot_roc_curve(y_true, y_pred_probs, model_cfg["name"])
    except Exception as e:
        print(f"  ⚠ Could not generate eval plots: {e}")

    print(f"\n  ✓ Training complete: {model_cfg['name']}")
    print(f"    Model saved to: {model_cfg['save_path']}")
    return cnn


def main():
    parser = argparse.ArgumentParser(description="Train AI Safety Detection Models")
    parser.add_argument(
        "--model", type=str, default="all",
        choices=["all", "hardhat", "vest", "fall_risk", "machinery"],
        help="Which model to train (default: all)",
    )
    parser.add_argument(
        "--no-finetune", action="store_true",
        help="Skip Phase 2 fine-tuning (faster, slightly lower accuracy)",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Override batch size",
    )
    args = parser.parse_args()

    # Override config if specified
    if args.epochs:
        config.EPOCHS = args.epochs
    if args.batch_size:
        config.BATCH_SIZE = args.batch_size

    print("\n" + "=" * 60)
    print("  AI CONSTRUCTION SAFETY — MODEL TRAINING")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    has_gpu = check_gpu()

    if args.model == "all":
        models_to_train = list(config.MODELS.keys())
    else:
        models_to_train = [args.model]

    print(f"\n  Models to train: {models_to_train}")
    print(f"  Fine-tuning: {'OFF' if args.no_finetune else 'ON'}")
    print(f"  Epochs (Phase 1): {config.EPOCHS}")
    print(f"  Epochs (Phase 2): {config.FINE_TUNE_EPOCHS}")
    print(f"  Batch size: {config.BATCH_SIZE}")
    print(f"  Image size: {config.IMG_SIZE}")

    trained = {}
    for key in models_to_train:
        model = train_single_model(key, fine_tune=not args.no_finetune)
        if model:
            trained[key] = model

    print(f"\n{'='*60}")
    print(f"  TRAINING COMPLETE")
    print(f"  Successfully trained: {list(trained.keys())}")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
