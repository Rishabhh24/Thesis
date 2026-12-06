"""
03_evaluate.py
──────────────
Evaluates a trained YOLO model on the test set.
Generates: mAP, precision, recall, confusion matrix, PR curves.

Run this after 02_train_yolo.py to understand model performance
BEFORE choosing which fine-tuning path to take.

Usage:
    python scripts/03_evaluate.py
    python scripts/03_evaluate.py --weights runs/train/construction_base/weights/best.pt
"""

import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots

from ultralytics import YOLO


# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────
DEFAULT_WEIGHTS = "./runs/train/construction_base/weights/best.pt"
DATA_YAML       = "./data/dataset.yaml"
EVAL_OUTPUT     = "./runs/evaluation"

CLASS_NAMES = [
    "hardhat", "NO-hardhat", "vest", "NO-vest",
    "person", "machinery", "vehicle", "safety-cone"
]

# Safety-critical classes — we care MORE about these
CRITICAL_CLASSES = ["NO-hardhat", "NO-vest"]


def evaluate(weights_path: str):
    print("=" * 60)
    print("  Construction Safety AI — Model Evaluation")
    print("=" * 60)
    print(f"\n  Weights: {weights_path}")
    print(f"  Data   : {DATA_YAML}\n")

    if not Path(weights_path).exists():
        print(f"❌ Weights file not found: {weights_path}")
        print("   Run 02_train_yolo.py first.")
        return

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(weights_path)

    # ── Evaluate on validation set ─────────────────────────
    print("📊 Running evaluation on validation set...")
    val_results = model.val(
        data=DATA_YAML,
        split="val",
        batch=16,
        imgsz=640,
        device=device,
        plots=True,
        save_json=True,
        project=EVAL_OUTPUT,
        name="val",
        verbose=True,
    )

    # ── Evaluate on test set ───────────────────────────────
    print("\n📊 Running evaluation on test set...")
    test_results = model.val(
        data=DATA_YAML,
        split="test",
        batch=16,
        imgsz=640,
        device=device,
        plots=True,
        save_json=True,
        project=EVAL_OUTPUT,
        name="test",
        verbose=True,
    )

    # ── Per-class metrics ──────────────────────────────────
    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)

    metrics = test_results.results_dict
    print(f"\n  Overall Metrics (Test Set):")
    print(f"  {'mAP@50':<20} {metrics.get('metrics/mAP50(B)', 0):.4f}")
    print(f"  {'mAP@50-95':<20} {metrics.get('metrics/mAP50-95(B)', 0):.4f}")
    print(f"  {'Precision':<20} {metrics.get('metrics/precision(B)', 0):.4f}")
    print(f"  {'Recall':<20} {metrics.get('metrics/recall(B)', 0):.4f}")

    # ── Safety alert analysis ──────────────────────────────
    print(f"\n  ⚠️  Safety-Critical Class Performance:")
    print(f"  (High recall = fewer missed violations)")
    print()

    # Get per-class AP from YOLO results
    if hasattr(test_results, 'ap_class_index') and test_results.ap_class_index is not None:
        ap50_per_class = test_results.box.ap50
        for i, cls_idx in enumerate(test_results.ap_class_index):
            cls_name = CLASS_NAMES[cls_idx] if cls_idx < len(CLASS_NAMES) else f"class_{cls_idx}"
            ap = ap50_per_class[i] if i < len(ap50_per_class) else 0.0
            flag = " ⚠️  CRITICAL" if cls_name in CRITICAL_CLASSES else ""
            print(f"  {cls_name:<20} AP@50: {ap:.4f}{flag}")

    # ── Recommendation ─────────────────────────────────────
    overall_map = metrics.get("metrics/mAP50(B)", 0)
    print("\n" + "=" * 60)
    print("  FINE-TUNING RECOMMENDATION")
    print("=" * 60)

    if overall_map >= 0.85:
        print(f"\n  mAP@50 = {overall_map:.3f} → Model is performing well!")
        print("  ✅ Consider fine-tuning with SAM-2 for better segmentation precision.")
        print("     → python scripts/04b_finetune_sam2.py")
    elif overall_map >= 0.65:
        print(f"\n  mAP@50 = {overall_map:.3f} → Good but room to improve.")
        print("  ✅ Recommended: YOLO fine-tuning (Phase 2 unlocked backbone)")
        print("     → python scripts/04a_finetune_yolo.py")
    else:
        print(f"\n  mAP@50 = {overall_map:.3f} → Performance needs improvement.")
        print("  ✅ Start with YOLO fine-tuning, more data, or better augmentation.")
        print("     → python scripts/04a_finetune_yolo.py")

    print()
    print(f"  Plots saved to: {EVAL_OUTPUT}/")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    evaluate(args.weights)
