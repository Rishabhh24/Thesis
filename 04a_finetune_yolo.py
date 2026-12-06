"""
04a_finetune_yolo.py
────────────────────
FINE-TUNING OPTION A — YOLOv11 Two-Phase Fine-Tuning

This is the recommended approach when:
  - You want faster inference (real-time on drone or site camera)
  - You have limited GPU memory
  - You want to adapt the model to your specific site/environment
  - You need a deployable, lightweight model

Strategy:
  Phase 1 → Freeze backbone, train detection head only (fast adaptation)
  Phase 2 → Unfreeze all layers, full model fine-tuning at very low LR

Why two phases?
  - Directly training the full model with a normal LR causes "catastrophic forgetting"
    (the model forgets what it learned from COCO)
  - Phase 1 lets the head adapt to your classes first
  - Phase 2 then subtly refines the backbone features for your domain

Usage:
    python scripts/04a_finetune_yolo.py
    python scripts/04a_finetune_yolo.py --weights runs/train/construction_base/weights/best.pt
"""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────
DEFAULT_WEIGHTS     = "./runs/train/construction_base/weights/best.pt"
DATA_YAML           = "./data/dataset.yaml"
PROJECT_DIR         = "./runs/finetune_yolo"

# Phase 1 settings
PHASE1_NAME         = "phase1_head_only"
PHASE1_EPOCHS       = 30
PHASE1_LR           = 0.001
PHASE1_FREEZE       = 10           # freeze first 10 layers (backbone)
PHASE1_BATCH        = 16

# Phase 2 settings
PHASE2_NAME         = "phase2_full_model"
PHASE2_EPOCHS       = 70
PHASE2_LR           = 0.0001      # very low — avoid catastrophic forgetting
PHASE2_BATCH        = 8           # smaller batch with full model
PHASE2_FREEZE       = 0           # unfreeze everything


def get_device():
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"🖥️  GPU: {torch.cuda.get_device_name(0)} ({vram:.1f} GB VRAM)")
        return 0
    print("⚠️  No GPU — using CPU")
    return "cpu"


def run_phase1(base_weights: str, device) -> str:
    """
    Phase 1: Freeze backbone, train only the detection head.
    Fast and prevents early corruption of pretrained features.
    """
    print("\n" + "─" * 60)
    print("  PHASE 1 — Head-Only Training (Frozen Backbone)")
    print("─" * 60)
    print(f"  Starting from : {base_weights}")
    print(f"  Frozen layers : first {PHASE1_FREEZE} layers")
    print(f"  Epochs        : {PHASE1_EPOCHS}")
    print(f"  Learning rate : {PHASE1_LR}")
    print()

    model = YOLO(base_weights)

    model.train(
        data=DATA_YAML,
        epochs=PHASE1_EPOCHS,
        imgsz=640,
        batch=PHASE1_BATCH,
        device=device,

        # Freeze backbone layers
        freeze=PHASE1_FREEZE,

        # Lower LR since backbone is frozen
        lr0=PHASE1_LR,
        lrf=0.1,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        cos_lr=True,

        # Augmentation
        augment=True,
        mosaic=1.0,
        degrees=10.0,
        flipud=0.1,
        fliplr=0.5,
        hsv_s=0.7,
        hsv_v=0.4,

        optimizer="AdamW",
        patience=20,
        save=True,
        val=True,
        plots=True,
        project=PROJECT_DIR,
        name=PHASE1_NAME,
        exist_ok=True,
        verbose=True,
    )

    phase1_weights = str(Path(PROJECT_DIR) / PHASE1_NAME / "weights" / "best.pt")
    print(f"\n✅ Phase 1 complete → {phase1_weights}")
    return phase1_weights


def run_phase2(phase1_weights: str, device) -> str:
    """
    Phase 2: Unfreeze everything, fine-tune end-to-end at very low LR.
    Subtly adapts backbone features to construction/drone domain.
    """
    print("\n" + "─" * 60)
    print("  PHASE 2 — Full Model Fine-Tuning (All Layers)")
    print("─" * 60)
    print(f"  Starting from : {phase1_weights}")
    print(f"  Frozen layers : None (full model)")
    print(f"  Epochs        : {PHASE2_EPOCHS}")
    print(f"  Learning rate : {PHASE2_LR}  (very low to prevent forgetting)")
    print()

    model = YOLO(phase1_weights)

    model.train(
        data=DATA_YAML,
        epochs=PHASE2_EPOCHS,
        imgsz=640,
        batch=PHASE2_BATCH,
        device=device,

        # Full model — no freezing
        freeze=PHASE2_FREEZE,

        # Very low LR to subtly adjust backbone
        lr0=PHASE2_LR,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5,
        cos_lr=True,

        # Stronger augmentation in phase 2
        augment=True,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        degrees=15.0,
        translate=0.1,
        scale=0.6,
        flipud=0.1,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        perspective=0.0001,     # simulates drone angle variation
        close_mosaic=10,        # stabilize last 10 epochs

        optimizer="AdamW",
        patience=30,
        save=True,
        val=True,
        plots=True,
        project=PROJECT_DIR,
        name=PHASE2_NAME,
        exist_ok=True,
        verbose=True,
    )

    final_weights = str(Path(PROJECT_DIR) / PHASE2_NAME / "weights" / "best.pt")
    print(f"\n✅ Phase 2 complete → {final_weights}")
    return final_weights


def finetune_yolo(base_weights: str):
    print("=" * 60)
    print("  Construction Safety AI — YOLO Fine-Tuning (Option A)")
    print("=" * 60)

    if not Path(base_weights).exists():
        print(f"❌ Base weights not found: {base_weights}")
        print("   Run 02_train_yolo.py first.")
        return

    device = get_device()

    # ── Run both phases ────────────────────────────────────
    phase1_weights = run_phase1(base_weights, device)
    phase2_weights = run_phase2(phase1_weights, device)

    # ── Final summary ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("✅ YOLO Fine-Tuning Complete!")
    print(f"   Final weights: {phase2_weights}")
    print()
    print("   What's next?")
    print("   • Run inference  : python scripts/05_inference.py")
    print("   • Or try SAM-2   : python scripts/04b_finetune_sam2.py")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv11 — two-phase strategy")
    parser.add_argument(
        "--weights", type=str, default=DEFAULT_WEIGHTS,
        help="Path to base trained weights"
    )
    args = parser.parse_args()
    finetune_yolo(args.weights)
