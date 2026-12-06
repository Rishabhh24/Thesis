"""
04b_finetune_sam2.py
────────────────────
FINE-TUNING OPTION B — YOLO + SAM-2 Hybrid Pipeline

This option combines:
  • YOLOv11  →  Fast detection + classification (WHO and WHAT)
  • SAM-2    →  Precise pixel-level segmentation (EXACTLY WHERE)

Use this when:
  - You need pixel-precise masks (measuring zone areas, worker coverage)
  - You want to detect proximity between workers and machinery
  - Your thesis focuses on spatial analysis (efficiency measurement)
  - You want state-of-the-art visual output for your thesis

Three modes in this script:
  MODE 1 → Zero-shot: YOLO detects, SAM-2 segments (NO extra training needed)
  MODE 2 → Auto-label: Generate SAM-2 masks from YOLO boxes (creates training data)
  MODE 3 → Fine-tune: Actually fine-tune SAM-2 on your construction masks

Usage:
    python scripts/04b_finetune_sam2.py --mode zero_shot --source data/images/test
    python scripts/04b_finetune_sam2.py --mode auto_label
    python scripts/04b_finetune_sam2.py --mode finetune
"""

import argparse
import os
import json
import pickle
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from ultralytics import YOLO


# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────
YOLO_WEIGHTS    = "./runs/finetune_yolo/phase2_full_model/weights/best.pt"
# Fallback to base model if fine-tuned weights don't exist
YOLO_FALLBACK   = "./runs/train/construction_base/weights/best.pt"

SAM2_MODEL      = "facebook/sam2-hiera-large"   # best accuracy
# SAM2_MODEL    = "facebook/sam2-hiera-small"   # faster, less VRAM

DATA_ROOT       = Path("./data")
SAM2_MASKS_DIR  = Path("./data/sam2_masks")     # auto-generated masks output
FINETUNE_DIR    = Path("./runs/finetune_sam2")

# Fine-tuning hyperparameters
FT_EPOCHS       = 20
FT_LR           = 1e-5
FT_BATCH        = 2                              # SAM-2 is memory-heavy; keep small

CLASS_NAMES = [
    "hardhat", "NO-hardhat", "vest", "NO-vest",
    "person", "machinery", "vehicle", "safety-cone"
]

# Color map for visualization (BGR)
CLASS_COLORS = {
    "hardhat":     (0, 255, 0),
    "NO-hardhat":  (0, 0, 255),
    "vest":        (0, 200, 0),
    "NO-vest":     (0, 0, 200),
    "person":      (255, 165, 0),
    "machinery":   (255, 0, 255),
    "vehicle":     (0, 255, 255),
    "safety-cone": (255, 255, 0),
}


# ─────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────
def load_yolo(weights: str) -> YOLO:
    path = weights if Path(weights).exists() else YOLO_FALLBACK
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No YOLO weights found at:\n  {weights}\n  {YOLO_FALLBACK}\n"
            "Run 02_train_yolo.py first."
        )
    print(f"📦 Loading YOLO from: {path}")
    return YOLO(path)


def load_sam2():
    """Load SAM-2 predictor. Falls back gracefully if not installed."""
    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        print(f"📦 Loading SAM-2: {SAM2_MODEL}")
        predictor = SAM2ImagePredictor.from_pretrained(SAM2_MODEL)
        return predictor
    except ImportError:
        print("❌ SAM-2 not installed.")
        print("   Run: pip install 'git+https://github.com/facebookresearch/sam2.git'")
        raise


def draw_masks_and_boxes(image: np.ndarray, detections: list) -> np.ndarray:
    """Overlay masks and bounding boxes on image."""
    overlay = image.copy()

    for det in detections:
        cls_name = det["class"]
        color    = CLASS_COLORS.get(cls_name, (128, 128, 128))
        conf     = det["confidence"]

        # Draw mask if available
        if det.get("mask") is not None:
            mask = det["mask"]
            colored = np.zeros_like(image)
            colored[mask > 0] = color
            overlay = cv2.addWeighted(overlay, 1.0, colored, 0.4, 0)

        # Draw bounding box
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

        # Label
        label = f"{cls_name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(overlay, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
        cv2.putText(overlay, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Safety warning icon for violations
        if cls_name in ["NO-hardhat", "NO-vest"]:
            cv2.putText(overlay, "⚠ VIOLATION", (x1, y2 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    return overlay


# ─────────────────────────────────────────────────────────────
#  MODE 1: ZERO-SHOT — YOLO + SAM-2 (No Training Needed)
# ─────────────────────────────────────────────────────────────
def mode_zero_shot(source: str):
    """
    Zero-shot hybrid pipeline:
      1. YOLO detects objects and classifies them
      2. YOLO's bounding boxes are used as prompts for SAM-2
      3. SAM-2 generates precise pixel masks
      4. Result: class label + confidence + precise mask per object

    No extra training needed — works out of the box.
    """
    print("\n" + "─" * 60)
    print("  MODE 1: Zero-Shot YOLO + SAM-2 Pipeline")
    print("─" * 60)
    print("  No fine-tuning needed — using pretrained SAM-2\n")

    yolo_model = load_yolo(YOLO_WEIGHTS)
    sam2_pred  = load_sam2()
    device     = "cuda" if torch.cuda.is_available() else "cpu"

    # Collect image files
    source_path = Path(source)
    if source_path.is_dir():
        image_files = list(source_path.glob("*.jpg")) + \
                      list(source_path.glob("*.jpeg")) + \
                      list(source_path.glob("*.png"))
    elif source_path.is_file():
        image_files = [source_path]
    else:
        print(f"❌ Source not found: {source}")
        return

    print(f"  Processing {len(image_files)} images from: {source}")

    out_dir = Path("./runs/zero_shot_output")
    out_dir.mkdir(parents=True, exist_ok=True)

    for img_path in image_files:
        print(f"\n  🖼️  {img_path.name}")

        # Load image
        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            print(f"     ⚠️  Could not read image — skipping.")
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # ── Step 1: YOLO Detection ─────────────────────────
        yolo_results = yolo_model(image_bgr, conf=0.4, iou=0.45, verbose=False)[0]
        boxes  = yolo_results.boxes.xyxy.cpu().numpy()   # [x1,y1,x2,y2]
        scores = yolo_results.boxes.conf.cpu().numpy()
        cls_ids = yolo_results.boxes.cls.cpu().numpy().astype(int)

        if len(boxes) == 0:
            print("     No detections found.")
            continue

        print(f"     YOLO found {len(boxes)} objects")

        # ── Step 2: SAM-2 Segmentation ────────────────────
        detections = []

        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            sam2_pred.set_image(image_rgb)

            for box, score, cls_id in zip(boxes, scores, cls_ids):
                cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"cls_{cls_id}"

                # SAM-2 takes the YOLO bounding box as a spatial prompt
                masks, mask_scores, _ = sam2_pred.predict(
                    box=box[None, :],           # shape [1, 4]
                    multimask_output=False,     # return best single mask
                )

                best_mask = masks[0]            # shape [H, W] boolean

                detections.append({
                    "class":      cls_name,
                    "confidence": float(score),
                    "box":        box.tolist(),
                    "mask":       best_mask,
                    "mask_score": float(mask_scores[0]),
                })
                print(f"     ✓ {cls_name:<15} conf={score:.2f}  mask_score={mask_scores[0]:.2f}")

        # ── Step 3: Visualize ─────────────────────────────
        result_img = draw_masks_and_boxes(image_bgr, detections)
        out_path = out_dir / f"result_{img_path.name}"
        cv2.imwrite(str(out_path), result_img)

    print(f"\n✅ Zero-shot results saved to: {out_dir}/")


# ─────────────────────────────────────────────────────────────
#  MODE 2: AUTO-LABEL — Generate SAM-2 Masks from YOLO Boxes
# ─────────────────────────────────────────────────────────────
def mode_auto_label():
    """
    Uses YOLO boxes to prompt SAM-2 and auto-generate segmentation masks.
    This creates pseudo-labeled training data for SAM-2 fine-tuning (Mode 3).

    Output format: pickle files containing {image_path, mask, box, class}
    """
    print("\n" + "─" * 60)
    print("  MODE 2: Auto-Label with SAM-2")
    print("─" * 60)
    print("  Generating segmentation masks from YOLO detections...\n")

    yolo_model = load_yolo(YOLO_WEIGHTS)
    sam2_pred  = load_sam2()
    device     = "cuda" if torch.cuda.is_available() else "cpu"

    SAM2_MASKS_DIR.mkdir(parents=True, exist_ok=True)

    img_dir = DATA_ROOT / "images" / "train"
    if not img_dir.exists():
        print(f"❌ Training images not found: {img_dir}")
        return

    images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    print(f"  Found {len(images)} training images")

    all_samples = []

    for idx, img_path in enumerate(images):
        print(f"\r  Processing {idx+1}/{len(images)}: {img_path.name}", end="", flush=True)

        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # YOLO detection
        yolo_results = yolo_model(image_bgr, conf=0.4, verbose=False)[0]
        if len(yolo_results.boxes) == 0:
            continue

        boxes   = yolo_results.boxes.xyxy.cpu().numpy()
        cls_ids = yolo_results.boxes.cls.cpu().numpy().astype(int)

        # SAM-2 masking
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            sam2_pred.set_image(image_rgb)

            for box, cls_id in zip(boxes, cls_ids):
                masks, scores, _ = sam2_pred.predict(
                    box=box[None, :],
                    multimask_output=False,
                )

                if scores[0] < 0.7:             # skip low-confidence masks
                    continue

                cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else "unknown"

                sample = {
                    "image_path": str(img_path),
                    "image_rgb":  image_rgb,
                    "mask":       masks[0],      # boolean [H, W]
                    "box":        box,
                    "class_id":   cls_id,
                    "class_name": cls_name,
                }
                all_samples.append(sample)

    print(f"\n\n  Generated {len(all_samples)} mask samples")

    # Save samples
    out_file = SAM2_MASKS_DIR / "pseudo_labels.pkl"
    with open(out_file, "wb") as f:
        pickle.dump(all_samples, f)

    print(f"✅ Pseudo-labels saved to: {out_file}")
    print("   Next: python scripts/04b_finetune_sam2.py --mode finetune")


# ─────────────────────────────────────────────────────────────
#  MODE 3: FINE-TUNE SAM-2 on Construction Domain
# ─────────────────────────────────────────────────────────────
def mode_finetune():
    """
    Fine-tunes SAM-2's mask decoder on construction site masks.

    Architecture insight:
    - SAM-2 has 3 parts: image encoder, prompt encoder, mask decoder
    - We FREEZE the image encoder (heavy, already powerful)
    - We TRAIN only the mask decoder (lightweight, domain-specific)
    - This requires ~10-12 GB VRAM

    Requires: pseudo_labels.pkl from Mode 2, or manually annotated masks.
    """
    print("\n" + "─" * 60)
    print("  MODE 3: SAM-2 Fine-Tuning (Mask Decoder)")
    print("─" * 60)

    pseudo_label_file = SAM2_MASKS_DIR / "pseudo_labels.pkl"
    if not pseudo_label_file.exists():
        print(f"❌ No pseudo-labels found at: {pseudo_label_file}")
        print("   Run Mode 2 first: python scripts/04b_finetune_sam2.py --mode auto_label")
        return

    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError:
        print("❌ SAM-2 not installed. Run: pip install 'git+https://github.com/facebookresearch/sam2.git'")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("⚠️  SAM-2 fine-tuning on CPU will be extremely slow. GPU strongly recommended.")

    # ── Load pseudo-labels ─────────────────────────────────
    print("  Loading pseudo-labels...")
    with open(pseudo_label_file, "rb") as f:
        samples = pickle.load(f)
    print(f"  {len(samples)} training samples loaded")

    # ── Load SAM-2 ─────────────────────────────────────────
    print(f"  Loading SAM-2: {SAM2_MODEL}")
    predictor = SAM2ImagePredictor.from_pretrained(SAM2_MODEL)
    model = predictor.model.to(device)

    # ── Freeze image encoder, unfreeze mask decoder ────────
    print("  Freezing image encoder, training mask decoder only...")
    for name, param in model.named_parameters():
        if "image_encoder" in name:
            param.requires_grad = False         # freeze: 632M params
        else:
            param.requires_grad = True          # train: mask decoder ~4M params

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params     = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {trainable_params/1e6:.1f}M / {total_params/1e6:.1f}M params")

    # ── Optimizer ─────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=FT_LR,
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FT_EPOCHS, eta_min=FT_LR * 0.01
    )

    FINETUNE_DIR.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    history = []

    # ── Training loop ──────────────────────────────────────
    print(f"\n  Starting fine-tuning: {FT_EPOCHS} epochs")
    print("  " + "─" * 40)

    model.train()
    for epoch in range(1, FT_EPOCHS + 1):
        np.random.shuffle(samples)
        epoch_loss = 0.0
        n_batches  = 0

        for i in range(0, len(samples), FT_BATCH):
            batch = samples[i : i + FT_BATCH]

            batch_loss = 0.0
            optimizer.zero_grad()

            for sample in batch:
                image_rgb = sample["image_rgb"]
                gt_mask   = torch.tensor(sample["mask"], dtype=torch.float32).to(device)
                box       = torch.tensor(sample["box"],  dtype=torch.float32).to(device)

                # Encode image
                with torch.no_grad():
                    predictor.set_image(image_rgb)

                # Get mask prediction
                sparse_emb, dense_emb = model.sam_prompt_encoder(
                    points=None,
                    boxes=box.unsqueeze(0).unsqueeze(0),
                    masks=None,
                )
                pred_masks, pred_ious, _, _ = model.sam_mask_decoder(
                    image_embeddings=predictor._features["image_embed"],
                    image_pe=model.sam_prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_emb,
                    dense_prompt_embeddings=dense_emb,
                    multimask_output=False,
                    repeat_image=False,
                    high_res_features=predictor._features.get("high_res_feats"),
                )

                pred_mask = pred_masks[0, 0]            # [H, W]

                # Resize gt to match pred if needed
                if pred_mask.shape != gt_mask.shape:
                    gt_mask = torch.nn.functional.interpolate(
                        gt_mask.unsqueeze(0).unsqueeze(0),
                        size=pred_mask.shape, mode="nearest"
                    ).squeeze()

                # Binary cross-entropy + Dice loss (standard for segmentation)
                bce_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    pred_mask, gt_mask
                )

                pred_prob   = torch.sigmoid(pred_mask)
                intersection = (pred_prob * gt_mask).sum()
                dice_loss    = 1 - (2 * intersection + 1) / \
                               (pred_prob.sum() + gt_mask.sum() + 1)

                loss = bce_loss + dice_loss
                batch_loss += loss

            batch_loss /= len(batch)
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += batch_loss.item()
            n_batches  += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        history.append(avg_loss)

        print(f"  Epoch [{epoch:>3}/{FT_EPOCHS}]  Loss: {avg_loss:.4f}  "
              f"LR: {scheduler.get_last_lr()[0]:.2e}")

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            ckpt_path = FINETUNE_DIR / "sam2_construction_best.pt"
            torch.save(model.state_dict(), ckpt_path)
            print(f"              ✅ Best model saved ({avg_loss:.4f})")

    # ── Save final model ───────────────────────────────────
    final_path = FINETUNE_DIR / "sam2_construction_final.pt"
    torch.save(model.state_dict(), final_path)

    # ── Plot training curve ────────────────────────────────
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(history) + 1), history, "b-", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss (BCE + Dice)")
    plt.title("SAM-2 Fine-Tuning Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = FINETUNE_DIR / "training_loss.png"
    plt.savefig(plot_path, dpi=150)
    print(f"\n  Training curve saved: {plot_path}")

    print("\n" + "=" * 60)
    print("✅ SAM-2 Fine-Tuning Complete!")
    print(f"   Best model  : {FINETUNE_DIR / 'sam2_construction_best.pt'}")
    print(f"   Final model : {final_path}")
    print(f"   Best loss   : {best_loss:.4f}")
    print()
    print("   To run inference with fine-tuned SAM-2:")
    print("   python scripts/05_inference.py --mode sam2")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Construction Safety AI — SAM-2 Pipeline (Option B)")
    print("=" * 60)
    print()
    print("  Available modes:")
    print("  • zero_shot  → YOLO + SAM-2 with no extra training (recommended first)")
    print("  • auto_label → Generate masks from YOLO boxes using SAM-2")
    print("  • finetune   → Fine-tune SAM-2 mask decoder on generated masks")
    print()

    parser = argparse.ArgumentParser(description="YOLO + SAM-2 hybrid pipeline")
    parser.add_argument(
        "--mode", type=str, default="zero_shot",
        choices=["zero_shot", "auto_label", "finetune"],
        help="Which mode to run"
    )
    parser.add_argument(
        "--source", type=str, default="./data/images/test",
        help="Image or folder for zero_shot mode"
    )
    parser.add_argument(
        "--yolo_weights", type=str, default=YOLO_WEIGHTS,
        help="Path to YOLO weights"
    )
    args = parser.parse_args()

    if args.yolo_weights != YOLO_WEIGHTS:
        global YOLO_WEIGHTS
        YOLO_WEIGHTS = args.yolo_weights

    if args.mode == "zero_shot":
        mode_zero_shot(args.source)
    elif args.mode == "auto_label":
        mode_auto_label()
    elif args.mode == "finetune":
        mode_finetune()


if __name__ == "__main__":
    main()
