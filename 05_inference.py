"""
05_inference.py
───────────────
Run inference on images, video, or webcam using your trained pipeline.

Supports:
  --mode yolo      → Pure YOLO detection (fastest, real-time)
  --mode sam2      → YOLO + SAM-2 segmentation (most precise)
  --mode sam2_ft   → YOLO + fine-tuned SAM-2 (best domain accuracy)

Usage:
    python scripts/05_inference.py --source data/images/test
    python scripts/05_inference.py --source site_video.mp4 --mode sam2
    python scripts/05_inference.py --source 0              # webcam
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────
YOLO_WEIGHTS       = "./runs/finetune_yolo/phase2_full_model/weights/best.pt"
YOLO_FALLBACK      = "./runs/train/construction_base/weights/best.pt"
SAM2_MODEL         = "facebook/sam2-hiera-large"
SAM2_FT_WEIGHTS    = "./runs/finetune_sam2/sam2_construction_best.pt"
OUTPUT_DIR         = Path("./runs/inference_output")
CONF_THRESHOLD     = 0.45
IOU_THRESHOLD      = 0.45

CLASS_NAMES = [
    "hardhat", "NO-hardhat", "vest", "NO-vest",
    "person", "machinery", "vehicle", "safety-cone"
]
VIOLATION_CLASSES = {"NO-hardhat", "NO-vest"}

CLASS_COLORS = {
    "hardhat":     (34, 197, 94),
    "NO-hardhat":  (239, 68, 68),
    "vest":        (16, 185, 129),
    "NO-vest":     (220, 38, 38),
    "person":      (251, 146, 60),
    "machinery":   (168, 85, 247),
    "vehicle":     (6, 182, 212),
    "safety-cone": (250, 204, 21),
}


# ─────────────────────────────────────────────────────────────
#  YOLO-ONLY INFERENCE
# ─────────────────────────────────────────────────────────────
def run_yolo_inference(source: str):
    """Fast YOLO-only detection. Good for real-time monitoring."""
    weights = YOLO_WEIGHTS if Path(YOLO_WEIGHTS).exists() else YOLO_FALLBACK
    model = YOLO(weights)

    print(f"  Running YOLO inference on: {source}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=source,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=640,
        stream=True,
        save=True,
        save_txt=True,
        project=str(OUTPUT_DIR),
        name="yolo",
        verbose=False,
    )

    violation_count = 0
    frame_count     = 0
    t0 = time.time()

    for result in results:
        frame_count += 1
        boxes   = result.boxes
        classes = boxes.cls.cpu().numpy().astype(int) if len(boxes) else []

        for cls_id in classes:
            if cls_id < len(CLASS_NAMES) and CLASS_NAMES[cls_id] in VIOLATION_CLASSES:
                violation_count += 1

        if frame_count % 30 == 0:
            fps = frame_count / (time.time() - t0)
            print(f"  Frame {frame_count} | FPS: {fps:.1f} | Violations so far: {violation_count}")

    elapsed = time.time() - t0
    print(f"\n  ✅ Done | Frames: {frame_count} | Time: {elapsed:.1f}s | "
          f"Total violations: {violation_count}")


# ─────────────────────────────────────────────────────────────
#  YOLO + SAM-2 INFERENCE
# ─────────────────────────────────────────────────────────────
def run_sam2_inference(source: str, use_finetuned: bool = False):
    """
    YOLO detection → SAM-2 segmentation per frame.
    Slower but gives pixel-precise masks and richer spatial analysis.
    """
    try:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError:
        print("❌ SAM-2 not installed. Run: pip install 'git+https://github.com/facebookresearch/sam2.git'")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.bfloat16 if device == "cuda" else torch.float32

    # Load models
    weights = YOLO_WEIGHTS if Path(YOLO_WEIGHTS).exists() else YOLO_FALLBACK
    yolo    = YOLO(weights)
    print(f"  YOLO loaded from: {weights}")

    predictor = SAM2ImagePredictor.from_pretrained(SAM2_MODEL)

    if use_finetuned and Path(SAM2_FT_WEIGHTS).exists():
        print(f"  Loading fine-tuned SAM-2 weights: {SAM2_FT_WEIGHTS}")
        state_dict = torch.load(SAM2_FT_WEIGHTS, map_location=device)
        predictor.model.load_state_dict(state_dict, strict=False)
    elif use_finetuned:
        print(f"  ⚠️  Fine-tuned weights not found at {SAM2_FT_WEIGHTS} — using base SAM-2")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Handle video vs image vs webcam
    source_path = Path(source)
    is_video = source == "0" or (source_path.exists() and source_path.suffix in [".mp4", ".avi", ".mov"])

    if is_video:
        cap = cv2.VideoCapture(0 if source == "0" else str(source_path))
        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30

        out_path = OUTPUT_DIR / "sam2_output.mp4"
        writer   = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h)
        )
        frames = _video_frames(cap)
    else:
        if source_path.is_dir():
            img_files = list(source_path.glob("*.jpg")) + list(source_path.glob("*.png"))
        else:
            img_files = [source_path]
        frames = ((cv2.imread(str(f)), f.name) for f in img_files)
        writer = None

    frame_count     = 0
    violation_count = 0
    t0 = time.time()

    for frame_data in frames:
        if is_video:
            image_bgr, frame_name = frame_data
        else:
            image_bgr, frame_name = frame_data

        if image_bgr is None:
            continue

        frame_count += 1
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # YOLO detect
        yolo_result = yolo(image_bgr, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)[0]
        if len(yolo_result.boxes) == 0:
            if writer:
                writer.write(image_bgr)
            continue

        boxes   = yolo_result.boxes.xyxy.cpu().numpy()
        cls_ids = yolo_result.boxes.cls.cpu().numpy().astype(int)
        scores  = yolo_result.boxes.conf.cpu().numpy()

        # SAM-2 segment
        result_frame = image_bgr.copy()

        with torch.inference_mode(), torch.autocast(device, dtype=dtype):
            predictor.set_image(image_rgb)

            for box, cls_id, score in zip(boxes, cls_ids, scores):
                cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"cls_{cls_id}"
                color_rgb = CLASS_COLORS.get(cls_name, (128, 128, 128))
                color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])  # RGB → BGR

                masks, mask_scores, _ = predictor.predict(
                    box=box[None, :],
                    multimask_output=False,
                )
                mask = masks[0]

                # Draw mask overlay
                colored = np.zeros_like(result_frame)
                colored[mask] = color_bgr
                result_frame = cv2.addWeighted(result_frame, 1.0, colored, 0.45, 0)

                # Draw box
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(result_frame, (x1, y1), (x2, y2), color_bgr, 2)

                # Label
                label = f"{cls_name} {score:.2f}"
                cv2.rectangle(result_frame, (x1, y1 - 20), (x1 + len(label) * 8, y1), color_bgr, -1)
                cv2.putText(result_frame, label, (x1 + 2, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                if cls_name in VIOLATION_CLASSES:
                    violation_count += 1
                    cv2.putText(result_frame, "VIOLATION", (x1, y2 + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # FPS overlay
        fps = frame_count / (time.time() - t0 + 1e-6)
        cv2.putText(result_frame, f"FPS: {fps:.1f} | Violations: {violation_count}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        if writer:
            writer.write(result_frame)
        else:
            out_path = OUTPUT_DIR / f"sam2_{frame_name}"
            cv2.imwrite(str(out_path), result_frame)

    if writer:
        writer.release()

    elapsed = time.time() - t0
    print(f"\n  ✅ Done | Frames: {frame_count} | Time: {elapsed:.1f}s | "
          f"Avg FPS: {frame_count/elapsed:.1f} | Violations: {violation_count}")
    print(f"  Output saved to: {OUTPUT_DIR}/")


def _video_frames(cap):
    """Generator that yields (frame, frame_name) from VideoCapture."""
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        yield frame, f"frame_{frame_idx:06d}.jpg"
        frame_idx += 1
    cap.release()


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Construction Safety AI — Inference")
    print("=" * 60)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", type=str, default="./data/images/test",
        help="Image file, image folder, video file, or 0 for webcam"
    )
    parser.add_argument(
        "--mode", type=str, default="yolo",
        choices=["yolo", "sam2", "sam2_ft"],
        help="yolo=detection only | sam2=+segmentation | sam2_ft=+fine-tuned SAM-2"
    )
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    args = parser.parse_args()

    print(f"\n  Source : {args.source}")
    print(f"  Mode   : {args.mode}\n")

    if args.mode == "yolo":
        run_yolo_inference(args.source)
    elif args.mode == "sam2":
        run_sam2_inference(args.source, use_finetuned=False)
    elif args.mode == "sam2_ft":
        run_sam2_inference(args.source, use_finetuned=True)


if __name__ == "__main__":
    main()
