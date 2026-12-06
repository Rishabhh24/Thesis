"""
============================================================
 yolo_detector.py - YOLOv8 Object Detection Engine (PRIMARY)
 AI Construction Site Safety System
============================================================

Uses Ultralytics YOLOv8 for single-pass object detection:
  - Detects AND localizes hazards in one forward pass
  - Supports custom training on construction PPE classes
  - Real-time inference on video/webcam/drone streams
  - Exports to ONNX/TensorRT for edge deployment

Classes detected:
  0: hardhat        (worker wearing hard hat)
  1: no_hardhat     (worker without hard hat)
  2: vest           (worker wearing safety vest)
  3: no_vest        (worker without safety vest)
  4: fall_risk      (worker near edge / at height)
  5: safe           (worker in safe position)
  6: machinery      (heavy construction equipment)
  7: person         (generic person detection)
"""

import os
import sys
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("  ⚠ ultralytics not installed. Run: pip install ultralytics")


# ─── CLASS CONFIGURATION ─────────────────────────────────────────────────────

YOLO_CLASSES = {
    0: {"name": "hardhat",    "label": "Hard Hat ✓",         "severity": "LOW",      "is_hazard": False},
    1: {"name": "no_hardhat", "label": "No Hard Hat ✗",      "severity": "HIGH",     "is_hazard": True},
    2: {"name": "vest",       "label": "Vest ✓",             "severity": "LOW",      "is_hazard": False},
    3: {"name": "no_vest",    "label": "No Vest ✗",          "severity": "HIGH",     "is_hazard": True},
    4: {"name": "fall_risk",  "label": "Fall Risk ⚠",        "severity": "CRITICAL", "is_hazard": True},
    5: {"name": "safe",       "label": "Safe Position",      "severity": "LOW",      "is_hazard": False},
    6: {"name": "machinery",  "label": "Machinery Present",  "severity": "MEDIUM",   "is_hazard": False},
    7: {"name": "person",     "label": "Worker Detected",    "severity": "LOW",      "is_hazard": False},
}

# Mapping for YOLO dataset YAML class names
YOLO_CLASS_NAMES = [v["name"] for v in YOLO_CLASSES.values()]

# Colors for bounding boxes (BGR)
BOX_COLORS = {
    "LOW":      (0, 200, 0),      # Green
    "MEDIUM":   (0, 165, 255),    # Orange
    "HIGH":     (0, 80, 255),     # Red-orange
    "CRITICAL": (0, 0, 255),      # Red
}


class YOLODetector:
    """
    YOLOv8-based construction site safety detector.
    Primary detection engine for the project.
    """

    def __init__(self, model_path=None, confidence=None):
        """
        Args:
            model_path: Path to trained YOLOv8 .pt weights.
                        If None, uses default from config.
                        If weights don't exist, loads pretrained YOLOv8n.
            confidence: Minimum detection confidence (0-1)
        """
        if not YOLO_AVAILABLE:
            raise ImportError(
                "ultralytics package required. Install with: pip install ultralytics"
            )

        self.confidence = confidence or config.CONFIDENCE_THRESHOLD
        self.model_path = model_path or os.path.join(config.MODEL_DIR, "yolov8_safety.pt")
        self.model = None
        self.is_custom = False  # Whether using custom-trained weights

        self._load_model()

    def _load_model(self):
        """Load YOLOv8 model — custom weights if available, else pretrained."""
        if os.path.exists(self.model_path):
            print(f"  ✓ Loading custom YOLOv8 model: {self.model_path}")
            self.model = YOLO(self.model_path)
            self.is_custom = True
        else:
            print(f"  ⚠ Custom weights not found at: {self.model_path}")
            print(f"  → Loading pretrained YOLOv8n (COCO). Train your model first for best results.")
            self.model = YOLO("yolov8n.pt")
            self.is_custom = False

        print(f"  Model type: {'Custom-trained' if self.is_custom else 'Pretrained (COCO)'}")
        print(f"  Confidence threshold: {self.confidence}")

    def detect(self, image, conf=None):
        """
        Run YOLOv8 detection on a single image.

        Args:
            image: numpy array (BGR) or image file path
            conf: Override confidence threshold

        Returns:
            List of detection dicts:
              [{
                "class_id": int,
                "class": str,
                "label": str,
                "confidence": float,
                "severity": str,
                "is_hazard": bool,
                "bbox": (x1, y1, x2, y2),
                "bbox_norm": (x1, y1, x2, y2) normalized,
              }, ...]
        """
        threshold = conf or self.confidence
        results = self.model(image, conf=threshold, verbose=False)
        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf_score = float(boxes.conf[i].item())
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)

                # Map class info
                if self.is_custom and cls_id in YOLO_CLASSES:
                    cls_info = YOLO_CLASSES[cls_id]
                else:
                    # Pretrained COCO: class 0 = person
                    cls_name = self.model.names.get(cls_id, f"class_{cls_id}")
                    cls_info = {
                        "name": cls_name,
                        "label": cls_name.replace("_", " ").title(),
                        "severity": "LOW",
                        "is_hazard": False,
                    }

                detections.append({
                    "model": "yolov8",
                    "class_id": cls_id,
                    "class": cls_info["name"],
                    "label": cls_info["label"],
                    "confidence": conf_score,
                    "severity": cls_info["severity"],
                    "is_hazard": cls_info["is_hazard"],
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                })

        return detections

    def detect_video_frame(self, frame, zone="Unknown"):
        """
        Detect hazards in a video frame and return annotated frame + detections.

        Args:
            frame: BGR numpy array
            zone: Zone name for logging

        Returns:
            (annotated_frame, detections_list)
        """
        detections = self.detect(frame)
        annotated = self.annotate_frame(frame, detections)
        return annotated, detections

    def annotate_frame(self, frame, detections):
        """
        Draw bounding boxes and labels on a frame.

        Args:
            frame: BGR image
            detections: List of detection dicts

        Returns:
            Annotated frame copy
        """
        annotated = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            severity = det["severity"]
            color = BOX_COLORS.get(severity, (200, 200, 200))
            thickness = 3 if severity in ("HIGH", "CRITICAL") else 2

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Label with background
            label = f"{det['label']} {det['confidence']:.0%}"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
            )
            cv2.rectangle(
                annotated, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1
            )
            cv2.putText(
                annotated, label, (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
            )

            # Hazard flash indicator
            if det["is_hazard"] and det["confidence"] >= config.ALERT_THRESHOLD:
                cv2.rectangle(annotated, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 0, 255), 3)

        # Timestamp overlay
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(annotated, f"[YOLOv8] {ts}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return annotated

    def detect_batch(self, images, conf=None):
        """
        Run detection on a batch of images.

        Args:
            images: List of image paths or numpy arrays

        Returns:
            List of (image_id, detections_list) tuples
        """
        threshold = conf or self.confidence
        results = self.model(images, conf=threshold, verbose=False)
        batch_detections = []

        for idx, result in enumerate(results):
            detections = []
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                for i in range(len(boxes)):
                    cls_id = int(boxes.cls[i].item())
                    conf_score = float(boxes.conf[i].item())
                    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)

                    if self.is_custom and cls_id in YOLO_CLASSES:
                        cls_info = YOLO_CLASSES[cls_id]
                    else:
                        cls_name = self.model.names.get(cls_id, f"class_{cls_id}")
                        cls_info = {
                            "name": cls_name,
                            "label": cls_name.replace("_", " ").title(),
                            "severity": "LOW",
                            "is_hazard": False,
                        }

                    detections.append({
                        "model": "yolov8",
                        "class_id": cls_id,
                        "class": cls_info["name"],
                        "label": cls_info["label"],
                        "confidence": conf_score,
                        "severity": cls_info["severity"],
                        "is_hazard": cls_info["is_hazard"],
                        "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    })

            batch_detections.append((idx, detections))

        return batch_detections

    def get_model_info(self):
        """Return model metadata for reporting."""
        return {
            "architecture": "YOLOv8",
            "weights": self.model_path if self.is_custom else "yolov8n.pt (COCO pretrained)",
            "custom_trained": self.is_custom,
            "confidence_threshold": self.confidence,
            "num_classes": len(YOLO_CLASSES) if self.is_custom else len(self.model.names),
            "class_names": YOLO_CLASS_NAMES if self.is_custom else list(self.model.names.values()),
        }


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLOv8 Safety Detector — Quick Test")
    parser.add_argument("--image", type=str, help="Test on a single image")
    parser.add_argument("--video", type=str, help="Test on video file")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    args = parser.parse_args()

    detector = YOLODetector(confidence=args.conf)

    if args.image:
        img = cv2.imread(args.image)
        dets = detector.detect(img)
        print(f"\n  Detections: {len(dets)}")
        for d in dets:
            print(f"    {d['label']} — {d['confidence']:.1%} [{d['severity']}]")
        annotated = detector.annotate_frame(img, dets)
        cv2.imwrite("yolo_output.jpg", annotated)
        print(f"\n  ✓ Saved: yolo_output.jpg")

    elif args.video:
        cap = cv2.VideoCapture(args.video)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            annotated, dets = detector.detect_video_frame(frame)
            cv2.imshow("YOLOv8 Safety Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        print("  Use --image or --video. Example:")
        print("    python yolo_detector.py --image test.jpg")
