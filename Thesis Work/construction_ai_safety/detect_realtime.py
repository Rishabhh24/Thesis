"""
============================================================
 detect_realtime.py - Real-Time Video Detection
 AI Construction Site Safety System
============================================================

Detection Strategy:
  PRIMARY:  YOLOv8 (single-pass object detection)
  FALLBACK: MobileNetV2 (if YOLO not available / not trained)

Usage:
  python detect_realtime.py --source 0                        # Webcam
  python detect_realtime.py --source video.mp4                # Video file
  python detect_realtime.py --source 0 --drone rtsp://...     # Ground + Drone
  python detect_realtime.py --source 0 --engine mobilenet     # Force MobileNetV2
"""

import os
import argparse
import cv2
import numpy as np
import time
from datetime import datetime

import config
from utils.incident_logger import IncidentLogger


class RealtimeDetector:
    """
    Real-time safety detection from ground-level cameras.
    Uses YOLOv8 as primary engine, MobileNetV2 as fallback.
    """

    def __init__(self, engine="yolo", model_keys=None):
        self.logger = IncidentLogger()
        self.engine = engine
        self.detector = None
        self.models = {}
        self.preprocessor = None

        if engine == "yolo":
            self._init_yolo()
        else:
            self._init_mobilenet(model_keys)

    def _init_yolo(self):
        try:
            from yolo_detector import YOLODetector
            self.detector = YOLODetector()
            self.engine = "yolo"
            print(f"  ✓ Engine: YOLOv8")
        except (ImportError, Exception) as e:
            print(f"  ⚠ YOLOv8 not available ({e}). Falling back to MobileNetV2...")
            self._init_mobilenet()

    def _init_mobilenet(self, model_keys=None):
        try:
            from models.base_model import SafetyCNN
            from utils.preprocessing import ImagePreprocessor

            self.preprocessor = ImagePreprocessor()
            keys = model_keys or list(config.MODELS.keys())
            for key in keys:
                try:
                    cnn = SafetyCNN(key)
                    cnn.load()
                    self.models[key] = cnn
                except FileNotFoundError:
                    pass
            self.engine = "mobilenet"
            print(f"  ✓ Engine: MobileNetV2 ({len(self.models)} models)")
        except ImportError:
            print("  ✗ Neither YOLOv8 nor TensorFlow available!")
            self.engine = None

    def process_frame(self, frame, zone="Unknown", frame_num=0):
        if self.engine == "yolo":
            return self._process_yolo(frame, zone, frame_num)
        elif self.engine == "mobilenet":
            return self._process_mobilenet(frame, zone, frame_num)
        return frame, []

    def _process_yolo(self, frame, zone, frame_num):
        detections = self.detector.detect(frame)
        annotated = self.detector.annotate_frame(frame, detections)
        for det in detections:
            if det["is_hazard"] and det["confidence"] >= config.CONFIDENCE_THRESHOLD:
                self.logger.log_incident(det, zone=zone, frame_num=frame_num, source="ground")
        self._draw_status_bar(annotated, detections, frame_num)
        return annotated, detections

    def _process_mobilenet(self, frame, zone, frame_num):
        detections = []
        crops = self.preprocessor.extract_person_crops(frame)
        for crop_img, bbox in crops:
            for key, model in self.models.items():
                prediction = model.predict(crop_img)
                prediction["bbox"] = bbox
                if prediction["is_hazard"] and prediction["confidence"] >= config.CONFIDENCE_THRESHOLD:
                    detections.append(prediction)
                    self.logger.log_incident(prediction, zone=zone, frame_num=frame_num, source="ground")
        annotated = self.preprocessor.add_detection_overlay(frame, detections)
        self._draw_status_bar(annotated, detections, frame_num)
        return annotated, detections

    def _draw_status_bar(self, frame, detections, frame_num):
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 40), (w, h), (30, 30, 30), -1)
        n_hazards = sum(1 for d in detections if d.get("is_hazard", False))
        color = (0, 0, 255) if n_hazards > 0 else (0, 200, 0)
        tag = "YOLOv8" if self.engine == "yolo" else "MobileNetV2"
        cv2.putText(frame, f"[{tag}] Frame: {frame_num} | Hazards: {n_hazards}",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    def run(self, source, zone="Unknown", display=True, save_output=None):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"  ✗ Cannot open: {source}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"  ✓ Source: {w}x{h} @ {fps:.0f} FPS | Press 'q' to stop\n")

        writer = None
        if save_output:
            writer = cv2.VideoWriter(save_output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        frame_num = 0
        t0 = time.time()
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_num += 1
                if frame_num % config.FRAME_SKIP != 0:
                    continue
                annotated, _ = self.process_frame(frame, zone, frame_num)
                if writer:
                    writer.write(annotated)
                if display:
                    cv2.imshow("Construction Safety AI", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        except KeyboardInterrupt:
            pass
        finally:
            elapsed = time.time() - t0
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            print(f"\n  ■ Stopped | {frame_num // config.FRAME_SKIP} frames | {elapsed:.1f}s | {len(self.logger.incidents)} incidents")


def main():
    parser = argparse.ArgumentParser(description="Real-Time Safety Detection")
    parser.add_argument("--source", type=str, default="0")
    parser.add_argument("--drone", type=str, default=None)
    parser.add_argument("--zone", type=str, default="Unknown")
    parser.add_argument("--engine", type=str, default="yolo", choices=["yolo", "mobilenet"])
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--save", type=str, default=None)
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    print("\n" + "=" * 60)
    print("  REAL-TIME SAFETY DETECTION")
    print("=" * 60)

    detector = RealtimeDetector(engine=args.engine)

    if args.drone:
        from drone_detector import DroneDetectionSystem
        import threading
        drone = DroneDetectionSystem(stream_url=args.drone, logger=detector.logger)
        threading.Thread(target=drone.start, kwargs={"display": not args.no_display}, daemon=True).start()

    detector.run(source=source, zone=args.zone, display=not args.no_display, save_output=args.save)


if __name__ == "__main__":
    main()
