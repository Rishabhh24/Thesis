"""
============================================================
 preprocessing.py - Image Preprocessing Pipeline
 AI Construction Site Safety System
============================================================

Handles all image preprocessing before feeding to the CNN:
  - Resizing to model input dimensions
  - Color space conversion (BGR→RGB)
  - Person/ROI detection using OpenCV
  - Frame extraction from video
"""

import cv2
import numpy as np
import config


class ImagePreprocessor:
    """Preprocessing pipeline for construction site images."""

    def __init__(self):
        self.target_size = config.IMG_SIZE
        # HOG person detector from OpenCV (no extra model needed)
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def preprocess(self, image, convert_color=True):
        """
        Standard preprocessing for a single image.

        Args:
            image: numpy array (BGR if from OpenCV)
            convert_color: whether to convert BGR→RGB

        Returns:
            Preprocessed image as numpy array (224, 224, 3)
        """
        if convert_color and len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        resized = cv2.resize(image, (self.target_size[1], self.target_size[0]))
        return resized.astype(np.float32)

    def detect_persons(self, frame):
        """
        Detect persons in a frame using HOG + SVM.

        Args:
            frame: BGR image (numpy array)

        Returns:
            List of bounding boxes [(x, y, w, h), ...]
        """
        boxes, weights = self.hog.detectMultiScale(
            frame,
            winStride=(8, 8),
            padding=(4, 4),
            scale=1.05,
        )
        # Filter by confidence
        results = []
        for box, weight in zip(boxes, weights):
            if weight > 0.5:
                results.append(tuple(box))
        return results

    def extract_person_crops(self, frame):
        """
        Detect persons and extract cropped regions.

        Args:
            frame: BGR image

        Returns:
            List of (crop_image, bounding_box) tuples
        """
        boxes = self.detect_persons(frame)
        crops = []
        for (x, y, w, h) in boxes:
            # Add padding around the detection
            pad = 20
            y1 = max(0, y - pad)
            y2 = min(frame.shape[0], y + h + pad)
            x1 = max(0, x - pad)
            x2 = min(frame.shape[1], x + w + pad)

            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                preprocessed = self.preprocess(crop)
                crops.append((preprocessed, (x1, y1, x2, y2)))
        return crops

    def extract_frames(self, video_path, skip=config.FRAME_SKIP):
        """
        Generator that yields frames from a video file.

        Args:
            video_path: Path to video file
            skip: Process every Nth frame

        Yields:
            (frame_number, frame) tuples
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"  Video: {video_path}")
        print(f"  FPS: {fps:.1f} | Total frames: {total} | Processing every {skip}th frame")

        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_num % skip == 0:
                yield frame_num, frame
            frame_num += 1

        cap.release()

    def add_detection_overlay(self, frame, detections):
        """
        Draw bounding boxes and labels on a frame.

        Args:
            frame: BGR image
            detections: List of detection dicts from model.predict()

        Returns:
            Annotated frame
        """
        annotated = frame.copy()

        for det in detections:
            if "bbox" in det:
                x1, y1, x2, y2 = det["bbox"]
                severity = det.get("severity", "LOW")
                color = config.SEVERITY_LEVELS[severity]["color"]
                thickness = 3 if severity in ("HIGH", "CRITICAL") else 2

                # Bounding box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

                # Label background
                label = f"{det['label']} ({det['confidence']:.0%})"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
                cv2.putText(
                    annotated, label, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                )

        # Timestamp
        from datetime import datetime
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(annotated, ts, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return annotated
