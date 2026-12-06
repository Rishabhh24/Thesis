"""
============================================================
 drone_detector.py - Drone / Aerial View Detection System
 AI Construction Site Safety System
============================================================

Capabilities:
  1. Live RTSP/UDP drone stream ingestion
  2. Bird's-eye zone monitoring (restricted area intrusion)
  3. Aerial PPE compliance (hard hat detection from above)
  4. Integration with ground-level detection pipeline

Architecture:
  - Uses the same MobileNetV2 transfer learning backbone
  - Additional preprocessing for top-down perspective
  - Zone boundary polygons for restricted area monitoring
  - Multi-threaded frame capture for low-latency streaming
"""

import os
import cv2
import numpy as np
import threading
import time
from datetime import datetime
from collections import deque

import config
from models.base_model import SafetyCNN
from utils.preprocessing import ImagePreprocessor
from utils.incident_logger import IncidentLogger


# ─── ZONE DEFINITIONS (polygon coordinates for bird's-eye view) ──────────────
# These define restricted/hazard zones on the construction site map.
# Coordinates are normalized [0, 1] relative to the drone frame dimensions.
# In production, calibrate these to your actual site layout.

DEFAULT_RESTRICTED_ZONES = {
    "Zone A - Excavation": {
        "polygon": np.array([[0.05, 0.05], [0.35, 0.05], [0.35, 0.40], [0.05, 0.40]]),
        "color": (0, 0, 255),       # Red in BGR
        "severity": "CRITICAL",
        "description": "Active excavation — hard hat + harness required",
    },
    "Zone C - Crane Area": {
        "polygon": np.array([[0.60, 0.05], [0.95, 0.05], [0.95, 0.45], [0.60, 0.45]]),
        "color": (0, 100, 255),      # Orange
        "severity": "HIGH",
        "description": "Crane swing radius — no unauthorized personnel",
    },
    "Zone E - Welding Bay": {
        "polygon": np.array([[0.40, 0.55], [0.70, 0.55], [0.70, 0.90], [0.40, 0.90]]),
        "color": (0, 165, 255),      # Yellow-orange
        "severity": "HIGH",
        "description": "Welding area — eye protection + fire watch required",
    },
}


class DroneStreamCapture:
    """
    Thread-safe RTSP/UDP drone stream capture.
    Runs in a background thread to keep the latest frame available
    without blocking the detection pipeline.
    """

    def __init__(self, stream_url, buffer_size=2):
        """
        Args:
            stream_url: RTSP/UDP URL (e.g., 'rtsp://192.168.1.100:8554/drone')
                        or path to video file for testing
            buffer_size: Number of frames to buffer
        """
        self.stream_url = stream_url
        self.buffer = deque(maxlen=buffer_size)
        self.running = False
        self.thread = None
        self.cap = None
        self.fps = 0
        self.frame_count = 0
        self.last_frame_time = None

    def start(self):
        """Start the background capture thread."""
        print(f"\n  ▶ Connecting to drone stream: {self.stream_url}")

        # OpenCV RTSP settings for low latency
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;udp"
        self.cap = cv2.VideoCapture(self.stream_url, cv2.CAP_FFMPEG)

        if not self.cap.isOpened():
            # Fallback: try without FFMPEG backend
            self.cap = cv2.VideoCapture(self.stream_url)

        if not self.cap.isOpened():
            raise ConnectionError(
                f"Cannot connect to drone stream: {self.stream_url}\n"
                f"  Ensure the drone is broadcasting on this URL.\n"
                f"  Common formats:\n"
                f"    RTSP: rtsp://<drone_ip>:8554/live\n"
                f"    UDP:  udp://@:<port>\n"
                f"    File: /path/to/drone_footage.mp4"
            )

        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"  ✓ Connected: {w}x{h} @ {self.fps:.0f} FPS")

        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _capture_loop(self):
        """Background loop that continuously grabs frames."""
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("  ⚠ Drone stream interrupted. Attempting reconnect...")
                time.sleep(2)
                self.cap.open(self.stream_url)
                continue

            self.buffer.append(frame)
            self.frame_count += 1
            self.last_frame_time = time.time()

    def read(self):
        """
        Get the latest frame (non-blocking).

        Returns:
            frame or None if no frame available
        """
        if self.buffer:
            return self.buffer[-1]
        return None

    def stop(self):
        """Stop capture and release resources."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=3)
        if self.cap:
            self.cap.release()
        print(f"  ■ Drone stream stopped. Total frames captured: {self.frame_count}")

    @property
    def is_alive(self):
        """Check if stream is still active."""
        if self.last_frame_time is None:
            return False
        return (time.time() - self.last_frame_time) < 5.0


class DroneZoneMonitor:
    """
    Bird's-eye zone monitoring system.
    Detects workers entering restricted zones from drone footage.
    """

    def __init__(self, restricted_zones=None, frame_shape=(1080, 1920)):
        """
        Args:
            restricted_zones: Dict of zone definitions (see DEFAULT_RESTRICTED_ZONES)
            frame_shape: (height, width) of the drone video frame
        """
        self.zones = restricted_zones or DEFAULT_RESTRICTED_ZONES
        self.frame_h, self.frame_w = frame_shape
        self.person_detector = cv2.HOGDescriptor()
        self.person_detector.setSVMDetector(
            cv2.HOGDescriptor_getDefaultPeopleDetector()
        )
        # Convert normalized polygons to pixel coordinates
        self._build_zone_masks()

    def _build_zone_masks(self):
        """Convert normalized zone polygons to pixel coordinates."""
        self.zone_polygons = {}
        for name, zone in self.zones.items():
            poly = zone["polygon"].copy()
            poly[:, 0] *= self.frame_w
            poly[:, 1] *= self.frame_h
            self.zone_polygons[name] = poly.astype(np.int32)

    def detect_zone_intrusions(self, frame):
        """
        Detect persons in restricted zones.

        Args:
            frame: BGR image from drone camera

        Returns:
            List of intrusion events:
              [{"zone", "severity", "person_bbox", "center_point"}, ...]
        """
        # Detect persons
        boxes, weights = self.person_detector.detectMultiScale(
            frame, winStride=(8, 8), padding=(4, 4), scale=1.05,
        )

        intrusions = []
        for (x, y, w, h), weight in zip(boxes, weights):
            if weight < 0.4:
                continue

            # Person center point
            cx, cy = x + w // 2, y + h // 2

            # Check if center is inside any restricted zone
            for zone_name, poly in self.zone_polygons.items():
                result = cv2.pointPolygonTest(poly, (float(cx), float(cy)), False)
                if result >= 0:  # Inside or on boundary
                    intrusions.append({
                        "zone": zone_name,
                        "severity": self.zones[zone_name]["severity"],
                        "description": self.zones[zone_name]["description"],
                        "person_bbox": (x, y, x + w, y + h),
                        "center_point": (cx, cy),
                        "confidence": float(weight),
                    })

        return intrusions

    def draw_zones(self, frame, intrusions=None):
        """
        Draw zone boundaries and intrusion alerts on the frame.

        Args:
            frame: BGR image
            intrusions: List of intrusion events (optional)

        Returns:
            Annotated frame
        """
        annotated = frame.copy()

        # Draw zone boundaries
        for name, poly in self.zone_polygons.items():
            color = self.zones[name]["color"]
            cv2.polylines(annotated, [poly], isClosed=True, color=color, thickness=2)

            # Zone label
            top_left = poly.min(axis=0)
            cv2.putText(
                annotated, name, (top_left[0] + 5, top_left[1] + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
            )

        # Highlight intrusions
        if intrusions:
            for event in intrusions:
                x1, y1, x2, y2 = event["person_bbox"]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
                label = f"INTRUSION: {event['zone']}"
                cv2.putText(
                    annotated, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2,
                )

        # Overlay timestamp and drone tag
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(annotated, f"[DRONE] {ts}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return annotated


class AerialPPEDetector:
    """
    Detects PPE compliance (hard hats) from a top-down drone perspective.
    Uses transfer learning model adapted for aerial viewpoint.
    """

    def __init__(self):
        self.hardhat_model = SafetyCNN(model_key="hardhat")
        self.preprocessor = ImagePreprocessor()
        self.loaded = False

    def load_model(self):
        """Load the trained hard hat model."""
        try:
            self.hardhat_model.load()
            self.loaded = True
            print("  ✓ Aerial PPE model loaded")
        except FileNotFoundError:
            print("  ⚠ Hard hat model not found. Train it first with: python train.py --model hardhat")
            self.loaded = False

    def detect_from_frame(self, frame):
        """
        Detect hard hat compliance from a drone frame.

        Strategy for aerial view:
          1. Detect persons in the frame (top-down silhouettes)
          2. Crop the HEAD region (top 30% of each bounding box)
          3. Run the hard hat classifier on each head crop

        Args:
            frame: BGR image from drone

        Returns:
            List of detection results per person
        """
        if not self.loaded:
            self.load_model()
            if not self.loaded:
                return []

        # Detect persons
        crops = self.preprocessor.extract_person_crops(frame)
        results = []

        for crop_img, (x1, y1, x2, y2) in crops:
            # For aerial view, focus on the top portion (head area)
            h = y2 - y1
            head_y2 = y1 + int(h * 0.35)  # Top 35% of bounding box
            head_crop = frame[y1:head_y2, x1:x2]

            if head_crop.size == 0:
                continue

            # Preprocess and predict
            processed = self.preprocessor.preprocess(head_crop)
            prediction = self.hardhat_model.predict(processed)
            prediction["bbox"] = (x1, y1, x2, y2)
            prediction["source"] = "drone"
            prediction["view"] = "aerial"
            results.append(prediction)

        return results


class DroneDetectionSystem:
    """
    Main drone detection system that combines:
      - Live RTSP/UDP stream capture
      - Zone intrusion monitoring
      - Aerial PPE compliance detection

    This is the primary class to instantiate for drone-based safety monitoring.
    """

    def __init__(self, stream_url, restricted_zones=None, logger=None):
        """
        Args:
            stream_url: RTSP/UDP URL or video file path
            restricted_zones: Dict of zone definitions (optional)
            logger: IncidentLogger instance (optional, creates one if not provided)
        """
        self.stream_url = stream_url
        self.capture = DroneStreamCapture(stream_url)
        self.zone_monitor = None  # Initialized after first frame
        self.ppe_detector = AerialPPEDetector()
        self.logger = logger or IncidentLogger()
        self.restricted_zones = restricted_zones
        self.frame_count = 0
        self.running = False

        # Detection intervals (don't run every model on every frame)
        self.zone_check_interval = 3     # Check zones every 3 frames
        self.ppe_check_interval = 10     # Check PPE every 10 frames

    def start(self, display=True, max_frames=None):
        """
        Start the drone detection pipeline.

        Args:
            display: Whether to show OpenCV window with annotations
            max_frames: Stop after N frames (None = run indefinitely)
        """
        print("\n" + "=" * 60)
        print("  DRONE DETECTION SYSTEM — STARTING")
        print("=" * 60)

        # Connect to drone stream
        self.capture.start()
        time.sleep(1)  # Wait for first frame

        # Get frame dimensions for zone setup
        first_frame = None
        for _ in range(30):
            first_frame = self.capture.read()
            if first_frame is not None:
                break
            time.sleep(0.1)

        if first_frame is None:
            print("  ✗ Could not read frames from drone stream.")
            self.capture.stop()
            return

        h, w = first_frame.shape[:2]
        self.zone_monitor = DroneZoneMonitor(
            restricted_zones=self.restricted_zones,
            frame_shape=(h, w),
        )
        self.ppe_detector.load_model()
        self.running = True

        print(f"  ✓ System ready. Frame size: {w}x{h}")
        print(f"  Zone check every {self.zone_check_interval} frames")
        print(f"  PPE check every {self.ppe_check_interval} frames")
        print(f"  Press 'q' to stop\n")

        try:
            while self.running:
                frame = self.capture.read()
                if frame is None:
                    time.sleep(0.01)
                    continue

                self.frame_count += 1
                annotated = frame.copy()
                detections = []

                # ── Zone Intrusion Check ──
                if self.frame_count % self.zone_check_interval == 0:
                    intrusions = self.zone_monitor.detect_zone_intrusions(frame)
                    annotated = self.zone_monitor.draw_zones(annotated, intrusions)

                    for event in intrusions:
                        det = {
                            "model": "zone_monitor",
                            "class": "restricted_zone",
                            "label": f"Zone Intrusion: {event['zone']}",
                            "confidence": event["confidence"],
                            "severity": event["severity"],
                            "is_hazard": True,
                        }
                        detections.append(det)
                        self.logger.log_incident(
                            det, zone=event["zone"],
                            frame_num=self.frame_count, source="drone",
                        )
                else:
                    annotated = self.zone_monitor.draw_zones(annotated)

                # ── Aerial PPE Check ──
                if self.frame_count % self.ppe_check_interval == 0:
                    ppe_results = self.ppe_detector.detect_from_frame(frame)
                    for result in ppe_results:
                        if result["is_hazard"]:
                            detections.append(result)
                            self.logger.log_incident(
                                result, zone="Aerial Scan",
                                frame_num=self.frame_count, source="drone",
                            )
                        # Draw PPE results on frame
                        if "bbox" in result:
                            x1, y1, x2, y2 = result["bbox"]
                            color = (0, 0, 255) if result["is_hazard"] else (0, 255, 0)
                            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                            lbl = f"{result['label']} {result['confidence']:.0%}"
                            cv2.putText(annotated, lbl, (x1, y1 - 5),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

                # ── Status overlay ──
                status = f"Frame: {self.frame_count} | Detections: {len(detections)}"
                cv2.putText(annotated, status, (10, annotated.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                # ── Display ──
                if display:
                    cv2.imshow("Drone Safety Monitor", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                # ── Max frame limit ──
                if max_frames and self.frame_count >= max_frames:
                    break

        except KeyboardInterrupt:
            print("\n  Interrupted by user.")
        finally:
            self.stop()

    def stop(self):
        """Stop the drone detection system."""
        self.running = False
        self.capture.stop()
        cv2.destroyAllWindows()
        print(f"\n  ■ Drone system stopped after {self.frame_count} frames.")
        print(f"    Total incidents logged: {len(self.logger.incidents)}")

    def get_summary(self):
        """Get incident summary for reporting."""
        return self.logger.get_summary()


# ─── CLI ENTRY POINT ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Drone Safety Detection System")
    parser.add_argument(
        "--stream", type=str, required=True,
        help="RTSP/UDP URL or video file path "
             "(e.g., rtsp://192.168.1.100:8554/live or drone_video.mp4)",
    )
    parser.add_argument("--no-display", action="store_true", help="Run headless")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames to process")
    args = parser.parse_args()

    system = DroneDetectionSystem(stream_url=args.stream)
    system.start(display=not args.no_display, max_frames=args.max_frames)
