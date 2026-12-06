"""
detect_realtime.py - Real-time construction safety detection
Uses YOLOv8 with smart deduplication, evidence capture, and smooth display
"""


import cv2
import os
import argparse
import time
from datetime import datetime
from collections import defaultdict
from ultralytics import YOLO
import config
from utils.incident_logger import IncidentLogger

# ─── PARSE ARGUMENTS ────────────────────────────────────────
parser = argparse.ArgumentParser(description="Real-time construction safety detection")
parser.add_argument("--source", default="0", help="Camera index (0=webcam) or video path")
parser.add_argument("--zone", default="Zone A - Excavation", help="Which zone this camera monitors")
parser.add_argument("--conf", type=float, default=0.75, help="Confidence threshold")
parser.add_argument("--no-display", action="store_true", help="Disable display window")
parser.add_argument("--no-evidence", action="store_true", help="Disable evidence capture")
args = parser.parse_args()

# ─── LOAD MODEL ─────────────────────────────────────────────
print(f"Loading YOLOv8 model from {config.YOLO_MODEL_PATH}...")
model = YOLO(config.YOLO_MODEL_PATH)
print(f"Model loaded. Classes: {config.DETECTION_CLASSES}")

# ─── LOAD INCIDENT LOGGER ───────────────────────────────────
logger = IncidentLogger()

# ─── SETUP EVIDENCE FOLDER ──────────────────────────────────
today = datetime.now().strftime("%Y-%m-%d")
EVIDENCE_DIR = os.path.join(config.BASE_DIR, "evidence", today)
os.makedirs(EVIDENCE_DIR, exist_ok=True)
print(f"Evidence will be saved to: {EVIDENCE_DIR}")

# ─── DEDUPLICATION SETTINGS ─────────────────────────────────
COOLDOWN_SECONDS = 10
last_logged = defaultdict(float)

# ─── OPEN VIDEO SOURCE ──────────────────────────────────────
source = int(args.source) if args.source.isdigit() else args.source
cap = cv2.VideoCapture(source)

if not cap.isOpened():
    print(f"ERROR: Could not open source {args.source}")
    exit(1)

print(f"\n{'='*60}")
print(f"REAL-TIME SAFETY MONITORING ACTIVE")
print(f"Zone: {args.zone}")
print(f"Confidence threshold: {args.conf}")
print(f"Evidence capture: {'OFF' if args.no_evidence else 'ON'}")
print(f"Press 'q' to quit and generate report")
print(f"{'='*60}\n")

frame_count = 0
hazards_this_session = 0
evidence_count = 0
last_annotated = None

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video or camera disconnected.")
            break

        frame_count += 1

        # Skip frames to reduce load — but keep showing last annotated frame
        if frame_count % config.FRAME_SKIP != 0:
            if not args.no_display:
                display_frame = last_annotated if last_annotated is not None else frame
                cv2.imshow("Safety Monitor - Press Q to quit", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            continue

        # Run YOLOv8 detection
        results = model.predict(frame, conf=args.conf, verbose=False)

        # Draw bounding boxes
        annotated = results[0].plot()
        last_annotated = annotated  # Remember this frame for skipped frames
        now = time.time()

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = config.DETECTION_CLASSES[cls_id]

            # Only alert on hazards
            if class_name in config.HAZARD_CLASSES:
                # Deduplicate
                if now - last_logged[class_name] > COOLDOWN_SECONDS:
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    timestamp_file = datetime.now().strftime("%H%M%S")
                    severity = config.CLASS_SEVERITY.get(class_name, "MEDIUM")

                    # ── SAVE EVIDENCE IMAGE ──────────────────────────
                    evidence_path = None
                    evidence_filename = None
                    if not args.no_evidence:
                        safe_class = class_name.replace("-", "_").replace(" ", "_")
                        evidence_filename = f"{timestamp_file}_{safe_class}_{conf:.2f}.jpg"
                        evidence_path = os.path.join(EVIDENCE_DIR, evidence_filename)

                        evidence_img = annotated.copy()
                        cv2.putText(evidence_img,
                                    f"VIOLATION: {class_name}",
                                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8, (0, 0, 255), 2)
                        cv2.putText(evidence_img,
                                    f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (255, 255, 255), 2)
                        cv2.putText(evidence_img,
                                    f"Zone: {args.zone}",
                                    (10, 85), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (255, 255, 255), 2)
                        cv2.putText(evidence_img,
                                    f"Confidence: {conf:.2%}",
                                    (10, 110), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (255, 255, 255), 2)

                        cv2.imwrite(evidence_path, evidence_img)
                        evidence_count += 1

                    # ── LOG TO TERMINAL ──────────────────────────────
                    evidence_note = f" [Evidence: {evidence_filename}]" if evidence_filename else ""
                    print(f"[{timestamp}] [{severity}] {class_name} detected "
                          f"(conf: {conf:.2f}) in {args.zone}{evidence_note}")

                    # ── LOG TO INCIDENT JSON (using correct logger API) ──
                    detection_dict = {
                        "model": "yolov8",
                        "class": class_name,
                        "label": class_name,
                        "confidence": conf,
                        "severity": severity,
                        "is_hazard": True,
                    }
                    try:
                        logger.log_incident(
                            detection=detection_dict,
                            zone=args.zone,
                            image_path=evidence_path,
                            source="ground",
                        )
                    except Exception as e:
                        print(f"  [warn] Could not log to JSON: {e}")

                    last_logged[class_name] = now
                    hazards_this_session += 1

        # Display live window
        if not args.no_display:
            cv2.putText(annotated, f"Zone: {args.zone}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(annotated, f"Hazards: {hazards_this_session}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            cv2.putText(annotated, f"Evidence captured: {evidence_count}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Safety Monitor - Press Q to quit", annotated)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

except KeyboardInterrupt:
    print("\nInterrupted by user.")

finally:
    cap.release()
    cv2.destroyAllWindows()

    print(f"\n{'='*60}")
    print(f"SESSION ENDED")
    print(f"Total frames processed: {frame_count}")
    print(f"Unique hazards logged: {hazards_this_session}")
    print(f"Evidence images captured: {evidence_count}")
    if evidence_count > 0:
        print(f"Evidence folder: {EVIDENCE_DIR}")
    print(f"{'='*60}\n")

    if hazards_this_session > 0:
        print("Generate shift report now? (y/n): ", end="")
        choice = input().strip().lower()
        if choice == "y":
            print("Generating report...")
            try:
                from generate_report import ShiftReportGenerator
                gen = ShiftReportGenerator()
                report_path = gen.generate()
                print(f"Report saved to: {report_path}")
            except Exception as e:
                print(f"Error generating report: {e}")