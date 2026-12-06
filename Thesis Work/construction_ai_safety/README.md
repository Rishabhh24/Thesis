# 🏗️ AI-Powered Construction Site Safety System

## Thesis Project: Artificial Intelligence for Construction Site Safety

A comprehensive Python-based system using **YOLOv8** (primary) and **MobileNetV2 Transfer Learning**
(backup) for real-time construction site hazard detection, **drone aerial surveillance**, and
**automated PDF shift report generation**.

---

## Architecture

| Component | Technology | Role |
|-----------|-----------|------|
| **Primary Detection** | YOLOv8 (Ultralytics) | Single-pass object detection + localization |
| **Backup Detection** | MobileNetV2 (Transfer Learning) | Binary classification per hazard type |
| **Drone Surveillance** | RTSP/UDP + OpenCV + HOG | Aerial zone monitoring + PPE compliance |
| **Report Engine** | ReportLab | Automated PDF shift reports with charts |

### Why Two Engines?
- **YOLOv8** detects AND localizes all hazards in one pass — faster and more practical
- **MobileNetV2** serves as a backup and a comparison baseline for thesis evaluation
- You can benchmark both approaches in your thesis (accuracy, speed, mAP vs precision/recall)

---

## Features

### 🔍 Hazard Detection (8 Classes)
| Class | Description | Severity |
|-------|------------|----------|
| `hardhat` | Worker wearing hard hat | LOW (compliant) |
| `no_hardhat` | Worker without hard hat | HIGH |
| `vest` | Worker wearing safety vest | LOW (compliant) |
| `no_vest` | Worker without vest | HIGH |
| `fall_risk` | Worker near edge / at height | CRITICAL |
| `safe` | Worker in safe position | LOW |
| `machinery` | Heavy equipment present | MEDIUM |
| `person` | Generic worker detection | LOW |

### 🚁 Drone Aerial Surveillance
- Live RTSP/UDP stream ingestion
- Bird's-eye restricted zone monitoring
- Aerial PPE compliance (hard hat from above)

### 📄 Automated PDF Shift Report
- Executive summary with KPI cards
- Incident log table with severity coloring
- Charts: severity, zone, hourly, ground vs drone
- AI-generated recommendations
- Sign-off section

---

## Project Structure

```
construction_ai_safety/
├── README.md
├── requirements.txt
├── config.py                  # Global configuration
├── main.py                    # Full pipeline entry point
│
├── yolo_detector.py           # YOLOv8 detection engine (PRIMARY)
├── train_yolo.py              # Train YOLOv8 on custom data
├── train.py                   # Train MobileNetV2 models (BACKUP)
├── predict.py                 # Run inference (auto-selects engine)
├── detect_realtime.py         # Real-time video/webcam detection
├── drone_detector.py          # Drone RTSP stream + zone monitoring
├── generate_report.py         # PDF shift report generator
├── setup_dataset.py           # Dataset download & organization helper
│
├── models/
│   ├── base_model.py          # MobileNetV2 transfer learning CNN
│   └── detectors.py           # Per-hazard model wrappers
├── utils/
│   ├── data_loader.py         # Dataset loading & augmentation
│   ├── preprocessing.py       # Image preprocessing pipeline
│   ├── visualization.py       # Training plots & report charts
│   └── incident_logger.py     # Incident logging system
├── data/                      # Training images (you add these)
├── reports/                   # Generated PDF reports
└── configs/
    └── model_config.json      # Hyperparameters
```

---

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Prepare your dataset

**Option A — Use a public dataset (recommended):**
```bash
# Download from one of these (all free):
#   https://www.kaggle.com/datasets/niravnaik/safety-helmet-and-reflective-jacket
#   https://universe.roboflow.com/data-u4eek/helmetvest/dataset/7
#   https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset

# Then auto-organize into the right folder structure:
python setup_dataset.py --source /path/to/downloaded/dataset/

# Verify everything looks good:
python setup_dataset.py --check
```

**Option B — Quick test with dummy images (just to verify code runs):**
```bash
python setup_dataset.py --generate-dummy
```

**Option C — Manual:** Place images in `data/train/<class_name>/` and `data/val/<class_name>/`.

### 2. Train models

**YOLOv8 (Primary — recommended):**
```bash
python train_yolo.py --from-folders            # Convert + train
python train_yolo.py --epochs 50 --batch 16    # Custom settings
python train_yolo.py --model yolov8s.pt        # Larger model for better accuracy
```

**MobileNetV2 (Backup — for comparison):**
```bash
python train.py --model all        # Train all 4 binary classifiers
python train.py --model hardhat    # Train only hard hat model
```

### 3. Run detection on images
```bash
python predict.py --image path/to/image.jpg
python predict.py --folder path/to/images/
```

### 4. Real-time video detection
```bash
python detect_realtime.py --source 0           # Webcam
python detect_realtime.py --source video.mp4   # Video file
```

### 5. Generate shift report
```bash
python generate_report.py                          # Auto from today's logs
python generate_report.py --date 2026-03-19        # Specific date
```

### 6. Run full pipeline
```bash
python main.py --source video.mp4 --report
```
