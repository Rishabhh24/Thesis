"""
============================================================
 config.py - Global Configuration
 AI Construction Site Safety System
============================================================
"""

import os
from datetime import datetime

# ─── PATHS ──────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
SAMPLE_DIR = os.path.join(DATA_DIR, "sample_images")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# Create directories if they don't exist
for d in [MODEL_DIR, REPORT_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── IMAGE SETTINGS ─────────────────────────────────────────
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
IMG_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 3)
BATCH_SIZE = 32

# ─── MODEL SETTINGS ─────────────────────────────────────────
LEARNING_RATE = 0.001
FINE_TUNE_LR = 0.0001
EPOCHS = 30
FINE_TUNE_EPOCHS = 15
FINE_TUNE_AT_LAYER = 100  # Unfreeze layers from this index onward
DROPOUT_RATE = 0.3
PATIENCE = 5             # Early stopping patience

# ─── DETECTION MODELS ───────────────────────────────────────
# Each model is a binary classifier using MobileNetV2 transfer learning
MODELS = {
    "hardhat": {
        "name": "Hard Hat Detection",
        "classes": ["hardhat", "no_hardhat"],
        "labels": ["Hard Hat ✓", "No Hard Hat ✗"],
        "train_dir": os.path.join(TRAIN_DIR),
        "val_dir": os.path.join(VAL_DIR),
        "save_path": os.path.join(MODEL_DIR, "hardhat_model.keras"),
        "severity": "HIGH",
    },
    "vest": {
        "name": "Safety Vest Detection",
        "classes": ["vest", "no_vest"],
        "labels": ["Vest ✓", "No Vest ✗"],
        "train_dir": os.path.join(TRAIN_DIR),
        "val_dir": os.path.join(VAL_DIR),
        "save_path": os.path.join(MODEL_DIR, "vest_model.keras"),
        "severity": "HIGH",
    },
    "fall_risk": {
        "name": "Fall Risk Detection",
        "classes": ["safe", "fall_risk"],
        "labels": ["Safe", "Fall Risk ⚠"],
        "train_dir": os.path.join(TRAIN_DIR),
        "val_dir": os.path.join(VAL_DIR),
        "save_path": os.path.join(MODEL_DIR, "fall_risk_model.keras"),
        "severity": "CRITICAL",
    },
    "machinery": {
        "name": "Machinery Detection",
        "classes": ["no_machinery", "machinery"],
        "labels": ["No Machinery", "Machinery Present"],
        "train_dir": os.path.join(TRAIN_DIR),
        "val_dir": os.path.join(VAL_DIR),
        "save_path": os.path.join(MODEL_DIR, "machinery_model.keras"),
        "severity": "MEDIUM",
    },
}

# ─── DETECTION THRESHOLDS ───────────────────────────────────
CONFIDENCE_THRESHOLD = 0.6        # Minimum confidence to flag
ALERT_THRESHOLD = 0.85            # High-confidence alert trigger
FRAME_SKIP = 5                    # Process every Nth frame in video

# ─── SEVERITY LEVELS ────────────────────────────────────────
SEVERITY_LEVELS = {
    "LOW":      {"color": (0, 200, 0),   "priority": 1},
    "MEDIUM":   {"color": (0, 165, 255), "priority": 2},
    "HIGH":     {"color": (0, 100, 255), "priority": 3},
    "CRITICAL": {"color": (0, 0, 255),   "priority": 4},
}

# ─── CONSTRUCTION SITE ZONES ────────────────────────────────
ZONES = [
    "Zone A - Excavation",
    "Zone B - Scaffolding",
    "Zone C - Crane Area",
    "Zone D - Material Storage",
    "Zone E - Welding Bay",
]

# ─── REPORT SETTINGS ────────────────────────────────────────
SITE_NAME = "Metro Heights Construction Project"
SITE_ADDRESS = "1200 Industrial Blvd, Los Angeles, CA 90015"
PROJECT_MANAGER = "Eng. Sarah Mitchell"
SAFETY_OFFICER = "James O'Connor"
COMPANY_NAME = "SafeBuild Engineering Corp."
SHIFT_START = "07:00"
SHIFT_END = "17:00"

# ─── DATA AUGMENTATION ──────────────────────────────────────
AUGMENTATION = {
    "rotation_range": 20,
    "width_shift_range": 0.2,
    "height_shift_range": 0.2,
    "shear_range": 0.15,
    "zoom_range": 0.2,
    "horizontal_flip": True,
    "brightness_range": [0.8, 1.2],
    "fill_mode": "nearest",
}
