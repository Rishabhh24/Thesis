"""
============================================================
 predict.py - Run Inference on Images
 AI Construction Site Safety System
============================================================

Usage:
  python predict.py --image path/to/image.jpg
  python predict.py --folder path/to/images/
  python predict.py --image img.jpg --engine mobilenet
"""

import os
import argparse
import cv2
import config
from utils.incident_logger import IncidentLogger


class SafetyPredictor:
    """Runs safety detection using YOLO (primary) or MobileNetV2 (fallback)."""

    def __init__(self, engine="yolo", model_keys=None):
        self.logger = IncidentLogger()
        self.engine = engine
        self.detector = None
        self.models = {}
        self.preprocessor = None

        if engine == "yolo":
            try:
                from yolo_detector import YOLODetector
                self.detector = YOLODetector()
                self.engine = "yolo"
            except (ImportError, Exception) as e:
                print(f"  ⚠ YOLOv8 unavailable ({e}), falling back to MobileNetV2...")
                self._init_mobilenet(model_keys)
        else:
            self._init_mobilenet(model_keys)

    def _init_mobilenet(self, model_keys=None):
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
        print(f"  ✓ MobileNetV2 ({len(self.models)} models)")

    def predict_image(self, image_path, zone="Unknown", log=True):
        if not os.path.exists(image_path):
            print(f"  ✗ Not found: {image_path}")
            return []

        if self.engine == "yolo":
            img = cv2.imread(image_path)
            results = self.detector.detect(img)
        else:
            from utils.data_loader import load_single_image
            image = load_single_image(image_path)
            results = []
            for key, model in self.models.items():
                pred = model.predict(image)
                pred["image_path"] = image_path
                results.append(pred)

        if log:
            for det in results:
                if det.get("is_hazard", False):
                    self.logger.log_incident(det, zone=zone, image_path=image_path, source="ground")
        return results

    def predict_folder(self, folder_path, zone="Unknown"):
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        images = sorted([f for f in os.listdir(folder_path) if f.lower().endswith(exts)])
        if not images:
            print(f"  ✗ No images in: {folder_path}")
            return {}

        print(f"  Processing {len(images)} images [{self.engine.upper()}]\n")
        all_results = {}
        for i, fname in enumerate(images):
            path = os.path.join(folder_path, fname)
            print(f"  [{i+1}/{len(images)}] {fname}")
            results = self.predict_image(path, zone=zone)
            all_results[fname] = results
            hazards = [r for r in results if r.get("is_hazard", False)]
            for h in hazards:
                print(f"    ⚠ {h['label']} ({h['confidence']:.1%}) [{h['severity']}]")
            if not hazards:
                print(f"    ✓ All clear")

        total_h = sum(1 for v in all_results.values() for r in v if r.get("is_hazard"))
        print(f"\n  Images: {len(images)} | Hazards: {total_h}")
        return all_results

    def annotate_image(self, image_path, output_path=None):
        img = cv2.imread(image_path)
        if img is None:
            return None
        if self.engine == "yolo":
            dets = self.detector.detect(img)
            annotated = self.detector.annotate_frame(img, dets)
        else:
            crops = self.preprocessor.extract_person_crops(img)
            dets = []
            for crop_img, bbox in crops:
                for key, model in self.models.items():
                    pred = model.predict(crop_img)
                    pred["bbox"] = bbox
                    dets.append(pred)
            annotated = self.preprocessor.add_detection_overlay(img, dets)

        if not output_path:
            base, ext = os.path.splitext(image_path)
            output_path = f"{base}_annotated{ext}"
        cv2.imwrite(output_path, annotated)
        print(f"  ✓ Saved: {output_path}")
        return output_path


def main():
    parser = argparse.ArgumentParser(description="Run Safety AI Predictions")
    parser.add_argument("--image", type=str)
    parser.add_argument("--folder", type=str)
    parser.add_argument("--zone", type=str, default="Unknown")
    parser.add_argument("--engine", type=str, default="yolo", choices=["yolo", "mobilenet"])
    parser.add_argument("--annotate", action="store_true")
    args = parser.parse_args()

    predictor = SafetyPredictor(engine=args.engine)
    if args.image:
        results = predictor.predict_image(args.image, zone=args.zone)
        print(f"\n  {'Label':<25} {'Conf':>6} {'Severity':<10} Hazard")
        print(f"  {'─'*55}")
        for r in results:
            mark = "⚠" if r.get("is_hazard") else "✓"
            print(f"  {r['label']:<25} {r['confidence']:>5.1%} {r['severity']:<10} {mark}")
        if args.annotate:
            predictor.annotate_image(args.image)
    elif args.folder:
        predictor.predict_folder(args.folder, zone=args.zone)
    else:
        print("  Use --image or --folder")


if __name__ == "__main__":
    main()
