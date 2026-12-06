"""
============================================================
 main.py - Full Pipeline Entry Point
 AI Construction Site Safety System
============================================================

Architecture:
  PRIMARY:  YOLOv8 (single-pass detection + localization)
  FALLBACK: MobileNetV2 Transfer Learning (classification)
  DRONE:    Aerial zone monitoring + PPE detection
  REPORT:   Automated PDF shift report generation

Usage:
  python main.py --demo                                       # Full demo
  python main.py --source 0 --report                          # Webcam + report
  python main.py --source video.mp4 --engine yolo --report    # YOLOv8
  python main.py --source 0 --drone rtsp://ip:port --report   # Ground + Drone
  python main.py --source 0 --engine mobilenet --report       # Force MobileNetV2
  python main.py --image-folder ./photos/ --report            # Batch images
"""

import os
import argparse
import time
from datetime import datetime

import config
from utils.incident_logger import IncidentLogger


def print_banner():
    banner = """
    ╔══════════════════════════════════════════════════════════╗
    ║                                                          ║
    ║        AI CONSTRUCTION SITE SAFETY SYSTEM                ║
    ║        ─────────────────────────────────────              ║
    ║                                                          ║
    ║   Primary Engine : YOLOv8 (Object Detection)             ║
    ║   Backup Engine  : MobileNetV2 (Transfer Learning)       ║
    ║   Hazard Detection : PPE, Fall Risk, Machinery, Zones    ║
    ║   Aerial Module  : Drone RTSP/UDP Live Stream            ║
    ║   Report Engine  : Automated PDF Shift Reports           ║
    ║                                                          ║
    ╚══════════════════════════════════════════════════════════╝
    """
    print(banner)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Site: {config.SITE_NAME}")
    print(f"  Shift: {config.SHIFT_START} — {config.SHIFT_END}")
    print()


def run_image_mode(folder_path, zone, logger, engine):
    """Process a folder of images."""
    from predict import SafetyPredictor
    print(f"\n  MODE: Image Batch [{engine.upper()}]")
    predictor = SafetyPredictor(engine=engine)
    predictor.logger = logger
    return predictor.predict_folder(folder_path, zone=zone)


def run_video_mode(source, zone, logger, engine, drone_url=None, display=True, save=None):
    """Run real-time detection on video/webcam with optional drone."""
    from detect_realtime import RealtimeDetector
    print(f"\n  MODE: Real-Time Video [{engine.upper()}]")
    print(f"  Source: {source}")

    detector = RealtimeDetector(engine=engine)
    detector.logger = logger

    # Drone in parallel
    if drone_url:
        from drone_detector import DroneDetectionSystem
        import threading
        print(f"  Drone: {drone_url}")
        drone = DroneDetectionSystem(stream_url=drone_url, logger=logger)
        threading.Thread(target=drone.start, kwargs={"display": display}, daemon=True).start()

    detector.run(source=source, zone=zone, display=display, save_output=save)


def run_demo_mode():
    """Full demo with sample data + PDF report."""
    from generate_report import ShiftReportGenerator, generate_demo_data

    print(f"\n  MODE: Demo (Sample Data)")
    summary = generate_demo_data()

    print(f"\n  Demo data:")
    print(f"    Total detections: {summary['total_detections']}")
    print(f"    Hazards:          {summary['total_hazards']}")
    print(f"    Compliance:       {summary['compliance_rate']:.1%}")
    print(f"    Drone detections: {summary['drone_detections']}")
    print(f"    Critical alerts:  {len(summary['critical_incidents'])}")

    generator = ShiftReportGenerator()
    report_path = generator.generate(summary=summary)

    print(f"\n{'='*60}")
    print(f"  DEMO COMPLETE — Report: {report_path}")
    print(f"{'='*60}")
    return report_path


def main():
    parser = argparse.ArgumentParser(
        description="AI Construction Site Safety System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --demo
  python main.py --source 0 --report
  python main.py --source site.mp4 --engine yolo --report
  python main.py --source 0 --drone rtsp://ip:port --report
  python main.py --source 0 --engine mobilenet --report
  python main.py --image-folder ./photos/ --report
        """,
    )
    parser.add_argument("--source", type=str, help="Video source: 0, file, or RTSP URL")
    parser.add_argument("--drone", type=str, default=None, help="Drone RTSP/UDP URL")
    parser.add_argument("--image-folder", type=str, help="Folder of images")
    parser.add_argument("--zone", type=str, default="Unknown", help="Zone name")
    parser.add_argument("--engine", type=str, default="yolo", choices=["yolo", "mobilenet"],
                        help="Detection engine (default: yolo)")
    parser.add_argument("--report", action="store_true", help="Generate PDF report")
    parser.add_argument("--report-output", type=str, default=None, help="Report output path")
    parser.add_argument("--demo", action="store_true", help="Run demo")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--save-video", type=str, default=None)
    args = parser.parse_args()

    print_banner()
    logger = IncidentLogger()

    if args.demo:
        run_demo_mode()
        return

    if args.image_folder:
        run_image_mode(args.image_folder, args.zone, logger, args.engine)

    elif args.source:
        source = int(args.source) if args.source.isdigit() else args.source
        run_video_mode(
            source=source, zone=args.zone, logger=logger,
            engine=args.engine, drone_url=args.drone,
            display=not args.no_display, save=args.save_video,
        )
    else:
        print("  No input. Use --source, --image-folder, or --demo")
        print("  Run: python main.py --help")
        return

    if args.report:
        from generate_report import ShiftReportGenerator
        summary = logger.get_summary()
        generator = ShiftReportGenerator()
        report = generator.generate(summary=summary, output_path=args.report_output)
        print(f"\n  ✓ Report: {report}")

    print(f"\n  Ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Incidents: {len(logger.incidents)}")


if __name__ == "__main__":
    main()
