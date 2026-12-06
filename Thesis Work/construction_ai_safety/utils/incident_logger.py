"""
============================================================
 incident_logger.py - Incident Logging System
 AI Construction Site Safety System
============================================================

Logs all AI detections throughout the shift for later
report generation. Stores incidents as structured JSON.
"""

import os
import json
import csv
from datetime import datetime, date
from collections import defaultdict
import config


class IncidentLogger:
    """
    Logs safety incidents detected by the AI models.
    Data is stored as JSON lines for the shift report generator.
    """

    def __init__(self, log_dir=config.LOG_DIR):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.today = date.today().isoformat()
        self.log_file = os.path.join(log_dir, f"incidents_{self.today}.jsonl")
        self.summary_file = os.path.join(log_dir, f"summary_{self.today}.json")
        self.incidents = []
        self._load_existing()

    def _load_existing(self):
        """Load any existing incidents from today's log."""
        if os.path.exists(self.log_file):
            with open(self.log_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.incidents.append(json.loads(line))
            print(f"  Loaded {len(self.incidents)} existing incidents for {self.today}")

    def log_incident(self, detection, zone="Unknown", frame_num=None,
                     image_path=None, source="ground"):
        """
        Log a single detection incident.

        Args:
            detection: Dict from model.predict()
            zone: Construction zone where detection occurred
            frame_num: Video frame number (if from video)
            image_path: Path to the source image
            source: 'ground' for standard cameras, 'drone' for aerial
        """
        incident = {
            "id": f"INC-{len(self.incidents) + 1:04d}",
            "timestamp": datetime.now().isoformat(),
            "date": self.today,
            "source": source,
            "model": detection["model"],
            "hazard_type": detection["class"],
            "label": detection["label"],
            "confidence": round(detection["confidence"], 4),
            "severity": detection["severity"],
            "is_hazard": detection["is_hazard"],
            "zone": zone,
            "frame_number": frame_num,
            "image_path": image_path,
            "status": "OPEN",
            "action_taken": self._auto_action(detection),
        }

        self.incidents.append(incident)

        # Append to log file
        with open(self.log_file, "a") as f:
            f.write(json.dumps(incident) + "\n")

        # Print alert for high-severity hazards
        if detection["is_hazard"] and detection["confidence"] >= config.ALERT_THRESHOLD:
            self._print_alert(incident)

        return incident

    def _auto_action(self, detection):
        """Determine automated action based on detection type."""
        actions = {
            "no_hardhat": "Alert sent to zone supervisor — PPE violation",
            "no_vest": "Alert sent to zone supervisor — PPE violation",
            "fall_risk": "EMERGENCY: Zone lockdown initiated, safety officer dispatched",
            "machinery": "Logged: Heavy machinery presence recorded",
            "hardhat": "Compliant — no action required",
            "vest": "Compliant — no action required",
            "safe": "No risk detected — all clear",
            "no_machinery": "Area clear of machinery",
            "restricted_zone": "ALERT: Unauthorized zone entry from drone surveillance",
            "aerial_no_hardhat": "Drone PPE alert sent to ground supervisor",
        }
        return actions.get(detection["class"], "Logged for review")

    def _print_alert(self, incident):
        """Print a formatted alert to console."""
        sev = incident["severity"]
        src = "[DRONE]" if incident.get("source") == "drone" else "[CAM]"
        marker = "🔴" if sev == "CRITICAL" else "🟠" if sev == "HIGH" else "🟡"
        print(f"\n  {marker} ALERT {src} [{sev}] — {incident['label']}")
        print(f"     Zone: {incident['zone']} | Confidence: {incident['confidence']:.1%}")
        print(f"     Action: {incident['action_taken']}\n")

    def get_summary(self):
        """
        Generate a summary of all incidents for today.
        Used by the shift report generator.
        """
        hazards = [i for i in self.incidents if i["is_hazard"]]
        compliant = [i for i in self.incidents if not i["is_hazard"]]

        severity_counts = defaultdict(int)
        for inc in hazards:
            severity_counts[inc["severity"]] += 1

        hazard_type_counts = defaultdict(int)
        for inc in hazards:
            hazard_type_counts[inc["hazard_type"]] += 1

        zone_counts = defaultdict(int)
        for inc in hazards:
            zone_counts[inc["zone"]] += 1

        model_counts = defaultdict(lambda: {"hazards": 0, "compliant": 0, "total": 0})
        for inc in self.incidents:
            model_counts[inc["model"]]["total"] += 1
            if inc["is_hazard"]:
                model_counts[inc["model"]]["hazards"] += 1
            else:
                model_counts[inc["model"]]["compliant"] += 1

        hourly = defaultdict(int)
        for inc in hazards:
            hour = datetime.fromisoformat(inc["timestamp"]).hour
            hourly[hour] += 1

        avg_conf = (
            sum(i["confidence"] for i in hazards) / len(hazards)
            if hazards else 0.0
        )

        # Source breakdown
        ground_incidents = [i for i in hazards if i.get("source", "ground") == "ground"]
        drone_incidents = [i for i in hazards if i.get("source") == "drone"]

        summary = {
            "date": self.today,
            "total_detections": len(self.incidents),
            "total_hazards": len(hazards),
            "total_compliant": len(compliant),
            "compliance_rate": len(compliant) / max(len(self.incidents), 1),
            "severity_counts": dict(severity_counts),
            "hazard_type_counts": dict(hazard_type_counts),
            "zone_counts": dict(zone_counts),
            "model_stats": {k: dict(v) for k, v in model_counts.items()},
            "hourly_distribution": dict(hourly),
            "average_confidence": round(avg_conf, 4),
            "critical_incidents": [i for i in hazards if i["severity"] == "CRITICAL"],
            "high_incidents": [i for i in hazards if i["severity"] == "HIGH"],
            "ground_detections": len(ground_incidents),
            "drone_detections": len(drone_incidents),
            "all_incidents": self.incidents,
        }

        with open(self.summary_file, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        return summary

    def export_csv(self, output_path=None):
        """Export incidents to CSV."""
        if not output_path:
            output_path = os.path.join(self.log_dir, f"incidents_{self.today}.csv")
        if not self.incidents:
            print("  No incidents to export.")
            return
        keys = self.incidents[0].keys()
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.incidents)
        print(f"  ✓ Exported {len(self.incidents)} incidents to {output_path}")
        return output_path

    def get_incidents_for_report(self):
        """Get all incidents formatted for the PDF report."""
        return self.incidents

    def clear_today(self):
        """Clear today's incidents (use with caution)."""
        self.incidents = []
        if os.path.exists(self.log_file):
            os.remove(self.log_file)
        print(f"  Cleared incidents for {self.today}")
