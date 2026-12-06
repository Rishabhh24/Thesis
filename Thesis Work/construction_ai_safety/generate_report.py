"""
============================================================
 generate_report.py - Automated PDF Shift Report Generator
 AI Construction Site Safety System
============================================================

Generates a professional end-of-day shift report in PDF format
containing:
  - Executive summary
  - Incident log table
  - Severity breakdown with charts
  - Zone-by-zone analysis
  - Drone surveillance summary
  - Worker compliance statistics
  - AI model confidence analytics
  - Recommendations and corrective actions

Usage:
  python generate_report.py                        # Today's report
  python generate_report.py --date 2026-03-19      # Specific date
  python generate_report.py --demo                 # Demo with sample data
"""

import os
import argparse
import json
from datetime import datetime, date, timedelta
from collections import defaultdict

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, HRFlowable,
)
from reportlab.graphics.shapes import Drawing, Line
from reportlab.pdfgen import canvas as pdf_canvas

import config
from utils.incident_logger import IncidentLogger
from utils.visualization import plot_incident_charts


# ─── COLOR SCHEME ────────────────────────────────────────────────────────────
NAVY = colors.HexColor("#1B2A4A")
DARK_BLUE = colors.HexColor("#2C3E6B")
ACCENT_ORANGE = colors.HexColor("#E8721C")
LIGHT_GRAY = colors.HexColor("#F5F5F5")
MEDIUM_GRAY = colors.HexColor("#E0E0E0")
TEXT_DARK = colors.HexColor("#2C2C2C")
RED = colors.HexColor("#D32F2F")
GREEN = colors.HexColor("#388E3C")
AMBER = colors.HexColor("#F57F17")

SEVERITY_COLORS = {
    "LOW": colors.HexColor("#4CAF50"),
    "MEDIUM": colors.HexColor("#FF9800"),
    "HIGH": colors.HexColor("#F44336"),
    "CRITICAL": colors.HexColor("#9C27B0"),
}


class ShiftReportGenerator:
    """Generates professional PDF shift reports from incident data."""

    def __init__(self, report_date=None):
        """
        Args:
            report_date: Date string 'YYYY-MM-DD' or None for today
        """
        self.report_date = report_date or date.today().isoformat()
        self.styles = getSampleStyleSheet()
        self._create_custom_styles()

    def _create_custom_styles(self):
        """Define custom paragraph styles for the report."""
        self.styles.add(ParagraphStyle(
            name="ReportTitle",
            parent=self.styles["Title"],
            fontSize=22,
            textColor=NAVY,
            spaceAfter=6,
            alignment=TA_CENTER,
            fontName="Helvetica-Bold",
        ))
        self.styles.add(ParagraphStyle(
            name="ReportSubtitle",
            parent=self.styles["Normal"],
            fontSize=12,
            textColor=DARK_BLUE,
            spaceAfter=12,
            alignment=TA_CENTER,
            fontName="Helvetica",
        ))
        self.styles.add(ParagraphStyle(
            name="SectionHeader",
            parent=self.styles["Heading1"],
            fontSize=14,
            textColor=NAVY,
            spaceBefore=16,
            spaceAfter=8,
            fontName="Helvetica-Bold",
            borderPadding=(0, 0, 4, 0),
        ))
        self.styles.add(ParagraphStyle(
            name="SubSection",
            parent=self.styles["Heading2"],
            fontSize=11,
            textColor=DARK_BLUE,
            spaceBefore=10,
            spaceAfter=6,
            fontName="Helvetica-Bold",
        ))
        self.styles.add(ParagraphStyle(
            name="BodyText2",
            parent=self.styles["Normal"],
            fontSize=9,
            textColor=TEXT_DARK,
            spaceAfter=6,
            alignment=TA_JUSTIFY,
            fontName="Helvetica",
            leading=13,
        ))
        self.styles.add(ParagraphStyle(
            name="SmallGray",
            parent=self.styles["Normal"],
            fontSize=8,
            textColor=colors.HexColor("#888888"),
            fontName="Helvetica",
        ))
        self.styles.add(ParagraphStyle(
            name="KPI_Value",
            parent=self.styles["Normal"],
            fontSize=20,
            textColor=NAVY,
            alignment=TA_CENTER,
            fontName="Helvetica-Bold",
        ))
        self.styles.add(ParagraphStyle(
            name="KPI_Label",
            parent=self.styles["Normal"],
            fontSize=8,
            textColor=colors.HexColor("#666666"),
            alignment=TA_CENTER,
            fontName="Helvetica",
        ))

    def _header_footer(self, canvas, doc):
        """Draw header and footer on each page."""
        canvas.saveState()
        w, h = letter

        # Header bar
        canvas.setFillColor(NAVY)
        canvas.rect(0, h - 45, w, 45, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 10)
        canvas.drawString(20, h - 30, config.COMPANY_NAME)
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(w - 20, h - 25, f"SHIFT SAFETY REPORT")
        canvas.drawRightString(w - 20, h - 36, self.report_date)

        # Accent line
        canvas.setStrokeColor(ACCENT_ORANGE)
        canvas.setLineWidth(3)
        canvas.line(0, h - 46, w, h - 46)

        # Footer
        canvas.setStrokeColor(MEDIUM_GRAY)
        canvas.setLineWidth(0.5)
        canvas.line(40, 40, w - 40, 40)
        canvas.setFillColor(colors.HexColor("#999999"))
        canvas.setFont("Helvetica", 7)
        canvas.drawString(40, 28, f"Generated by AI Construction Safety System — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        canvas.drawRightString(w - 40, 28, f"Page {doc.page}")
        canvas.drawCentredString(w / 2, 28, "CONFIDENTIAL")

        canvas.restoreState()

    def _build_kpi_table(self, summary):
        """Build the KPI summary cards at the top of the report."""
        compliance = summary.get("compliance_rate", 0) * 100
        compliance_color = GREEN if compliance >= 85 else AMBER if compliance >= 70 else RED

        data = [[
            self._kpi_cell(str(summary.get("total_detections", 0)), "Total Detections"),
            self._kpi_cell(str(summary.get("total_hazards", 0)), "Hazards Found", RED),
            self._kpi_cell(f"{compliance:.0f}%", "Compliance Rate", compliance_color),
            self._kpi_cell(str(summary.get("drone_detections", 0)), "Drone Detections", ACCENT_ORANGE),
            self._kpi_cell(
                str(len(summary.get("critical_incidents", []))),
                "Critical Alerts", colors.HexColor("#9C27B0"),
            ),
        ]]

        col_w = (letter[0] - 80) / 5
        table = Table(data, colWidths=[col_w] * 5)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), LIGHT_GRAY),
            ("BOX", (0, 0), (-1, -1), 0.5, MEDIUM_GRAY),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, MEDIUM_GRAY),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        return table

    def _kpi_cell(self, value, label, value_color=NAVY):
        """Create a KPI card cell content."""
        return Paragraph(
            f'<font size="20" color="{value_color.hexval()}">{value}</font>'
            f'<br/><font size="8" color="#666666">{label}</font>',
            ParagraphStyle("kpi", alignment=TA_CENTER, leading=24)
        )

    def _build_incident_table(self, incidents):
        """Build the detailed incident log table."""
        header = ["ID", "Time", "Source", "Hazard", "Zone", "Severity", "Confidence", "Action"]
        data = [header]

        for inc in incidents:
            if not inc.get("is_hazard", False):
                continue
            ts = datetime.fromisoformat(inc["timestamp"]).strftime("%H:%M:%S")
            src = "Drone" if inc.get("source") == "drone" else "Camera"
            data.append([
                inc["id"],
                ts,
                src,
                Paragraph(f'<font size="7">{inc["label"]}</font>', self.styles["Normal"]),
                Paragraph(f'<font size="7">{inc["zone"]}</font>', self.styles["Normal"]),
                inc["severity"],
                f"{inc['confidence']:.0%}",
                Paragraph(f'<font size="6">{inc["action_taken"]}</font>', self.styles["Normal"]),
            ])

        if len(data) == 1:
            data.append(["—"] * 8)

        col_widths = [45, 48, 40, 80, 75, 50, 50, 130]
        table = Table(data, colWidths=col_widths, repeatRows=1)

        # Style
        style_commands = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 7),
            ("FONTSIZE", (0, 1), (-1, -1), 7),
            ("ALIGN", (0, 0), (-1, 0), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("INNERGRID", (0, 0), (-1, -1), 0.25, MEDIUM_GRAY),
            ("BOX", (0, 0), (-1, -1), 0.5, NAVY),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
        ]

        # Color severity cells
        for i, row in enumerate(data[1:], start=1):
            sev = row[5] if isinstance(row[5], str) else ""
            if sev in SEVERITY_COLORS:
                style_commands.append(("TEXTCOLOR", (5, i), (5, i), SEVERITY_COLORS[sev]))
                style_commands.append(("FONTNAME", (5, i), (5, i), "Helvetica-Bold"))

        table.setStyle(TableStyle(style_commands))
        return table

    def _build_zone_table(self, summary):
        """Build zone-by-zone analysis table."""
        zone_counts = summary.get("zone_counts", {})
        header = ["Zone", "Incidents", "Highest Severity", "Status"]
        data = [header]

        all_incidents = summary.get("all_incidents", [])
        for zone in config.ZONES:
            count = zone_counts.get(zone, 0)
            # Find highest severity in this zone
            zone_incs = [i for i in all_incidents if i["zone"] == zone and i["is_hazard"]]
            if zone_incs:
                max_sev = max(zone_incs, key=lambda x: config.SEVERITY_LEVELS.get(x["severity"], {}).get("priority", 0))
                highest = max_sev["severity"]
            else:
                highest = "—"

            status = "REQUIRES ATTENTION" if count > 3 else "MONITORED" if count > 0 else "CLEAR"
            data.append([zone, str(count), highest, status])

        table = Table(data, colWidths=[150, 70, 100, 120])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), DARK_BLUE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("INNERGRID", (0, 0), (-1, -1), 0.25, MEDIUM_GRAY),
            ("BOX", (0, 0), (-1, -1), 0.5, DARK_BLUE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return table

    def _build_model_performance_table(self, summary):
        """Build AI model performance summary table."""
        model_stats = summary.get("model_stats", {})
        header = ["AI Model", "Total Scans", "Hazards", "Compliant", "Detection Rate"]
        data = [header]

        for key, stats in model_stats.items():
            model_name = config.MODELS.get(key, {}).get("name", key)
            total = stats.get("total", 0)
            hazards = stats.get("hazards", 0)
            compliant = stats.get("compliant", 0)
            rate = f"{hazards / max(total, 1):.1%}"
            data.append([model_name, str(total), str(hazards), str(compliant), rate])

        # Add drone row if applicable
        drone_count = summary.get("drone_detections", 0)
        if drone_count > 0:
            data.append(["Drone Aerial System", "—", str(drone_count), "—", "—"])

        table = Table(data, colWidths=[130, 70, 60, 70, 80])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), DARK_BLUE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("INNERGRID", (0, 0), (-1, -1), 0.25, MEDIUM_GRAY),
            ("BOX", (0, 0), (-1, -1), 0.5, DARK_BLUE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return table

    def _generate_recommendations(self, summary):
        """Generate AI-driven recommendations based on incident data."""
        recs = []
        hazard_counts = summary.get("hazard_type_counts", {})
        severity_counts = summary.get("severity_counts", {})
        zone_counts = summary.get("zone_counts", {})

        # PPE Recommendations
        ppe_issues = hazard_counts.get("no_hardhat", 0) + hazard_counts.get("no_vest", 0)
        if ppe_issues > 5:
            recs.append(
                "HIGH PRIORITY: Significant PPE non-compliance detected "
                f"({ppe_issues} violations). Recommend mandatory PPE checkpoint "
                "at all zone entry points and refresher safety briefing for all personnel."
            )
        elif ppe_issues > 0:
            recs.append(
                f"PPE violations detected ({ppe_issues} incidents). "
                "Continue monitoring and issue verbal warnings to repeat offenders."
            )

        # Fall Risk
        if hazard_counts.get("fall_risk", 0) > 0:
            count = hazard_counts["fall_risk"]
            recs.append(
                f"CRITICAL: {count} fall risk incident(s) detected. "
                "Immediately inspect all guardrails, safety nets, and harness anchor points. "
                "Suspend work at height until safety officer confirms compliance."
            )

        # Zone-specific
        high_risk_zones = [z for z, c in zone_counts.items() if c > 3]
        if high_risk_zones:
            recs.append(
                f"Zones with elevated incident rates: {', '.join(high_risk_zones)}. "
                "Deploy additional safety personnel and increase camera coverage in these areas."
            )

        # Drone surveillance
        drone_count = summary.get("drone_detections", 0)
        if drone_count > 0:
            recs.append(
                f"Drone surveillance detected {drone_count} hazard(s) from aerial view. "
                "Aerial monitoring continues to provide valuable coverage of blind spots. "
                "Recommend expanding drone patrol to cover perimeter zones."
            )

        # Critical incidents
        critical = severity_counts.get("CRITICAL", 0)
        if critical > 0:
            recs.append(
                f"URGENT: {critical} CRITICAL severity incident(s) recorded today. "
                "Conduct a root cause analysis and file formal incident reports. "
                "Consider temporary work stoppage for affected zones pending review."
            )

        if not recs:
            recs.append(
                "No significant safety concerns identified today. "
                "Maintain current safety protocols and continue AI monitoring."
            )

        return recs

    def generate(self, summary=None, output_path=None):
        """
        Generate the complete PDF shift report.

        Args:
            summary: Incident summary dict (auto-loaded from logs if None)
            output_path: Where to save the PDF (auto-generated if None)

        Returns:
            Path to generated PDF
        """
        # Load summary if not provided
        if summary is None:
            logger = IncidentLogger()
            summary = logger.get_summary()

        if not output_path:
            output_path = os.path.join(
                config.REPORT_DIR,
                f"shift_report_{self.report_date}.pdf",
            )

        print(f"\n{'='*60}")
        print(f"  GENERATING SHIFT REPORT")
        print(f"  Date: {self.report_date}")
        print(f"  Incidents: {summary.get('total_hazards', 0)}")
        print(f"  Output: {output_path}")
        print(f"{'='*60}\n")

        # Generate charts
        print("  Generating charts...")
        charts = plot_incident_charts(summary, save_dir=config.REPORT_DIR)

        # Build document
        doc = SimpleDocTemplate(
            output_path,
            pagesize=letter,
            topMargin=60,
            bottomMargin=55,
            leftMargin=40,
            rightMargin=40,
        )

        story = []

        # ── TITLE PAGE ──
        story.append(Spacer(1, 30))
        story.append(Paragraph("DAILY SHIFT SAFETY REPORT", self.styles["ReportTitle"]))
        story.append(Paragraph(
            f"{config.SITE_NAME}<br/>"
            f"<font size='9'>{config.SITE_ADDRESS}</font>",
            self.styles["ReportSubtitle"],
        ))
        story.append(Spacer(1, 8))
        story.append(HRFlowable(width="80%", thickness=1, color=ACCENT_ORANGE, spaceAfter=12))

        # Site info table
        site_info = [
            ["Report Date:", self.report_date, "Shift Hours:", f"{config.SHIFT_START} — {config.SHIFT_END}"],
            ["Project Manager:", config.PROJECT_MANAGER, "Safety Officer:", config.SAFETY_OFFICER],
            ["Generated:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "AI System:", "MobileNetV2 Transfer Learning"],
        ]
        t = Table(site_info, colWidths=[90, 150, 90, 150])
        t.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("TEXTCOLOR", (0, 0), (0, -1), DARK_BLUE),
            ("TEXTCOLOR", (2, 0), (2, -1), DARK_BLUE),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(t)
        story.append(Spacer(1, 16))

        # ── KPI SUMMARY CARDS ──
        story.append(Paragraph("EXECUTIVE SUMMARY", self.styles["SectionHeader"]))
        story.append(self._build_kpi_table(summary))
        story.append(Spacer(1, 12))

        # Executive narrative
        total_h = summary.get("total_hazards", 0)
        compliance = summary.get("compliance_rate", 0) * 100
        drone_det = summary.get("drone_detections", 0)
        narrative = (
            f"During the shift on {self.report_date}, the AI safety monitoring system processed "
            f"<b>{summary.get('total_detections', 0)}</b> total detections across all models. "
            f"<b>{total_h}</b> safety hazard(s) were identified with an overall site compliance "
            f"rate of <b>{compliance:.1f}%</b>. "
        )
        if drone_det > 0:
            narrative += (
                f"The drone aerial surveillance system contributed <b>{drone_det}</b> "
                f"hazard detection(s) from bird's-eye monitoring of restricted zones and PPE checks. "
            )
        narrative += (
            f"The average AI confidence score for flagged hazards was "
            f"<b>{summary.get('average_confidence', 0):.1%}</b>."
        )
        story.append(Paragraph(narrative, self.styles["BodyText2"]))

        # ── SEVERITY CHARTS ──
        if "severity" in charts:
            story.append(Spacer(1, 8))
            story.append(Paragraph("Severity Distribution", self.styles["SubSection"]))
            try:
                img = Image(charts["severity"], width=280, height=180)
                story.append(img)
            except Exception:
                pass

        # ── INCIDENT LOG TABLE ──
        story.append(PageBreak())
        story.append(Paragraph("INCIDENT LOG", self.styles["SectionHeader"]))
        story.append(Paragraph(
            "Detailed record of all hazards detected during the shift.",
            self.styles["SmallGray"],
        ))
        story.append(Spacer(1, 6))
        incidents = summary.get("all_incidents", [])
        story.append(self._build_incident_table(incidents))

        # ── CHARTS PAGE ──
        story.append(PageBreak())
        story.append(Paragraph("VISUAL ANALYTICS", self.styles["SectionHeader"]))

        chart_items = [
            ("hazard_types", "Incidents by Hazard Type"),
            ("zones", "Incidents by Zone"),
            ("hourly", "Hourly Distribution"),
            ("source", "Detection Source (Ground vs Drone)"),
        ]
        for key, title in chart_items:
            if key in charts:
                story.append(Paragraph(title, self.styles["SubSection"]))
                try:
                    img = Image(charts[key], width=380, height=190)
                    story.append(img)
                    story.append(Spacer(1, 8))
                except Exception:
                    pass

        # ── ZONE ANALYSIS ──
        story.append(PageBreak())
        story.append(Paragraph("ZONE-BY-ZONE ANALYSIS", self.styles["SectionHeader"]))
        story.append(Paragraph(
            "Safety status for each designated construction zone.",
            self.styles["SmallGray"],
        ))
        story.append(Spacer(1, 6))
        story.append(self._build_zone_table(summary))

        # ── AI MODEL PERFORMANCE ──
        story.append(Spacer(1, 20))
        story.append(Paragraph("AI MODEL PERFORMANCE", self.styles["SectionHeader"]))
        story.append(Paragraph(
            "Detection statistics for each safety classification model.",
            self.styles["SmallGray"],
        ))
        story.append(Spacer(1, 6))
        story.append(self._build_model_performance_table(summary))

        # ── DRONE SURVEILLANCE SECTION ──
        story.append(Spacer(1, 20))
        story.append(Paragraph("DRONE SURVEILLANCE SUMMARY", self.styles["SectionHeader"]))
        drone_text = (
            f"The drone aerial monitoring system detected <b>{drone_det}</b> hazard(s) during this shift. "
            "Drone coverage included bird's-eye zone monitoring for unauthorized personnel "
            "in restricted areas and aerial PPE compliance checks for hard hat visibility from above. "
        )
        if drone_det == 0:
            drone_text += "No aerial hazards were detected — all monitored zones were compliant."
        else:
            drone_text += (
                "Aerial detections have been integrated into the main incident log above "
                "and are flagged with source type 'Drone'."
            )
        story.append(Paragraph(drone_text, self.styles["BodyText2"]))

        # ── RECOMMENDATIONS ──
        story.append(PageBreak())
        story.append(Paragraph("RECOMMENDATIONS AND CORRECTIVE ACTIONS", self.styles["SectionHeader"]))
        story.append(HRFlowable(width="100%", thickness=0.5, color=ACCENT_ORANGE, spaceAfter=8))
        recs = self._generate_recommendations(summary)
        for i, rec in enumerate(recs, 1):
            story.append(Paragraph(f"<b>{i}.</b> {rec}", self.styles["BodyText2"]))
            story.append(Spacer(1, 4))

        # ── SIGN-OFF ──
        story.append(Spacer(1, 30))
        story.append(HRFlowable(width="100%", thickness=0.5, color=MEDIUM_GRAY, spaceAfter=12))
        signoff = [
            ["Prepared by:", "AI Safety Monitoring System", "Reviewed by:", "___________________________"],
            ["", "", "", config.SAFETY_OFFICER],
            ["", "", "Signature:", "___________________________"],
            ["", "", "Date:", "___________________________"],
        ]
        t = Table(signoff, colWidths=[80, 160, 70, 160])
        t.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("TEXTCOLOR", (0, 0), (0, -1), DARK_BLUE),
            ("TEXTCOLOR", (2, 0), (2, -1), DARK_BLUE),
        ]))
        story.append(t)

        # ── BUILD PDF ──
        print("  Building PDF...")
        doc.build(story, onFirstPage=self._header_footer, onLaterPages=self._header_footer)
        print(f"\n  ✓ Report saved: {output_path}")
        return output_path


def generate_demo_data():
    """Generate realistic demo incident data for testing the report."""
    import random
    random.seed(42)

    logger = IncidentLogger()
    logger.clear_today()

    zones = config.ZONES
    hazard_scenarios = [
        {"model": "hardhat", "class": "no_hardhat", "label": "No Hard Hat", "severity": "HIGH", "is_hazard": True},
        {"model": "hardhat", "class": "hardhat", "label": "Hard Hat OK", "severity": "LOW", "is_hazard": False},
        {"model": "vest", "class": "no_vest", "label": "No Safety Vest", "severity": "HIGH", "is_hazard": True},
        {"model": "vest", "class": "vest", "label": "Vest OK", "severity": "LOW", "is_hazard": False},
        {"model": "fall_risk", "class": "fall_risk", "label": "Fall Risk Detected", "severity": "CRITICAL", "is_hazard": True},
        {"model": "fall_risk", "class": "safe", "label": "Safe Position", "severity": "LOW", "is_hazard": False},
        {"model": "machinery", "class": "machinery", "label": "Machinery Present", "severity": "MEDIUM", "is_hazard": False},
        {"model": "zone_monitor", "class": "restricted_zone", "label": "Zone Intrusion (Drone)", "severity": "HIGH", "is_hazard": True},
    ]

    # Generate 50-80 detections with realistic distribution
    n = random.randint(50, 80)
    for i in range(n):
        scenario = random.choice(hazard_scenarios)
        det = {
            **scenario,
            "confidence": round(random.uniform(0.65, 0.98), 3),
            "probability": round(random.uniform(0.5, 0.99), 3),
        }
        source = "drone" if scenario["model"] == "zone_monitor" else random.choice(["ground"] * 8 + ["drone"] * 2)
        logger.log_incident(det, zone=random.choice(zones), frame_num=i * 30, source=source)

    return logger.get_summary()


def main():
    parser = argparse.ArgumentParser(description="Generate PDF Shift Safety Report")
    parser.add_argument("--date", type=str, default=None, help="Report date (YYYY-MM-DD)")
    parser.add_argument("--output", type=str, default=None, help="Output PDF path")
    parser.add_argument("--demo", action="store_true", help="Generate with demo data")
    args = parser.parse_args()

    generator = ShiftReportGenerator(report_date=args.date)

    if args.demo:
        print("  Generating demo data...")
        summary = generate_demo_data()
        output = generator.generate(summary=summary, output_path=args.output)
    else:
        output = generator.generate(output_path=args.output)

    print(f"\n  Done! Report: {output}")


if __name__ == "__main__":
    main()
