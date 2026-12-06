"""
============================================================
 web_report.py - Shift Safety Dashboard (Web)
 AI Construction Site Safety System
============================================================

Serves a web-based dashboard showing shift report data.
Clean, utilitarian design. Pairs with generate_report.py
for PDF download.

Usage:
    py -3.12 web_report.py              # Uses today's real data
    py -3.12 web_report.py --demo       # Uses demo data
    py -3.12 web_report.py --port 8080  # Custom port
"""

import os
import sys
import json
import base64
import argparse
from datetime import datetime, date
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from utils.incident_logger import IncidentLogger

try:
    from flask import Flask, render_template_string, send_file, jsonify, abort
except ImportError:
    print("Flask not installed. Run: py -3.12 -m pip install flask")
    sys.exit(1)

app = Flask(__name__)
_summary = None
_use_demo = False


def load_summary():
    global _summary
    if _use_demo:
        from generate_report import generate_demo_data
        _summary = generate_demo_data()
    else:
        _summary = IncidentLogger().get_summary()
    return _summary


# ─── HTML TEMPLATE ──────────────────────────────────────────

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Safety Dashboard - {{ date }}</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
  background: #ebebeb;
  color: #222;
  font-size: 14px;
  line-height: 1.45;
}

.topbar {
  background: #1b2a4a;
  color: #fff;
  padding: 12px 20px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  border-bottom: 3px solid #c96f0c;
}
.topbar h1 { font-size: 15px; font-weight: 600; letter-spacing: .3px; }
.topbar .ts { opacity: .75; font-size: 12px; }

.subbar {
  background: #fff;
  border-bottom: 1px solid #ccc;
  padding: 9px 20px;
  font-size: 12px;
  color: #555;
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}
.subbar b { color: #222; }

.actions { display: flex; gap: 6px; }
.btn {
  padding: 6px 14px;
  font-size: 11px;
  font-weight: 600;
  border: 1px solid #bbb;
  background: #fff;
  cursor: pointer;
  font-family: inherit;
  color: #333;
  text-decoration: none;
  display: inline-block;
}
.btn:hover { background: #f5f5f5; }
.btn-pdf {
  background: #1b2a4a;
  color: #fff;
  border-color: #1b2a4a;
}
.btn-pdf:hover { background: #0e1a30; }
.btn-refresh {
  background: #c96f0c;
  color: #fff;
  border-color: #c96f0c;
}
.btn-refresh:hover { background: #a85c08; }

.wrap {
  max-width: 1100px;
  margin: 16px auto;
  padding: 0 16px;
}

/* KPI row */
.kpis {
  display: flex;
  gap: 10px;
  margin-bottom: 14px;
  flex-wrap: wrap;
}
.kpi {
  flex: 1;
  min-width: 150px;
  background: #fff;
  border: 1px solid #ddd;
  padding: 14px 16px;
}
.kpi .num {
  font-size: 28px;
  font-weight: 700;
  font-family: Consolas, "Courier New", monospace;
}
.kpi .lbl {
  font-size: 10px;
  color: #888;
  text-transform: uppercase;
  letter-spacing: .5px;
  margin-top: 3px;
}
.kpi.red .num { color: #b03a2e; }
.kpi.grn .num { color: #1e8449; }
.kpi.org .num { color: #ca6f1e; }
.kpi.blu .num { color: #1a5276; }
.kpi.pur .num { color: #6c3483; }

/* Panels */
.panel {
  background: #fff;
  border: 1px solid #ddd;
  margin-bottom: 14px;
}
.panel-hd {
  padding: 9px 14px;
  border-bottom: 1px solid #eee;
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: .4px;
  color: #444;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.panel-hd .sm {
  font-weight: 400;
  color: #999;
  text-transform: none;
  letter-spacing: 0;
  font-family: Consolas, monospace;
  font-size: 11px;
}

/* Incident log table */
table { width: 100%; border-collapse: collapse; }
th {
  background: #1b2a4a;
  color: #fff;
  padding: 7px 10px;
  text-align: left;
  font-size: 10px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: .4px;
  border-bottom: 1px solid #ddd;
}
td {
  padding: 6px 10px;
  border-bottom: 1px solid #f0f0ee;
  font-size: 12px;
  vertical-align: middle;
}
tr:hover td { background: #fcfcfa; }
.mono {
  font-family: Consolas, "Courier New", monospace;
  font-size: 11px;
}

/* Severity badges */
.sev {
  display: inline-block;
  padding: 2px 8px;
  font-size: 10px;
  font-weight: 700;
  font-family: Consolas, monospace;
  letter-spacing: .3px;
  border-radius: 2px;
}
.sev-CRITICAL { background: #e8daef; color: #6c3483; }
.sev-HIGH { background: #fadbd8; color: #b03a2e; }
.sev-MEDIUM { background: #fdebd0; color: #ca6f1e; }
.sev-LOW { background: #d5f5e3; color: #1e8449; }
.src {
  font-size: 9px;
  padding: 1px 5px;
  background: #eee;
  color: #666;
  font-weight: 600;
  letter-spacing: .3px;
}
.src-drone { background: #d4e6f1; color: #1a5276; }

/* Evidence thumbnail */
.ev-thumb {
  width: 60px;
  height: 45px;
  object-fit: cover;
  border: 1px solid #ddd;
  cursor: pointer;
  transition: transform 0.15s;
}
.ev-thumb:hover {
  transform: scale(1.05);
  border-color: #1b2a4a;
}
.ev-none { color: #bbb; font-size: 14px; }

/* Scrollable table */
.tbl-scroll { max-height: 420px; overflow-y: auto; }

/* Chart grid */
.cgrid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  margin-bottom: 14px;
}
.cbox { background: #fff; border: 1px solid #ddd; }
.cbox .ct {
  padding: 9px 12px;
  font-size: 11px;
  font-weight: 600;
  color: #555;
  border-bottom: 1px solid #eee;
}
.cbox canvas { display: block; padding: 8px; }

/* Zone cards */
.zgrid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 8px;
  padding: 12px;
}
.zcard {
  border: 1px solid #eee;
  padding: 10px 12px;
}
.zcard .zn { font-size: 11px; font-weight: 600; color: #444; }
.zcard .zv {
  font-family: Consolas, monospace;
  font-size: 22px;
  font-weight: 700;
  margin: 4px 0;
}
.zcard .zs { font-size: 10px; color: #999; }

/* Recs */
.recs {
  list-style: none;
  padding: 10px 14px;
}
.recs li {
  padding: 9px 12px;
  margin-bottom: 6px;
  border-left: 3px solid #ddd;
  font-size: 12px;
  line-height: 1.55;
  background: #fafaf8;
}
.recs li.urg { border-color: #b03a2e; background: #fdedec; }
.recs li.hi { border-color: #ca6f1e; background: #fef5e7; }
.recs li.nrm { border-color: #1a5276; background: #eaf2f8; }

.foot {
  text-align: center;
  padding: 14px;
  font-size: 10px;
  color: #aaa;
  margin-top: 10px;
}

/* Modal for evidence image */
.modal {
  display: none;
  position: fixed;
  z-index: 1000;
  left: 0; top: 0;
  width: 100%; height: 100%;
  background: rgba(0,0,0,0.85);
  justify-content: center;
  align-items: center;
  cursor: pointer;
}
.modal.active { display: flex; }
.modal img {
  max-width: 90%;
  max-height: 90%;
  border: 3px solid #fff;
}

@media print {
  .actions, .topbar .ts, .btn-refresh { display: none; }
  body { background: #fff; }
  .panel, .kpi, .cbox { break-inside: avoid; }
}
@media (max-width: 680px) {
  .cgrid { grid-template-columns: 1fr; }
  .kpis { flex-direction: column; }
}
</style>
</head>
<body>

<div class="topbar">
  <h1>{{ company }} - Safety Dashboard</h1>
  <span class="ts">{{ now }}</span>
</div>

<div class="subbar">
  <div><b>{{ site }}</b> &nbsp;&middot;&nbsp; {{ date }} &nbsp;&middot;&nbsp; Shift {{ t0 }}-{{ t1 }} &nbsp;&middot;&nbsp; Safety: {{ officer }}</div>
  <div class="actions">
    <button class="btn btn-refresh" onclick="window.location.reload()">Refresh</button>
    <button class="btn" onclick="window.print()">Print</button>
    <a href="/pdf" class="btn btn-pdf">Download PDF</a>
  </div>
</div>

<div class="wrap">

<div class="kpis">
  <div class="kpi blu"><div class="num">{{ td }}</div><div class="lbl">Total Detections</div></div>
  <div class="kpi red"><div class="num">{{ th }}</div><div class="lbl">Hazards Found</div></div>
  <div class="kpi {{ compliance_class }}"><div class="num">{{ cr }}%</div><div class="lbl">Compliance Rate</div></div>
  <div class="kpi blu"><div class="num">{{ dd }}</div><div class="lbl">Drone Detections</div></div>
  <div class="kpi pur"><div class="num">{{ cc }}</div><div class="lbl">Critical Alerts</div></div>
</div>

<div class="panel">
  <div class="panel-hd">
    Incident Log
    <span class="sm">{{ th }} hazards / {{ td }} total</span>
  </div>
  <div class="tbl-scroll">
    <table>
      <thead>
        <tr>
          <th>ID</th><th>Time</th><th>Src</th><th>Hazard</th>
          <th>Zone</th><th>Sev</th><th>Conf</th><th>Evidence</th>
        </tr>
      </thead>
      <tbody>
      {% for i in incs %}{% if i.haz %}
        <tr>
          <td class="mono">{{ i.id }}</td>
          <td>{{ i.tm }}</td>
          <td><span class="src {{ 'src-drone' if i.src == 'drone' else '' }}">{{ i.src|upper }}</span></td>
          <td>{{ i.lbl }}</td>
          <td style="font-size:11px">{{ i.zone }}</td>
          <td><span class="sev sev-{{ i.sev }}">{{ i.sev }}</span></td>
          <td class="mono">{{ i.conf }}%</td>
          <td>
            {% if i.has_evidence %}
              <img src="/evidence/{{ i.evidence_name }}" class="ev-thumb" onclick="openModal(this.src)">
            {% else %}
              <span class="ev-none">-</span>
            {% endif %}
          </td>
        </tr>
      {% endif %}{% endfor %}
      </tbody>
    </table>
  </div>
</div>

<div class="cgrid">
  <div class="cbox"><div class="ct">Severity Distribution</div><canvas id="c1" height="190"></canvas></div>
  <div class="cbox"><div class="ct">Incidents by Zone</div><canvas id="c2" height="190"></canvas></div>
  <div class="cbox"><div class="ct">Hourly Distribution</div><canvas id="c3" height="190"></canvas></div>
  <div class="cbox"><div class="ct">Ground vs Drone</div><canvas id="c4" height="190"></canvas></div>
</div>

<div class="panel">
  <div class="panel-hd">Zone Status</div>
  <div class="zgrid">
    {% for z in zones %}
    <div class="zcard">
      <div class="zn">{{ z.name }}</div>
      <div class="zv" style="color:{{ z.clr }}">{{ z.cnt }}</div>
      <div class="zs">incidents - {{ z.st }}</div>
    </div>
    {% endfor %}
  </div>
</div>

<div class="panel">
  <div class="panel-hd">AI Model Performance</div>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>Scans</th><th>Hazards</th>
        <th>Compliant</th><th>Detection Rate</th>
      </tr>
    </thead>
    <tbody>
    {% for m in mstats %}
    <tr>
      <td style="font-weight:600">{{ m.nm }}</td>
      <td class="mono">{{ m.tot }}</td>
      <td class="mono" style="color:#b03a2e">{{ m.hz }}</td>
      <td class="mono" style="color:#1e8449">{{ m.ok }}</td>
      <td class="mono">{{ m.rt }}</td>
    </tr>
    {% endfor %}
    </tbody>
  </table>
</div>

<div class="panel">
  <div class="panel-hd">Recommendations</div>
  <ul class="recs">
    {% for r in recs %}
    <li class="{{ r.cls }}">{{ r.txt|safe }}</li>
    {% endfor %}
  </ul>
</div>

</div>

<div class="foot">{{ company }} &middot; {{ site }} &middot; Auto-refreshes on page reload</div>

<!-- Evidence image modal -->
<div class="modal" id="modal" onclick="closeModal()">
  <img id="modalImg" src="">
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<script>
function openModal(src) {
  document.getElementById('modalImg').src = src;
  document.getElementById('modal').classList.add('active');
}
function closeModal() {
  document.getElementById('modal').classList.remove('active');
}

Chart.defaults.font.family = "-apple-system, Segoe UI, Helvetica, Arial, sans-serif";
Chart.defaults.font.size = 11;
Chart.defaults.color = "#666";
var noBorder = { borderWidth: 0 };

new Chart(document.getElementById("c1"), {
  type: "doughnut",
  data: {
    labels: {{ sl|tojson }},
    datasets: [{
      data: {{ sv|tojson }},
      backgroundColor: {{ sl|tojson }}.map(function(label) {
        return {
          "LOW": "#27ae60",
          "MEDIUM": "#f39c12",
          "HIGH": "#c0392b",
          "CRITICAL": "#6c3483"
        }[label] || "#888888";
      }),
      ...noBorder
    }]
  },  options: {
    responsive: true,
    plugins: {
      legend: {
        position: "right",
        labels: { padding: 10, usePointStyle: true, pointStyle: "rect", font: { size: 11 } }
      }
    }
  }
});

new Chart(document.getElementById("c2"), {
  type: "bar",
  data: {
    labels: {{ zl|tojson }},
    datasets: [{
      data: {{ zv|tojson }},
      backgroundColor: "#2c3e50",
      ...noBorder,
      borderRadius: 1
    }]
  },
  options: {
    indexAxis: "y",
    responsive: true,
    plugins: { legend: { display: false } },
    scales: {
      x: { grid: { color: "#eee" }, ticks: { stepSize: 1 } },
      y: { grid: { display: false } }
    }
  }
});

new Chart(document.getElementById("c3"), {
  type: "bar",
  data: {
    labels: {{ hl|tojson }},
    datasets: [{
      data: {{ hv|tojson }},
      backgroundColor: "#34699a",
      ...noBorder,
      borderRadius: 1
    }]
  },
  options: {
    responsive: true,
    plugins: { legend: { display: false } },
    scales: {
      x: { grid: { display: false } },
      y: { grid: { color: "#eee" }, ticks: { stepSize: 1 } }
    }
  }
});

new Chart(document.getElementById("c4"), {
  type: "doughnut",
  data: {
    labels: ["Ground", "Drone"],
    datasets: [{
      data: [{{ gd }}, {{ dd }}],
      backgroundColor: ["#2c3e50", "#ca6f1e"],
      ...noBorder
    }]
  },
  options: {
    responsive: true,
    plugins: {
      legend: {
        position: "right",
        labels: { padding: 10, usePointStyle: true, pointStyle: "rect", font: { size: 11 } }
      }
    }
  }
});
</script>
</body>
</html>"""


# ─── ROUTES ─────────────────────────────────────────────────

@app.route("/")
def index():
    s = load_summary()

    incs = []
    for i in s.get("all_incidents", []):
        ts = datetime.fromisoformat(i["timestamp"])
        img_path = i.get("image_path")
        has_evidence = bool(img_path and os.path.exists(img_path))
        evidence_name = os.path.basename(img_path) if img_path else None
        incs.append({
            "id": i["id"],
            "tm": ts.strftime("%H:%M:%S"),
            "src": i.get("source", "ground"),
            "lbl": i["label"],
            "zone": i["zone"],
            "sev": i["severity"],
            "conf": f"{i['confidence']*100:.0f}",
            "haz": i["is_hazard"],
            "has_evidence": has_evidence,
            "evidence_name": evidence_name,
        })

    sc = s.get("severity_counts", {})
    order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    sl = [x for x in order if sc.get(x, 0) > 0]
    sv = [sc[x] for x in sl]

    zc = s.get("zone_counts", {})
    zl = list(zc.keys()) or ["-"]
    zv = list(zc.values()) or [0]

    hr = s.get("hourly_distribution", {})
    hs = sorted(hr.keys()) if hr else []
    hl = [f"{h}:00" for h in hs] or ["-"]
    hv = [hr[h] for h in hs] or [0]

    zones = []
    for z in config.ZONES:
        c = zc.get(z, 0)
        if c > 3:
            st, clr = "NEEDS ATTENTION", "#b03a2e"
        elif c > 0:
            st, clr = "MONITORED", "#ca6f1e"
        else:
            st, clr = "CLEAR", "#1e8449"
        zones.append({"name": z, "cnt": c, "st": st, "clr": clr})

    ms_raw = s.get("model_stats", {})
    mstats = []
    for k, v in ms_raw.items():
        nm = k.upper() if k == "yolov8" else config.MODELS.get(k, {}).get("name", k)
        t = v.get("total", 0)
        h = v.get("hazards", 0)
        o = v.get("compliant", 0)
        r = f"{h/max(t, 1)*100:.1f}%" if t else "-"
        mstats.append({"nm": nm, "tot": t, "hz": h, "ok": o, "rt": r})

    dd = s.get("drone_detections", 0)
    if dd > 0:
        mstats.append({"nm": "Drone aerial", "tot": "-", "hz": dd, "ok": "-", "rt": "-"})

    recs = _build_recs(s)

    cr_val = s.get("compliance_rate", 0) * 100
    if cr_val >= 80:
        cc_cls = "grn"
    elif cr_val >= 60:
        cc_cls = "org"
    else:
        cc_cls = "red"

    return render_template_string(
        PAGE,
        company=config.COMPANY_NAME,
        site=config.SITE_NAME,
        date=s.get("date", date.today().isoformat()),
        t0=config.SHIFT_START,
        t1=config.SHIFT_END,
        officer=config.SAFETY_OFFICER,
        now=datetime.now().strftime("%Y-%m-%d %H:%M"),
        td=s.get("total_detections", 0),
        th=s.get("total_hazards", 0),
        cr=f"{cr_val:.0f}",
        compliance_class=cc_cls,
        dd=dd,
        gd=s.get("ground_detections", 0),
        cc=len(s.get("critical_incidents", [])),
        incs=incs,
        sl=sl, sv=sv,
        zl=zl, zv=zv,
        hl=hl, hv=hv,
        zones=zones,
        mstats=mstats,
        recs=recs,
    )


@app.route("/pdf")
def pdf():
    """Generate and download PDF version."""
    try:
        from generate_report import ShiftReportGenerator
        s = load_summary()
        g = ShiftReportGenerator()
        p = g.generate(summary=s)
        return send_file(p, as_attachment=True,
                         download_name=os.path.basename(p))
    except Exception as e:
        return f"Error generating PDF: {e}", 500


@app.route("/evidence/<filename>")
def evidence(filename):
    """Serve evidence images from today's evidence folder."""
    today = date.today().isoformat()
    evidence_dir = os.path.join(config.BASE_DIR, "evidence", today)
    filepath = os.path.join(evidence_dir, filename)
    if os.path.exists(filepath):
        return send_file(filepath)
    abort(404)


@app.route("/api/data")
def api_data():
    """JSON endpoint for live data."""
    s = load_summary()
    out = {k: v for k, v in s.items() if k != "all_incidents"}
    out["incident_count"] = len(s.get("all_incidents", []))
    return jsonify(out)


def _build_recs(s):
    recs = []
    hc = s.get("hazard_type_counts", {})
    sc = s.get("severity_counts", {})
    zc = s.get("zone_counts", {})

    ppe = (hc.get("NO-Hardhat", 0) + hc.get("NO-Safety Vest", 0) +
           hc.get("NO-Mask", 0) + hc.get("no_hardhat", 0) + hc.get("no_vest", 0))
    if ppe > 5:
        recs.append({
            "cls": "urg",
            "txt": f"<b>HIGH PRIORITY:</b> {ppe} PPE non-compliance violations detected. "
                   f"Set up mandatory PPE checkpoints at zone entries. "
                   f"Schedule safety briefing for all personnel."
        })
    elif ppe > 0:
        recs.append({
            "cls": "hi",
            "txt": f"{ppe} PPE violation(s) recorded. "
                   f"Issue warnings to repeat offenders. Continue monitoring."
        })

    fr = hc.get("fall_risk", 0)
    if fr > 0:
        recs.append({
            "cls": "urg",
            "txt": f"<b>CRITICAL:</b> {fr} fall risk incident(s). Inspect guardrails, "
                   f"nets, and harness points. Consider pausing work at height."
        })

    cr = sc.get("CRITICAL", 0)
    if cr > 0:
        recs.append({
            "cls": "urg",
            "txt": f"<b>URGENT:</b> {cr} critical incident(s). File formal reports "
                   f"and complete root cause analysis within 24 hours."
        })

    dr = s.get("drone_detections", 0)
    if dr > 0:
        recs.append({
            "cls": "nrm",
            "txt": f"Drone surveillance flagged {dr} hazard(s). "
                   f"Aerial coverage working well. Consider expanding patrol."
        })

    hot = [z for z, c in zc.items() if c > 3]
    if hot:
        recs.append({
            "cls": "hi",
            "txt": f"High incident zones: {', '.join(hot)}. "
                   f"Add safety personnel and cameras."
        })

    if not recs:
        recs.append({
            "cls": "nrm",
            "txt": "No major concerns this shift. Continue current monitoring."
        })
    return recs


def main():
    global _use_demo
    parser = argparse.ArgumentParser(description="Shift Report Dashboard")
    parser.add_argument("--port", type=int, default=5000, help="Port to serve on")
    parser.add_argument("--demo", action="store_true", help="Use demo data")
    args = parser.parse_args()

    _use_demo = args.demo
    if _use_demo:
        print("  Using DEMO data")
    else:
        print("  Using real incident data from today")

    print(f"\n{'='*60}")
    print(f"  DASHBOARD SERVING AT: http://127.0.0.1:{args.port}")
    print(f"{'='*60}")
    print(f"  Press Ctrl+C to stop\n")
    app.run(port=args.port, debug=False)


if __name__ == "__main__":
    main()