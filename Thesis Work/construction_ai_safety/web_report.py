"""
============================================================
 web_report.py - Shift Report Web Dashboard + PDF Export
 AI Construction Site Safety System
============================================================

Serves the daily shift report as a web dashboard.
Also has a button to download the PDF version.

Usage:
  python web_report.py --demo             # Demo data on port 5000
  python web_report.py --port 8080        # Custom port
  python web_report.py                    # Today's real data
"""

import os
import sys
import json
import argparse
from datetime import datetime, date
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from utils.incident_logger import IncidentLogger

try:
    from flask import Flask, render_template_string, send_file, jsonify
except ImportError:
    print("  Flask required. Install: pip install flask")
    sys.exit(1)

app = Flask(__name__)
_summary = None


def load_summary(demo=False):
    global _summary
    if demo:
        from generate_report import generate_demo_data
        _summary = generate_demo_data()
    else:
        _summary = IncidentLogger().get_summary()
    return _summary


# ─── HTML TEMPLATE ───────────────────────────────────────────────────────────

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Safety Report — {{ date }}</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;background:#eee;color:#222;font-size:14px;line-height:1.45}
a{color:#1a5276;text-decoration:none}

.topbar{background:#1b2a4a;color:#fff;padding:10px 20px;display:flex;justify-content:space-between;align-items:center;font-size:13px}
.topbar h1{font-size:14px;font-weight:600;letter-spacing:.3px}
.topbar span{opacity:.7;font-size:12px}

.subbar{background:#fff;border-bottom:1px solid #ccc;padding:8px 20px;font-size:12px;color:#555;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px}
.subbar b{color:#222}

.actions{display:flex;gap:6px}
.btn{padding:5px 12px;font-size:11px;font-weight:600;border:1px solid #bbb;background:#fff;cursor:pointer;font-family:inherit;color:#333}
.btn:hover{background:#f5f5f5}
.btn-pdf{background:#1b2a4a;color:#fff;border-color:#1b2a4a}
.btn-pdf:hover{background:#0e1a30}

.wrap{max-width:1060px;margin:16px auto;padding:0 16px}

/* KPI row */
.kpis{display:flex;gap:10px;margin-bottom:14px;flex-wrap:wrap}
.kpi{flex:1;min-width:130px;background:#fff;border:1px solid #ddd;padding:12px 14px}
.kpi .num{font-size:26px;font-weight:700;font-family:Consolas,'Courier New',monospace}
.kpi .lbl{font-size:10px;color:#888;text-transform:uppercase;letter-spacing:.5px;margin-top:2px}
.kpi.red .num{color:#b03a2e}
.kpi.grn .num{color:#1e8449}
.kpi.org .num{color:#ca6f1e}
.kpi.blu .num{color:#1a5276}
.kpi.pur .num{color:#6c3483}

/* Panels */
.panel{background:#fff;border:1px solid #ddd;margin-bottom:14px}
.panel-hd{padding:8px 14px;border-bottom:1px solid #eee;font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.4px;color:#444;display:flex;justify-content:space-between}
.panel-hd .sm{font-weight:400;color:#999;text-transform:none;letter-spacing:0;font-family:Consolas,monospace;font-size:11px}

/* Table */
table{width:100%;border-collapse:collapse}
th{background:#f8f8f6;padding:6px 10px;text-align:left;font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:.4px;color:#777;border-bottom:1px solid #ddd}
td{padding:5px 10px;border-bottom:1px solid #f0f0ee;font-size:12px;vertical-align:middle}
tr:hover td{background:#fcfcfa}
.mono{font-family:Consolas,'Courier New',monospace;font-size:11px}

/* Badges */
.sev{display:inline-block;padding:1px 7px;font-size:10px;font-weight:700;font-family:Consolas,monospace;letter-spacing:.3px}
.sev-CRITICAL{background:#e8daef;color:#6c3483}
.sev-HIGH{background:#fadbd8;color:#b03a2e}
.sev-MEDIUM{background:#fdebd0;color:#ca6f1e}
.sev-LOW{background:#d5f5e3;color:#1e8449}
.src{font-size:9px;padding:1px 5px;background:#eee;color:#666;font-weight:600;letter-spacing:.3px}
.src-drone{background:#d4e6f1;color:#1a5276}

/* Scrollable table */
.tbl-scroll{max-height:380px;overflow-y:auto}

/* Chart grid */
.cgrid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:14px}
.cbox{background:#fff;border:1px solid #ddd}
.cbox .ct{padding:8px 12px;font-size:11px;font-weight:600;color:#555;border-bottom:1px solid #eee}
.cbox canvas{display:block}

/* Zone cards */
.zgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:8px;padding:12px}
.zcard{border:1px solid #eee;padding:10px}
.zcard .zn{font-size:11px;font-weight:600;color:#444}
.zcard .zv{font-family:Consolas,monospace;font-size:22px;font-weight:700;margin:4px 0}
.zcard .zs{font-size:10px;color:#999}

/* Recs */
.recs{list-style:none;padding:10px 14px}
.recs li{padding:8px 10px;margin-bottom:6px;border-left:3px solid #ddd;font-size:12px;line-height:1.55;background:#fafaf8}
.recs li.urg{border-color:#b03a2e;background:#fdedec}
.recs li.hi{border-color:#ca6f1e;background:#fef5e7}
.recs li.nrm{border-color:#1a5276;background:#eaf2f8}

.foot{text-align:center;padding:16px;font-size:10px;color:#aaa;margin-top:10px}

@media print{
  .actions,.topbar span{display:none}
  body{background:#fff}
  .panel,.kpi,.cbox{break-inside:avoid}
}
@media(max-width:680px){
  .cgrid{grid-template-columns:1fr}
  .kpis{flex-direction:column}
}
</style>
</head>
<body>

<div class="topbar">
  <h1>{{ company }} — Daily Safety Report</h1>
  <span>{{ now }}</span>
</div>

<div class="subbar">
  <div><b>{{ site }}</b> &nbsp;·&nbsp; {{ date }} &nbsp;·&nbsp; Shift {{ t0 }}–{{ t1 }} &nbsp;·&nbsp; Safety: {{ officer }}</div>
  <div class="actions">
    <button class="btn" onclick="window.print()">Print</button>
    <a href="/pdf" class="btn btn-pdf">Download PDF</a>
  </div>
</div>

<div class="wrap">

<div class="kpis">
  <div class="kpi blu"><div class="num">{{ td }}</div><div class="lbl">Detections</div></div>
  <div class="kpi red"><div class="num">{{ th }}</div><div class="lbl">Hazards</div></div>
  <div class="kpi {{ compliance_class }}"><div class="num">{{ cr }}%</div><div class="lbl">Compliance</div></div>
  <div class="kpi blu"><div class="num">{{ dd }}</div><div class="lbl">Drone finds</div></div>
  <div class="kpi pur"><div class="num">{{ cc }}</div><div class="lbl">Critical</div></div>
</div>

<div class="panel">
  <div class="panel-hd">Incident log <span class="sm">{{ th }} hazards / {{ td }} total</span></div>
  <div class="tbl-scroll">
    <table>
      <thead><tr><th>ID</th><th>Time</th><th>Src</th><th>Hazard</th><th>Zone</th><th>Sev</th><th>Conf</th><th>Action</th></tr></thead>
      <tbody>
      {% for i in incs %}{% if i.haz %}
        <tr>
          <td class="mono">{{ i.id }}</td>
          <td>{{ i.tm }}</td>
          <td><span class="src {{ 'src-drone' if i.src=='drone' else '' }}">{{ i.src|upper }}</span></td>
          <td>{{ i.lbl }}</td>
          <td style="font-size:11px">{{ i.zone }}</td>
          <td><span class="sev sev-{{ i.sev }}">{{ i.sev }}</span></td>
          <td class="mono">{{ i.conf }}%</td>
          <td style="font-size:11px;color:#777">{{ i.act }}</td>
        </tr>
      {% endif %}{% endfor %}
      </tbody>
    </table>
  </div>
</div>

<div class="cgrid">
  <div class="cbox"><div class="ct">Severity breakdown</div><canvas id="c1" height="190"></canvas></div>
  <div class="cbox"><div class="ct">Incidents by zone</div><canvas id="c2" height="190"></canvas></div>
  <div class="cbox"><div class="ct">Hourly distribution</div><canvas id="c3" height="190"></canvas></div>
  <div class="cbox"><div class="ct">Ground vs Drone</div><canvas id="c4" height="190"></canvas></div>
</div>

<div class="panel">
  <div class="panel-hd">Zone status</div>
  <div class="zgrid">
    {% for z in zones %}
    <div class="zcard">
      <div class="zn">{{ z.name }}</div>
      <div class="zv" style="color:{{ z.clr }}">{{ z.cnt }}</div>
      <div class="zs">incidents — {{ z.st }}</div>
    </div>
    {% endfor %}
  </div>
</div>

<div class="panel">
  <div class="panel-hd">Model performance</div>
  <table>
    <thead><tr><th>Model</th><th>Scans</th><th>Hazards</th><th>Compliant</th><th>Rate</th></tr></thead>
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
    <li class="{{ r.cls }}">{{ r.txt }}</li>
    {% endfor %}
  </ul>
</div>

</div>

<div class="foot">{{ company }} · {{ site }} · Generated {{ now }} · Confidential</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<script>
Chart.defaults.font.family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif";
Chart.defaults.font.size=11;
Chart.defaults.color="#666";
var noBorder={borderWidth:0};

new Chart(document.getElementById("c1"),{type:"doughnut",data:{labels:{{ sl|tojson }},datasets:[{data:{{ sv|tojson }},backgroundColor:["#27ae60","#f39c12","#c0392b","#7d3c98"],...noBorder}]},options:{responsive:true,plugins:{legend:{position:"right",labels:{padding:10,usePointStyle:true,pointStyle:"rect",font:{size:11}}}}}});

new Chart(document.getElementById("c2"),{type:"bar",data:{labels:{{ zl|tojson }},datasets:[{data:{{ zv|tojson }},backgroundColor:"#2c3e50",...noBorder,borderRadius:1}]},options:{indexAxis:"y",responsive:true,plugins:{legend:{display:false}},scales:{x:{grid:{color:"#eee"},ticks:{stepSize:1}},y:{grid:{display:false}}}}});

new Chart(document.getElementById("c3"),{type:"bar",data:{labels:{{ hl|tojson }},datasets:[{data:{{ hv|tojson }},backgroundColor:"#34699a",...noBorder,borderRadius:1}]},options:{responsive:true,plugins:{legend:{display:false}},scales:{x:{grid:{display:false}},y:{grid:{color:"#eee"},ticks:{stepSize:1}}}}});

new Chart(document.getElementById("c4"),{type:"doughnut",data:{labels:["Ground","Drone"],datasets:[{data:[{{ gd }},{{ dd }}],backgroundColor:["#2c3e50","#ca6f1e"],...noBorder}]},options:{responsive:true,plugins:{legend:{position:"right",labels:{padding:10,usePointStyle:true,pointStyle:"rect",font:{size:11}}}}}});
</script>
</body>
</html>"""


# ─── ROUTES ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    s = _summary or load_summary()

    incs = []
    for i in s.get("all_incidents", []):
        ts = datetime.fromisoformat(i["timestamp"])
        incs.append({
            "id": i["id"], "tm": ts.strftime("%H:%M:%S"),
            "src": i.get("source", "ground"), "lbl": i["label"],
            "zone": i["zone"], "sev": i["severity"],
            "conf": f"{i['confidence']*100:.0f}",
            "act": i["action_taken"], "haz": i["is_hazard"],
        })

    sc = s.get("severity_counts", {})
    order = ["LOW","MEDIUM","HIGH","CRITICAL"]
    sl = [x for x in order if sc.get(x,0)>0]
    sv = [sc[x] for x in sl]

    zc = s.get("zone_counts", {})
    zl = list(zc.keys()) or ["—"]
    zv = list(zc.values()) or [0]

    hr = s.get("hourly_distribution", {})
    hs = sorted(hr.keys()) if hr else []
    hl = [f"{h}:00" for h in hs] or ["—"]
    hv = [hr[h] for h in hs] or [0]

    zones = []
    for z in config.ZONES:
        c = zc.get(z, 0)
        if c > 3: st, clr = "NEEDS ATTENTION", "#b03a2e"
        elif c > 0: st, clr = "MONITORED", "#ca6f1e"
        else: st, clr = "CLEAR", "#1e8449"
        zones.append({"name": z, "cnt": c, "st": st, "clr": clr})

    ms_raw = s.get("model_stats", {})
    mstats = []
    for k, v in ms_raw.items():
        nm = config.MODELS.get(k, {}).get("name", k)
        t = v.get("total", 0)
        h = v.get("hazards", 0)
        o = v.get("compliant", 0)
        r = f"{h/max(t,1)*100:.1f}%" if t else "—"
        mstats.append({"nm": nm, "tot": t, "hz": h, "ok": o, "rt": r})
    dd = s.get("drone_detections", 0)
    if dd > 0:
        mstats.append({"nm": "Drone aerial", "tot": "—", "hz": dd, "ok": "—", "rt": "—"})

    cr_val = s.get("compliance_rate", 0) * 100
    if cr_val >= 80: cc_cls = "grn"
    elif cr_val >= 60: cc_cls = "org"
    else: cc_cls = "red"

    recs = _recs(s)

    return render_template_string(PAGE,
        company=config.COMPANY_NAME, site=config.SITE_NAME,
        date=s.get("date", date.today().isoformat()),
        t0=config.SHIFT_START, t1=config.SHIFT_END,
        officer=config.SAFETY_OFFICER,
        now=datetime.now().strftime("%Y-%m-%d %H:%M"),
        td=s.get("total_detections",0), th=s.get("total_hazards",0),
        cr=f"{cr_val:.0f}", compliance_class=cc_cls,
        dd=dd, gd=s.get("ground_detections",0),
        cc=len(s.get("critical_incidents",[])),
        incs=incs, sl=sl, sv=sv, zl=zl, zv=zv, hl=hl, hv=hv,
        zones=zones, mstats=mstats, recs=recs,
    )


@app.route("/pdf")
def pdf():
    from generate_report import ShiftReportGenerator
    s = _summary or load_summary()
    g = ShiftReportGenerator()
    p = g.generate(summary=s)
    return send_file(p, as_attachment=True,
                     download_name=f"shift_report_{s['date']}.pdf")


@app.route("/api/data")
def api_data():
    s = _summary or load_summary()
    out = {k: v for k, v in s.items() if k != "all_incidents"}
    out["incident_count"] = len(s.get("all_incidents", []))
    return jsonify(out)


def _recs(s):
    recs = []
    hc = s.get("hazard_type_counts", {})
    sc = s.get("severity_counts", {})
    zc = s.get("zone_counts", {})

    ppe = hc.get("no_hardhat", 0) + hc.get("no_vest", 0)
    if ppe > 5:
        recs.append({"cls": "urg", "txt": f"PPE non-compliance high ({ppe} violations). Set up mandatory PPE checkpoints at zone entries. Schedule safety briefing for all personnel."})
    elif ppe > 0:
        recs.append({"cls": "hi", "txt": f"{ppe} PPE violation(s) recorded. Issue warnings to repeat offenders. Continue monitoring."})

    fr = hc.get("fall_risk", 0)
    if fr > 0:
        recs.append({"cls": "urg", "txt": f"{fr} fall risk incident(s). Inspect guardrails, nets, and harness points. Consider pausing work at height until reviewed."})

    cr = sc.get("CRITICAL", 0)
    if cr > 0:
        recs.append({"cls": "urg", "txt": f"{cr} critical incident(s). File formal reports and complete root cause analysis within 24 hours."})

    dr = s.get("drone_detections", 0)
    if dr > 0:
        recs.append({"cls": "nrm", "txt": f"Drone surveillance flagged {dr} hazard(s). Aerial coverage working well. Consider expanding patrol to perimeter."})

    hot = [z for z, c in zc.items() if c > 3]
    if hot:
        recs.append({"cls": "hi", "txt": f"High incident zones: {', '.join(hot)}. Add safety personnel and cameras."})

    if not recs:
        recs.append({"cls": "nrm", "txt": "No major concerns this shift. Continue current monitoring."})
    return recs


def main():
    parser = argparse.ArgumentParser(description="Shift Report Dashboard")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    load_summary(demo=args.demo)
    if args.demo:
        print("  Loaded demo data")

    print(f"\n  Dashboard: http://127.0.0.1:{args.port}")
    print(f"  Press Ctrl+C to stop\n")
    app.run(port=args.port, debug=False)


if __name__ == "__main__":
    main()
