"""
Pre-Acute Sentinel — Static HTML Dashboard Generator
====================================================
Builds a single self-contained HTML file the NHA can open on any tablet without
running a Python server. Same Hot List data as the Streamlit version.

Run:    python python/04_build_static_dashboard.py
Output: data/sentinel_dashboard.html
"""

from pathlib import Path
import json
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"

risk = pd.read_csv(DATA / "risk_scores.csv")
fi = pd.read_csv(DATA / "feature_importance.csv")
with (DATA / "model_metrics.json").open() as f:
    metrics = json.load(f)

counts = risk["tier"].value_counts().to_dict()
for t in ("Red", "Yellow", "Green"):
    counts.setdefault(t, 0)

wing_summary = (
    risk.groupby("wing")
    .agg(residents=("resident_id", "count"),
         avg_score=("risk_score", "mean"),
         red_count=("tier", lambda s: (s == "Red").sum()),
         yellow_count=("tier", lambda s: (s == "Yellow").sum()))
    .round(1)
    .sort_values("red_count", ascending=False)
    .reset_index()
)

PATHWAYS = {
    "Red": [
        "Bedside RN assessment within 1 hour",
        "Repeat vitals q4h × 24h",
        "Notify Medical Director / on-call",
        "Consider in-house labs (CBC, BMP, UA)",
        "Treat-in-place evaluation before any transfer",
    ],
    "Yellow": [
        "RN check-in within shift",
        "Vital re-check in 6–8 hours",
        "Flag to next shift in handoff",
        "Watch for new NLP keyword triggers",
    ],
}

TIER_COLOR = {"Red": "#C0392B", "Yellow": "#E67E22", "Green": "#27AE60"}
TIER_BG = {"Red": "#FCE4E2", "Yellow": "#FCEFE0", "Green": "#E6F4EA"}


def card(tier, label, n):
    return f"""
    <div class="kpi" style="background:{TIER_BG[tier]};border-color:{TIER_COLOR[tier]}">
      <div class="kpi-label">{label}</div>
      <div class="kpi-num" style="color:{TIER_COLOR[tier]}">{n}</div>
      <div class="kpi-sub">residents</div>
    </div>"""


def resident_row(r):
    color = TIER_COLOR[r["tier"]]
    bg = TIER_BG[r["tier"]]
    pathway_html = "".join(f"<li>{p}</li>" for p in PATHWAYS.get(r["tier"], []))
    actual = "<span class='actual'>⚠ Actual event in 72h</span>" if r["hospitalized_72h_actual"] else ""
    return f"""
    <div class="resident" style="background:{bg};border-left:6px solid {color}">
      <div class="resident-head">
        <div>
          <span class="badge" style="background:{color}">{r['tier']} · {r['risk_score']}/100</span>
          <strong class="rid">{r['resident_id']}</strong>
          <span class="muted">· {r['age']}{r['sex']} · {r['wing']}</span>
        </div>
        {actual}
      </div>
      <div class="drivers"><strong>Top drivers:</strong> <span class="muted">{r['top_drivers']}</span></div>
      <details><summary>Clinical pathway</summary><ul>{pathway_html}</ul></details>
    </div>"""


hot = risk[risk["tier"].isin(["Red", "Yellow"])]
hot_html = "\n".join(resident_row(r) for _, r in hot.iterrows())

# Feature importance bars
max_imp = fi["importance"].max()
fi_html = "\n".join(
    f'<div class="fi-row"><div class="fi-label">{row["label"]}</div>'
    f'<div class="fi-bar-wrap"><div class="fi-bar" style="width:{100*row["importance"]/max_imp:.1f}%"></div></div>'
    f'<div class="fi-val">{row["importance"]:.3f}</div></div>'
    for _, row in fi.head(10).iterrows()
)

# Wing summary table
wing_rows = "\n".join(
    f"<tr><td>{w.wing}</td><td>{w.residents}</td><td>{w.avg_score:.1f}</td>"
    f"<td style='color:{TIER_COLOR['Red']};font-weight:600'>{w.red_count}</td>"
    f"<td style='color:{TIER_COLOR['Yellow']};font-weight:600'>{w.yellow_count}</td></tr>"
    for w in wing_summary.itertuples()
)

rf_m = metrics["random_forest"]

html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pre-Acute Sentinel</title>
<style>
  :root {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ margin:0; background:#F7F9FB; color:#1F2937; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; padding: 24px; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; margin-bottom:18px; }}
  h1 {{ margin:0; font-size: 1.9rem; }}
  .sub {{ color:#6B7280; font-size:0.95rem; }}
  .kpis {{ display:grid; grid-template-columns: repeat(4, 1fr); gap:14px; margin-bottom:24px; }}
  .kpi {{ padding:18px; border-radius:12px; border:1px solid #E5E7EB; }}
  .kpi-label {{ color:#6B7280; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi-num {{ font-size:3rem; font-weight:700; line-height:1.05; margin-top:4px; }}
  .kpi-sub {{ color:#6B7280; font-size:0.9rem; }}
  .tabs {{ display:flex; gap:6px; border-bottom:1px solid #E5E7EB; margin-bottom:18px; }}
  .tab {{ padding:10px 18px; cursor:pointer; border-radius:8px 8px 0 0; font-weight:500; color:#6B7280; }}
  .tab.active {{ background:white; color:#1F2937; border:1px solid #E5E7EB; border-bottom:1px solid white; margin-bottom:-1px; }}
  .panel {{ display:none; }}
  .panel.active {{ display:block; }}
  .resident {{ padding:14px 16px; border-radius:10px; border:1px solid #E5E7EB; margin-bottom:10px; }}
  .resident-head {{ display:flex; justify-content:space-between; align-items:center; }}
  .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; color:white;
            font-weight:600; font-size:0.85rem; margin-right:10px; }}
  .rid {{ font-size:1.1rem; }}
  .muted {{ color:#6B7280; font-size:0.9rem; }}
  .drivers {{ margin-top:8px; }}
  .actual {{ color:#374151; font-size:0.85rem; font-style:italic; }}
  details {{ margin-top:8px; }}
  summary {{ cursor:pointer; font-weight:600; color:#374151; }}
  .fi-row {{ display:grid; grid-template-columns: 240px 1fr 60px; gap:10px; align-items:center;
             padding:6px 0; }}
  .fi-label {{ color:#374151; font-size:0.95rem; }}
  .fi-bar-wrap {{ background:#E5E7EB; border-radius:4px; height:14px; }}
  .fi-bar {{ background:#1E40AF; height:100%; border-radius:4px; }}
  .fi-val {{ font-family:monospace; color:#6B7280; font-size:0.85rem; text-align:right; }}
  table {{ width:100%; border-collapse:collapse; margin-top:10px; background:white; border-radius:8px; overflow:hidden; }}
  th, td {{ padding:10px 14px; text-align:left; border-bottom:1px solid #E5E7EB; }}
  th {{ background:#F3F4F6; font-size:0.85rem; color:#6B7280; text-transform:uppercase; letter-spacing:0.04em; }}
  .metrics-grid {{ display:grid; grid-template-columns: repeat(4,1fr); gap:14px; margin:18px 0; }}
  .metric-card {{ background:white; padding:14px; border-radius:10px; border:1px solid #E5E7EB; }}
  .metric-card .v {{ font-size:1.7rem; font-weight:700; }}
  footer {{ margin-top:32px; padding-top:18px; border-top:1px solid #E5E7EB;
            color:#6B7280; font-size:0.85rem; }}
</style>
</head><body>
<div class="wrap">

<header>
  <div>
    <h1>🚨 Pre-Acute Sentinel</h1>
    <div class="sub">Morning clinical huddle — 48–72 hour decline forecast</div>
  </div>
  <div class="sub">Cohort: <strong>{len(risk)}</strong> · Refreshed Tue May 12, 2026 · 06:00</div>
</header>

<div class="kpis">
  {card("Red", "Red tier", counts["Red"])}
  {card("Yellow", "Yellow tier", counts["Yellow"])}
  {card("Green", "Green tier", counts["Green"])}
  <div class="kpi" style="background:white">
    <div class="kpi-label">Avg risk score</div>
    <div class="kpi-num">{risk['risk_score'].mean():.0f}</div>
    <div class="kpi-sub">across cohort (1-100)</div>
  </div>
</div>

<div class="tabs">
  <div class="tab active" data-tab="hot">🔴 Hot List</div>
  <div class="tab" data-tab="wing">🏥 Wing View</div>
  <div class="tab" data-tab="model">📊 Model Health</div>
</div>

<div class="panel active" id="hot">
  {hot_html}
</div>

<div class="panel" id="wing">
  <h3>Risk distribution by wing</h3>
  <p class="muted">Use this to reallocate experienced staff (HPPD) toward the hottest wing.</p>
  <table>
    <thead><tr><th>Wing</th><th>Residents</th><th>Avg Score</th><th>Red</th><th>Yellow</th></tr></thead>
    <tbody>{wing_rows}</tbody>
  </table>
</div>

<div class="panel" id="model">
  <h3>What the model is paying attention to</h3>
  {fi_html}
  <div class="metrics-grid">
    <div class="metric-card"><div class="muted">AUC (held-out)</div><div class="v">{rf_m['auc']}</div></div>
    <div class="metric-card"><div class="muted">Precision @ Red</div><div class="v">{rf_m['precision_at_red']}</div></div>
    <div class="metric-card"><div class="muted">Recall @ Red</div><div class="v">{rf_m['recall_at_red']}</div></div>
    <div class="metric-card"><div class="muted">Red-tier rate</div><div class="v">{counts['Red']/len(risk):.0%}</div></div>
  </div>
  <p class="muted">Reported on synthetic 400-resident cohort. Real EHR data should produce
  AUC in the 0.75–0.85 range with 18–24 months of training history.</p>
</div>

<footer>
  Prototype · Synthetic data · Not for clinical use.
  Deploy behind facility SSO and BAA-covered infrastructure before going live.
</footer>

</div>
<script>
  document.querySelectorAll('.tab').forEach(t => {{
    t.addEventListener('click', () => {{
      document.querySelectorAll('.tab').forEach(x => x.classList.remove('active'));
      document.querySelectorAll('.panel').forEach(x => x.classList.remove('active'));
      t.classList.add('active');
      document.getElementById(t.dataset.tab).classList.add('active');
    }});
  }});
</script>
</body></html>"""

out = DATA / "sentinel_dashboard.html"
out.write_text(html)
print(f"Wrote dashboard → {out}")
print(f"Open in any browser. Size: {len(html):,} chars")
