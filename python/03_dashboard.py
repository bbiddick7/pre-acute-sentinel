"""
Pre-Acute Sentinel — NHA Dashboard
==================================
Run:    streamlit run python/03_dashboard.py

The "Stoplight" view for the Nursing Home Administrator's morning clinical
huddle. Designed for a tablet — large touch targets, minimal chrome.

Tabs:
    1. Hot List       — Red/Yellow residents, drivers, suggested pathway
    2. Wing View      — risk distribution by wing for HPPD reallocation
    3. Model Health   — daily AUC, alert volume, calibration
"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"

st.set_page_config(
    page_title="Pre-Acute Sentinel",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---- styling ----------------------------------------------------------------
TIER_COLORS = {"Red": "#C0392B", "Yellow": "#E67E22", "Green": "#27AE60"}
TIER_BG = {"Red": "#FCE4E2", "Yellow": "#FCEFE0", "Green": "#E6F4EA"}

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
    "Green": ["No additional action — continue routine care plan"],
}


st.markdown(
    """
    <style>
      .stApp { background-color: #F7F9FB; }
      .big-num { font-size: 3.2rem; font-weight: 700; line-height: 1; }
      .tier-badge { display:inline-block; padding: 6px 14px; border-radius: 999px;
                    font-weight: 600; font-size: 0.95rem; }
      .resident-card { padding: 16px 18px; border-radius: 12px; margin-bottom: 10px;
                       border: 1px solid #E5E7EB; }
      .muted { color: #6B7280; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---- data load --------------------------------------------------------------
@st.cache_data
def load_data():
    risk = pd.read_csv(DATA / "risk_scores.csv")
    fi = pd.read_csv(DATA / "feature_importance.csv")
    return risk, fi


risk, fi = load_data()

# ---- header -----------------------------------------------------------------
left, right = st.columns([3, 1])
with left:
    st.title("🚨 Pre-Acute Sentinel")
    st.caption("Morning clinical huddle — 48-72 hour decline forecast")
with right:
    st.metric("Cohort", len(risk))
    st.caption(f"Refreshed: Tuesday, May 12, 2026 · 06:00")

# ---- KPI strip --------------------------------------------------------------
counts = risk["tier"].value_counts().reindex(["Red", "Yellow", "Green"]).fillna(0).astype(int)

k1, k2, k3, k4 = st.columns(4)
for col, tier in zip((k1, k2, k3), ("Red", "Yellow", "Green")):
    with col:
        st.markdown(
            f"""
            <div class="resident-card" style="background:{TIER_BG[tier]};
                                              border-color:{TIER_COLORS[tier]};">
              <div class="muted">{tier} tier</div>
              <div class="big-num" style="color:{TIER_COLORS[tier]};">
                {counts[tier]}
              </div>
              <div class="muted">residents</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
with k4:
    avg = risk["risk_score"].mean()
    st.markdown(
        f"""
        <div class="resident-card" style="background:white;">
          <div class="muted">Avg. risk score</div>
          <div class="big-num">{avg:.0f}</div>
          <div class="muted">across cohort (1-100)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

tab_hot, tab_wing, tab_model = st.tabs(
    ["🔴  Hot List", "🏥  Wing View", "📊  Model Health"]
)

# ---- HOT LIST ---------------------------------------------------------------
with tab_hot:
    show_yellow = st.toggle("Show Yellow tier too", value=True)
    tiers = ["Red", "Yellow"] if show_yellow else ["Red"]
    hot = risk[risk["tier"].isin(tiers)].copy()

    for _, r in hot.iterrows():
        color = TIER_COLORS[r["tier"]]
        bg = TIER_BG[r["tier"]]
        pathway_items = "".join(f"<li>{p}</li>" for p in PATHWAYS[r["tier"]])
        st.markdown(
            f"""
            <div class="resident-card" style="background:{bg}; border-left: 6px solid {color};">
              <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                  <span class="tier-badge" style="background:{color}; color:white;">
                    {r['tier']} · {r['risk_score']}/100
                  </span>
                  &nbsp;&nbsp;
                  <strong style="font-size:1.15rem;">{r['resident_id']}</strong>
                  <span class="muted"> · {r['age']}{r['sex']} · {r['wing']}</span>
                </div>
                <div class="muted">{'⚠ Actual event in 72h' if r['hospitalized_72h_actual'] else ''}</div>
              </div>
              <div style="margin-top:10px;">
                <strong>Top drivers:</strong>
                <span class="muted">{r['top_drivers']}</span>
              </div>
              <details style="margin-top:8px;">
                <summary><strong>Clinical pathway</strong></summary>
                <ul>{pathway_items}</ul>
              </details>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---- WING VIEW --------------------------------------------------------------
with tab_wing:
    st.subheader("Risk distribution by wing")
    st.caption("Use this to reallocate experienced staff (HPPD) toward the hottest wing.")
    pivot = (
        risk.groupby(["wing", "tier"]).size().reset_index(name="count")
    )
    chart = (
        alt.Chart(pivot)
        .mark_bar()
        .encode(
            x=alt.X("count:Q", title="Residents"),
            y=alt.Y("wing:N", title=None, sort="-x"),
            color=alt.Color(
                "tier:N",
                scale=alt.Scale(
                    domain=["Red", "Yellow", "Green"],
                    range=[TIER_COLORS["Red"], TIER_COLORS["Yellow"], TIER_COLORS["Green"]],
                ),
                legend=alt.Legend(title="Tier"),
            ),
            tooltip=["wing", "tier", "count"],
        )
        .properties(height=260)
    )
    st.altair_chart(chart, use_container_width=True)

    wing_summary = (
        risk.groupby("wing")
        .agg(
            residents=("resident_id", "count"),
            avg_score=("risk_score", "mean"),
            red_count=("tier", lambda s: (s == "Red").sum()),
            yellow_count=("tier", lambda s: (s == "Yellow").sum()),
        )
        .round(1)
        .sort_values("red_count", ascending=False)
    )
    st.dataframe(wing_summary, use_container_width=True)

# ---- MODEL HEALTH -----------------------------------------------------------
with tab_model:
    st.subheader("What the model is paying attention to")
    fi_chart = (
        alt.Chart(fi.head(10))
        .mark_bar(color="#1E40AF")
        .encode(
            x=alt.X("importance:Q", title="Relative importance"),
            y=alt.Y("label:N", sort="-x", title=None),
            tooltip=["label", "importance"],
        )
        .properties(height=320)
    )
    st.altair_chart(fi_chart, use_container_width=True)

    import json

    with (DATA / "model_metrics.json").open() as f:
        m = json.load(f)
    rf_m = m["random_forest"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC (held-out)", rf_m["auc"])
    c2.metric("Precision @ Red", rf_m["precision_at_red"])
    c3.metric("Recall @ Red", rf_m["recall_at_red"])
    c4.metric("Red-tier rate", f"{counts['Red']/len(risk):.0%}")

    st.caption(
        "Reported on synthetic 400-resident cohort. Real EHR data should produce "
        "AUC in the 0.75-0.85 range with 18-24 months of training history."
    )

st.markdown("---")
st.caption(
    "Prototype · Synthetic data · Not for clinical use. "
    "Deploy behind facility SSO and BAA-covered infrastructure before going live."
)
