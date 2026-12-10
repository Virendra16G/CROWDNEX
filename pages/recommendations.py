import streamlit as st
import pandas as pd

def render_recommendations():
    db = st.session_state.db
    recs = db.get_recommendations(limit=50)

    st.title("💡 Tactical Action Recommendations Engine")
    st.caption("AI-assisted decision support guidance generated dynamically based on real-time crowd risk factors.")

    st.info("ℹ️ **DECISION SUPPORT ADVISORY**: Recommendations are decision-support suggestions for human authorities. CrowdNex does not physically execute gate closures or physical barrier control.")

    if not recs:
        st.success("✅ No critical action recommendations at this time. All zones operate normally.")
        return

    st.subheader(f"Active Advisories ({len(recs)} generated recommendations)")

    for r in recs:
        prio = str(r.priority or "").upper()
        p_color = (
            "#EF4444"
            if prio in ("IMMEDIATE", "URGENT", "CRITICAL")
            else ("#F97316" if prio in ("HIGH PRIORITY", "HIGH") else "#3B82F6")
        )
        
        st.markdown(f"""
        <div class="crowdnex-card" style="border-left: 4px solid {p_color};">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <h4 style="margin:0; color:#F8FAFC;">Zone {r.zone_id} — {r.action}</h4>
                <span style="background:{p_color}; color:white; padding:2px 8px; border-radius:12px; font-size:0.75rem; font-weight:bold;">{r.priority} PRIORITY</span>
            </div>
            <p style="color:#94A3B8; margin:8px 0 0 0; font-size:0.85rem;">
                <strong>TRIGGER REASON:</strong> {r.reason}
            </p>
            <div style="color:#64748B; font-size:0.75rem; margin-top:8px;">
                Generated at: {r.timestamp} | Status: <strong>{r.status}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)
