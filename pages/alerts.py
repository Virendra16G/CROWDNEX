import streamlit as st
import pandas as pd


def render_alerts():
    db = st.session_state.db
    mode = st.session_state.mode
    video_res = st.session_state.get("video_analysis_result")

    st.markdown("""
    <div class="command-header">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <h1 style="color:#F8FAFC; margin:0; font-size:1.8rem; font-weight:800;">
                    🚨 ALERT & INCIDENT MANAGEMENT QUEUE
                </h1>
                <p style="color:#94A3B8; margin:4px 0 0 0; font-size:0.88rem;">
                    Consolidated timeline of high-risk crowd incidents, automated triggers, and operator acknowledgment workflows.
                </p>
            </div>
            <div>
                <span class="badge-high">INCIDENT MONITOR ONLINE</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Filter Bar
    c1, c2 = st.columns(2)
    status_filter = c1.selectbox("Filter by Status:", ["ALL", "ACTIVE", "ACKNOWLEDGED", "RESOLVED"])
    severity_filter = c2.selectbox("Filter by Severity:", ["ALL", "HIGH RISK", "CRITICAL", "WARNING"])

    # If video analysis incidents are present
    if mode == "VIDEO" and video_res and video_res.get("incident_summary", {}).get("events"):
        st.subheader("📹 Video Surveillance Incidents (Deduplicated)")
        video_events = video_res["incident_summary"]["events"]
        
        if severity_filter != "ALL":
            video_events = [e for e in video_events if e.get("severity") == severity_filter]

        if not video_events:
            st.success("✅ No video incidents matching the severity filter.")
        else:
            for idx, ev in enumerate(video_events):
                sev = ev.get("severity", "INFORMATION")
                badge_style = "badge-critical" if sev == "CRITICAL" else ("badge-high" if sev == "HIGH RISK" else "badge-warning")

                st.markdown(f"""
                <div class="crowdnex-card" style="padding:16px 20px; margin-bottom:12px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                        <div style="display:flex; align-items:center; gap:10px;">
                            <span class="{badge_style}">● {sev}</span>
                            <strong style="color:#F8FAFC; font-size:1rem;">{ev.get('event_type', 'INCIDENT')} in {ev.get('zone', 'Sector')}</strong>
                        </div>
                        <div style="color:#60A5FA; font-weight:700; font-size:0.85rem;">
                            ⏱️ {ev.get('start_time', '00:00')} ➔ {ev.get('end_time', '00:00')} ({ev.get('duration_str', '')})
                        </div>
                    </div>
                    <div style="color:#CBD5E1; font-size:0.88rem; margin-top:8px;">
                        {ev.get('reason', 'Event detected during video surveillance audit.')}
                    </div>
                    <div style="color:#94A3B8; font-size:0.78rem; margin-top:4px;">
                        Peak Metric: <strong>{ev.get('peak_val', '-')}</strong> | Sector: <strong>{ev.get('zone_id', 'ALL')}</strong>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin:20px 0;'>", unsafe_allow_html=True)

    # Standard database alerts
    st.subheader("📋 System Database Alerts Queue")
    filter_status = None if status_filter == "ALL" else status_filter
    alerts = db.get_alerts(status=filter_status, limit=100)

    if severity_filter != "ALL":
        alerts = [a for a in alerts if a.severity == severity_filter]

    if not alerts:
        st.success("✅ No alerts match the current filter criteria.")
        return

    for al in alerts:
        status_badge = (
            "<span class='badge-critical'>ACTIVE</span>"
            if al.status == "ACTIVE" else
            ("<span class='badge-warning'>ACKNOWLEDGED</span>"
             if al.status == "ACKNOWLEDGED" else
             "<span class='badge-safe'>RESOLVED</span>")
        )

        with st.expander(f"[{al.severity}] Sector: {al.zone_id} | Score: {al.risk_score:.0f} | Time: {al.timestamp.split('T')[-1][:8]}"):
            st.markdown(f"**Status:** {status_badge}", unsafe_allow_html=True)
            st.markdown(f"**Reason:** {al.message}")

            btn_col1, btn_col2 = st.columns(2)
            if al.status == "ACTIVE":
                if btn_col1.button(f"✔️ ACKNOWLEDGE ALERT #{al.id}", key=f"ack_{al.id}"):
                    db.update_alert_status(al.id, "ACKNOWLEDGED")
                    db.log_event("ALERT", al.zone_id, f"Alert #{al.id} acknowledged by authority.")
                    st.success("Alert acknowledged.")
                    st.rerun()

            if al.status in ["ACTIVE", "ACKNOWLEDGED"]:
                if btn_col2.button(f"✅ RESOLVE ALERT #{al.id}", key=f"res_{al.id}"):
                    db.update_alert_status(al.id, "RESOLVED")
                    db.log_event("ALERT", al.zone_id, f"Alert #{al.id} marked RESOLVED.")
                    st.success("Alert resolved.")
                    st.rerun()
