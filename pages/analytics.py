import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

def render_analytics():
    db = st.session_state.db
    zones = db.get_all_zones()

    st.markdown("""
    <div class="command-header">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <h1 style="color:#F8FAFC; margin:0; font-size:1.8rem; font-weight:800;">
                    📈 HISTORICAL ANALYTICS & EXPORT CENTER
                </h1>
                <p style="color:#94A3B8; margin:4px 0 0 0; font-size:0.88rem;">
                    Deep-dive historical crowd dynamics analytics, multi-factor time series trends, and PDF/CSV export capabilities.
                </p>
            </div>
            <div>
                <span class="badge-safe">REPORTS READY</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --- DATA EXPORT BAR ---
    st.subheader("📥 Data Export Tools")
    e1, e2, e3, e4 = st.columns(4)

    # 1. Risk History CSV
    risk_recs = db.get_risk_records(limit=500, ascending=True)  # chronological for time-series
    df_risk = pd.DataFrame([r.__dict__ for r in risk_recs]) if risk_recs else pd.DataFrame()
    if not df_risk.empty:
        csv_risk = df_risk.to_csv(index=False).encode('utf-8')
        e1.download_button("📄 EXPORT RISK CSV", csv_risk, "crowdnex_risk_history.csv", "text/csv", use_container_width=True)

    # 2. Alerts CSV
    alerts = db.get_alerts(limit=500)
    df_alerts = pd.DataFrame([a.__dict__ for a in alerts]) if alerts else pd.DataFrame()
    if not df_alerts.empty:
        csv_alerts = df_alerts.to_csv(index=False).encode('utf-8')
        e2.download_button("🚨 EXPORT ALERTS CSV", csv_alerts, "crowdnex_alerts.csv", "text/csv", use_container_width=True)

    # 3. System Events CSV
    events = db.get_system_events(limit=500)
    df_events = pd.DataFrame([ev.__dict__ for ev in events]) if events else pd.DataFrame()
    if not df_events.empty:
        csv_events = df_events.to_csv(index=False).encode('utf-8')
        e3.download_button("📜 EXPORT EVENTS CSV", csv_events, "crowdnex_system_events.csv", "text/csv", use_container_width=True)

    # 4. PDF Summary Report Export
    pdf_buffer = BytesIO()
    doc = SimpleDocTemplate(pdf_buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("<b>CROWDNEX - INTELLIGENT CROWD MANAGEMENT REPORT</b>", styles['Heading1']),
        Spacer(1, 12),
        Paragraph(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']),
        Spacer(1, 12),
        Paragraph("<b>Executive Summary:</b> Multimodal crowd monitoring summary report generated from local persistent database.", styles['Normal']),
        Spacer(1, 12)
    ]
    if not df_risk.empty:
        data = [["Time", "Zone ID", "Risk Level", "Score", "Reason"]]
        for _, r in df_risk.tail(10).iloc[::-1].iterrows():  # 10 newest, newest first
            data.append([str(r['timestamp'])[:19], str(r['zone_id']), str(r['risk_level']), f"{r['risk_score']:.0f}", str(r['primary_reason'])[:30]])
        t = Table(data, colWidths=[100, 60, 70, 40, 200])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1E293B")),
            ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
            ('GRID', (0,0), (-1,-1), 0.5, colors.grey)
        ]))
        story.append(t)
    doc.build(story)
    pdf_bytes = pdf_buffer.getvalue()
    e4.download_button("📕 DOWNLOAD PDF REPORT", pdf_bytes, "crowdnex_summary_report.pdf", "application/pdf", use_container_width=True)

    st.markdown("---")

    # --- PLOTLY ANALYTICS CHARTS ---
    st.subheader("📊 Multi-Dimensional Analytics Suite")

    if not zones:
        st.caption("No zones configured; charts show recorded history only.")
    zone_names = {z.id: z.name for z in zones}
    if df_risk.empty:
        st.info("Insufficient observation history recorded for time-series chart rendering. Start monitoring or switch to Demo Mode to populate analytics.")
        return

    df_risk = df_risk.sort_values("id").reset_index(drop=True)
    df_risk["zone"] = df_risk["zone_id"].map(lambda i: f"{zone_names.get(i, i)} ({i})" if i in zone_names else i)
    col_ch1, col_ch2 = st.columns(2)

    with col_ch1:
        st.markdown("#### 1. Zone Risk Scores Over Time")
        fig1 = px.line(df_risk, x="timestamp", y="risk_score", color="zone", title="Risk Score Time-Series Trend")
        fig1.update_layout(paper_bgcolor="#1F2937", plot_bgcolor="#1F2937", font=dict(color="#E2E8F0"))
        st.plotly_chart(fig1, use_container_width=True)

    with col_ch2:
        st.markdown("#### 2. Risk Level Distribution by Zone")
        fig2 = px.histogram(df_risk, x="zone", color="risk_level", title="Risk Level Frequency per Sector")
        fig2.update_layout(paper_bgcolor="#1F2937", plot_bgcolor="#1F2937", font=dict(color="#E2E8F0"))
        st.plotly_chart(fig2, use_container_width=True)

    col_ch3, col_ch4 = st.columns(2)

    with col_ch3:
        st.markdown("#### 3. Counter-Flow vs Movement Abnormality")
        fig3 = px.scatter(df_risk, x="counterflow_score", y="movement_score", color="risk_level", size="risk_score", title="Counter-Flow vs Movement Abnormality")
        fig3.update_layout(paper_bgcolor="#1F2937", plot_bgcolor="#1F2937", font=dict(color="#E2E8F0"))
        st.plotly_chart(fig3, use_container_width=True)

    with col_ch4:
        st.markdown("#### 4. Acoustic Energy vs Density Score")
        fig4 = px.scatter(df_risk, x="density_score", y="audio_score", color="risk_level", title="Density Score vs Acoustic Spike Score")
        fig4.update_layout(paper_bgcolor="#1F2937", plot_bgcolor="#1F2937", font=dict(color="#E2E8F0"))
        st.plotly_chart(fig4, use_container_width=True)
