import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


def render_zones():
    db = st.session_state.db
    zones = db.get_all_zones()
    mode = st.session_state.mode
    video_res = st.session_state.get("video_analysis_result")

    st.markdown("""
    <div class="command-header">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <h1 style="color:#F8FAFC; margin:0; font-size:1.8rem; font-weight:800;">
                    📍 ZONE TELEMETRY & MULTIMODAL DIAGNOSTICS
                </h1>
                <p style="color:#94A3B8; margin:4px 0 0 0; font-size:0.88rem;">
                    Deep-dive diagnostic breakdown: crowd density, influx rates, counterflow, and motion turbulence.
                </p>
            </div>
            <div>
                <span class="badge-safe">DIAGNOSTIC ENGINE ACTIVE</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # If in VIDEO mode and video telemetry is loaded
    if mode == "VIDEO" and video_res and video_res.get("zone_telemetry"):
        z_telemetry = video_res["zone_telemetry"]
        zone_ids = [z.get("zone_id") or z.get("id") or f"ZONE_{idx+1}" for idx, z in enumerate(z_telemetry)]
        zone_labels = {
            (z.get("zone_id") or z.get("id") or f"ZONE_{idx+1}"): f"{z.get('zone_name', 'Sector')} ({z.get('zone_id') or z.get('id') or f'ZONE_{idx+1}'})"
            for idx, z in enumerate(z_telemetry)
        }

        selected_zone_id = st.selectbox(
            "Select Target Sector to Inspect:",
            zone_ids,
            index=0,
            format_func=lambda zid: zone_labels.get(zid, zid),
        )
        z = next(
            (item for item in z_telemetry if (item.get("zone_id") or item.get("id")) == selected_zone_id),
            z_telemetry[0],
        )

        p_cnt = z.get("peak_people", z.get("people_count", 0))
        cap = max(0, int(z.get("capacity", 100)))
        utilization = z.get("peak_utilization", z.get("utilization", 0.0))
        density = z.get("density_ppm2", 0.0)
        r_score = z.get("risk_score", 0.0)
        r_level = z.get("risk_level", "SAFE")
        guards_assigned = z.get("recommended_guards", 1)

        # 4 KPI Cards
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Peak Occupancy</div>
            <div class="kpi-value" style="color:#60A5FA;">{p_cnt} <span style="font-size:1rem; color:#94A3B8;">/ {cap}</span></div>
            <div class="kpi-subtitle">{utilization:.1f}% Capacity Utilized</div>
        </div>
        """, unsafe_allow_html=True)

        c2.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Crowd Density</div>
            <div class="kpi-value" style="color:#A78BFA;">{density:.2f}</div>
            <div class="kpi-subtitle">Persons per m²</div>
        </div>
        """, unsafe_allow_html=True)

        c3.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Sector Risk Score</div>
            <div class="kpi-value" style="color:{'#EF4444' if r_score>=75 else ('#F97316' if r_score>=50 else '#10B981')};">{r_score:.0f}</div>
            <div class="kpi-subtitle">Score / 100</div>
        </div>
        """, unsafe_allow_html=True)

        c4.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Guards Assigned</div>
            <div class="kpi-value" style="color:#38BDF8;">{guards_assigned}</div>
            <div class="kpi-subtitle">{z.get('allocation_reason', 'Sector defense')}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

        col_charts, col_breakdown = st.columns([7, 5])

        with col_charts:
            st.subheader("📊 Sector Occupancy vs Capacity")
            df_comp = pd.DataFrame([{
                "Metric": "Current Peak Occupancy",
                "Count": p_cnt
            }, {
                "Metric": "Maximum Safe Capacity",
                "Count": cap
            }])
            fig_bar = px.bar(
                df_comp, x="Metric", y="Count", color="Metric",
                color_discrete_map={"Current Peak Occupancy": "#38BDF8", "Maximum Safe Capacity": "#64748B"},
                title=f"{z['zone_name']} Capacity vs Actual Crowd"
            )
            fig_bar.update_layout(
                paper_bgcolor="rgba(15, 23, 42, 0.65)",
                plot_bgcolor="rgba(15, 23, 42, 0.3)",
                font=dict(color="#E2E8F0"),
                height=320,
                margin=dict(l=30, r=20, t=50, b=40)
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_breakdown:
            st.subheader("🎯 Multimodal Risk Factor Contribution")
            df_factors = pd.DataFrame([
                {"Factor": "Density Util %", "Score": min(100.0, utilization)},
                {"Factor": "Counterflow", "Score": z.get("counterflow_score", 0.0)},
                {"Factor": "Turbulence", "Score": z.get("abnormal_score", 0.0)},
                {"Factor": "Composite Risk", "Score": r_score}
            ])
            fig_f = px.bar(
                df_factors, x="Factor", y="Score", color="Score",
                color_continuous_scale="Reds", title="Component Risk Metrics (0-100)"
            )
            fig_f.update_layout(
                paper_bgcolor="rgba(15, 23, 42, 0.65)",
                plot_bgcolor="rgba(15, 23, 42, 0.3)",
                font=dict(color="#E2E8F0"),
                yaxis=dict(range=[0, 105], gridcolor="rgba(255,255,255,0.06)"),
                height=320,
                margin=dict(l=30, r=20, t=50, b=40)
            )
            st.plotly_chart(fig_f, use_container_width=True)

        return

    # Standard database zone inspection fallback
    if not zones:
        st.warning("No zones defined in facility database. Switch to Video Mode to discover zones automatically.")
        return

    selected_zone_id = st.selectbox("Select Target Zone:", [z.id for z in zones], format_func=lambda x: f"{x} - {next(z.name for z in zones if z.id == x)}")
    zone = next(z for z in zones if z.id == selected_zone_id)

    risk_records = db.get_risk_records(zone_id=selected_zone_id, limit=1)
    observations = db.get_recent_observations(selected_zone_id, limit=30)

    latest_risk = risk_records[0] if risk_records else None
    latest_obs = observations[-1] if observations else None

    p_cnt = latest_obs.people_count if latest_obs else 0
    utilization = (p_cnt / zone.capacity * 100) if zone.capacity > 0 else 0.0
    density = latest_obs.density if latest_obs else 0.0
    r_score = latest_risk.risk_score if latest_risk else 0.0
    r_level = latest_risk.risk_level if latest_risk else "SAFE"

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Occupancy Count</div>
        <div class="kpi-value" style="color:#60A5FA;">{p_cnt} <span style="font-size:1rem; color:#94A3B8;">/ {zone.capacity}</span></div>
        <div class="kpi-subtitle">{utilization:.1f}% Capacity Utilized</div>
    </div>
    """, unsafe_allow_html=True)

    c2.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Crowd Density</div>
        <div class="kpi-value" style="color:#A78BFA;">{density:.2f}</div>
        <div class="kpi-subtitle">Persons per m²</div>
    </div>
    """, unsafe_allow_html=True)

    c3.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Risk Score</div>
        <div class="kpi-value" style="color:{'#EF4444' if r_score>=75 else ('#F97316' if r_score>=50 else '#10B981')};">{r_score:.0f}</div>
        <div class="kpi-subtitle">Score / 100</div>
    </div>
    """, unsafe_allow_html=True)

    c4.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Classification</div>
        <div class="kpi-value" style="font-size:1.5rem; color:#F8FAFC;">{r_level}</div>
        <div class="kpi-subtitle">Current Status</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    col_charts, col_breakdown = st.columns([7, 5])

    with col_charts:
        st.subheader("📈 Time-Series Occupancy & Density Trend")
        if observations:
            df_obs = pd.DataFrame([{
                "Time": o.timestamp.split("T")[-1][:8],
                "People Count": o.people_count,
                "Density": o.density,
                "Sound Intensity": o.sound_intensity
            } for o in observations])

            fig = px.line(df_obs, x="Time", y=["People Count", "Sound Intensity"], title=f"Zone {zone.id} Occupancy Trend")
            fig.update_layout(
                paper_bgcolor="rgba(15, 23, 42, 0.65)",
                plot_bgcolor="rgba(15, 23, 42, 0.3)",
                font=dict(color="#E2E8F0"),
                height=320,
                margin=dict(l=30, r=20, t=50, b=40)
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No time-series data logged yet for this zone.")

    with col_breakdown:
        st.subheader("🎯 Multimodal Risk Factor Contribution")
        if latest_risk:
            df_factors = pd.DataFrame([
                {"Factor": "Density", "Score": latest_risk.density_score},
                {"Factor": "Rate of Influx", "Score": latest_risk.density_change_score},
                {"Factor": "Motion Abnormality", "Score": latest_risk.movement_score},
                {"Factor": "Counterflow", "Score": latest_risk.counterflow_score},
                {"Factor": "Audio Spike", "Score": latest_risk.audio_score}
            ])
            fig_bar = px.bar(df_factors, x="Factor", y="Score", color="Score", color_continuous_scale="Reds", title="Component Risk Scores (0-100)")
            fig_bar.update_layout(
                paper_bgcolor="rgba(15, 23, 42, 0.65)",
                plot_bgcolor="rgba(15, 23, 42, 0.3)",
                font=dict(color="#E2E8F0"),
                yaxis=dict(range=[0, 105], gridcolor="rgba(255,255,255,0.06)"),
                height=320,
                margin=dict(l=30, r=20, t=50, b=40)
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            st.markdown(f"**Primary Diagnostic Reason:**\n> {latest_risk.primary_reason}")
