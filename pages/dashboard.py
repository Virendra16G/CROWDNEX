import streamlit as st
import datetime
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from src.decision.guard_allocator import allocate_guards
from src.decision.recommendations import generate_action_recommendations
from src.database.models import Observation, Alert, Recommendation, SystemEvent
from src.simulation.demo_engine import DemoSimulationEngine


def render_dashboard():
    db = st.session_state.db
    risk_engine = st.session_state.risk_engine
    rec_mon = st.session_state.recovery_monitor
    demo = st.session_state.demo_engine
    facility = db.get_facility()
    zones = db.get_all_zones()
    guards = db.get_all_guards()
    mode = st.session_state.mode
    video_res = st.session_state.get("video_analysis_result")

    # =========================================================================
    # 1. TOP COMMAND CENTER HEADER
    # =========================================================================
    if mode == "VIDEO":
        mode_badge = "<span style='background:rgba(59,130,246,0.2); border:1px solid #3B82F6; color:#93C5FD; padding:3px 10px; border-radius:6px; font-weight:700;'>● VIDEO ANALYSIS</span>"
    elif mode == "DEMO":
        mode_badge = "<span style='background:rgba(245,158,11,0.2); border:1px solid #F59E0B; color:#FCD34D; padding:3px 10px; border-radius:6px; font-weight:700;'>● DEMO SIMULATION</span>"
    else:
        mode_badge = "<span style='background:rgba(16,185,129,0.2); border:1px solid #10B981; color:#6EE7B7; padding:3px 10px; border-radius:6px; font-weight:700;'>● LIVE CAMERA</span>"

    fac_name = facility.name if facility else "Central Surveillance Complex"
    clock_str = datetime.datetime.now().strftime('%H:%M:%S')

    st.markdown(f"""
    <div class="command-header">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
            <div>
                <h1 style="color:#F8FAFC; margin:0; font-size:1.8rem; font-weight:800; letter-spacing:-0.02em;">
                    🛡️ CROWDNEX COMMAND CENTER
                </h1>
                <p style="color:#94A3B8; margin:4px 0 0 0; font-size:0.88rem;">
                    Facility: <strong>{fac_name}</strong> | Operating Mode: {mode_badge} | Telemetry Engine: <span style="color:#10B981; font-weight:bold;">ONLINE</span>
                </p>
            </div>
            <div style="text-align:right;">
                <div style="color:#94A3B8; font-size:0.75rem; text-transform:uppercase; letter-spacing:0.05em;">SYSTEM CLOCK</div>
                <div style="color:#60A5FA; font-size:1.25rem; font-weight:800; letter-spacing:0.02em;">{clock_str} UTC</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # =========================================================================
    # 2. VIDEO MODE: DISPLAY UPLOADED VIDEO TELEMETRY OR CALLOUT
    # =========================================================================
    if mode == "VIDEO":
        if video_res:
            # Video telemetry is available!
            meta = video_res.get("video_metadata", {})
            st.markdown(f"""
            <div style="background:linear-gradient(135deg, rgba(30,58,138,0.25) 0%, rgba(15,23,42,0.6) 100%); border:1px solid rgba(96,165,250,0.3); border-radius:14px; padding:16px 22px; margin-bottom:20px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                    <span style="font-size:0.78rem; font-weight:700; color:#60A5FA; text-transform:uppercase; letter-spacing:0.05em;">
                        📹 ACTIVE VIDEO TELEMETRY LOADED
                    </span>
                    <div style="font-size:1.15rem; font-weight:800; color:#F8FAFC; margin-top:2px;">
                        {meta.get('filename', 'Surveillance Video')} ({meta.get('duration_str', '00:00')})
                    </div>
                    <div style="font-size:0.82rem; color:#94A3B8;">
                        Total Frames: {meta.get('total_frames', 0):,} @ {meta.get('fps', 0)} FPS | Highest Risk Sector: <strong>{video_res.get('highest_risk_zone', '-')}</strong>
                    </div>
                </div>
                <div style="display:flex; gap:10px; align-items:center;">
                    <span class="{'badge-safe' if video_res.get('overall_risk_level') == 'SAFE' else ('badge-warning' if video_res.get('overall_risk_level') == 'WARNING' else 'badge-critical')}">
                        ● {video_res.get('overall_risk_level', 'SAFE')} ({video_res.get('overall_risk', 0):.0f}/100)
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # 5-Metric Hero Cards
            st.markdown("<p style='font-size:0.75rem; font-weight:700; color:#94A3B8; text-transform:uppercase; margin-bottom:6px;'>VIDEO SURVEILLANCE TELEMETRY</p>", unsafe_allow_html=True)
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">👥 Peak Crowd</div>
                <div class="kpi-value" style="color:#F87171;">{video_res.get('peak_people', 0)}</div>
                <div class="kpi-subtitle">Max concurrent</div>
            </div>
            """, unsafe_allow_html=True)

            k2.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">📊 Average Count</div>
                <div class="kpi-value" style="color:#60A5FA;">{video_res.get('average_people', 0)}</div>
                <div class="kpi-subtitle">Mean occupancy</div>
            </div>
            """, unsafe_allow_html=True)

            k3.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">🆔 Unique Persons</div>
                <div class="kpi-value" style="color:#A78BFA;">{video_res.get('unique_people', 0)}</div>
                <div class="kpi-subtitle">Total tracked</div>
            </div>
            """, unsafe_allow_html=True)

            k4.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">🔻 Min Occupancy</div>
                <div class="kpi-value" style="color:#34D399;">{video_res.get('min_people', 0)}</div>
                <div class="kpi-subtitle">Baseline count</div>
            </div>
            """, unsafe_allow_html=True)

            g_alloc = video_res.get("guard_allocation", {})
            k5.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">👮 Guards Deployed</div>
                <div class="kpi-value" style="color:#38BDF8;">{g_alloc.get('allocated_guards', 0)} / {g_alloc.get('total_available_guards', 10)}</div>
                <div class="kpi-subtitle">Budget compliant</div>
            </div>
            """, unsafe_allow_html=True)

            inc_count = len(video_res.get("incident_summary", {}).get("events", []))
            k6.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">🚨 Incidents</div>
                <div class="kpi-value" style="color:{'#EF4444' if inc_count>0 else '#10B981'};">{inc_count}</div>
                <div class="kpi-subtitle">Deduplicated</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

            # Zone Risk Charts & Inspector
            col_chart, col_inspector = st.columns([7, 5])

            with col_chart:
                st.subheader("🗺️ Discovered Sectors Risk & Occupancy")
                z_tel = video_res.get("zone_telemetry", [])
                if z_tel:
                    df_zt = pd.DataFrame(z_tel)
                    df_zt["zone_label"] = df_zt.apply(
                        lambda r: f"{r.get('zone_name', '')} ({r.get('zone_id', '')})", axis=1
                    )
                    color_map = {"SAFE": "#10B981", "WARNING": "#F59E0B", "HIGH RISK": "#F97316", "CRITICAL": "#EF4444"}
                    
                    fig = px.bar(
                        df_zt,
                        x="zone_label",
                        y="risk_score",
                        color="risk_level",
                        color_discrete_map=color_map,
                        text="risk_score",
                        hover_data=["zone_name", "peak_people", "capacity", "peak_utilization", "recommended_guards"],
                        title="Peak Risk Score per Sector"
                    )
                    fig.update_layout(
                        paper_bgcolor="rgba(15, 23, 42, 0.65)",
                        plot_bgcolor="rgba(15, 23, 42, 0.3)",
                        font=dict(color="#E2E8F0"),
                        yaxis=dict(range=[0, 105], gridcolor="rgba(255,255,255,0.06)"),
                        xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
                        height=360,
                        margin=dict(l=30, r=20, t=50, b=40)
                    )
                    st.plotly_chart(fig, use_container_width=True)

            with col_inspector:
                st.subheader("🔍 Sector Diagnostics & Guard Allocation")
                z_tel = video_res.get("zone_telemetry", [])
                if z_tel:
                    z_ids = [z.get("zone_id", z.get("zone_name")) for z in z_tel]
                    z_label = {z.get("zone_id", z.get("zone_name")): f"{z.get('zone_name', '')} ({z.get('zone_id', '')})" for z in z_tel}
                    chosen_z_id = st.selectbox("Inspect Sector:", z_ids, index=0, format_func=lambda x: z_label.get(x, x))
                    chosen_z = next((z for z in z_tel if z.get("zone_id", z.get("zone_name")) == chosen_z_id), z_tel[0])
                    chosen_z_name = chosen_z.get("zone_name", chosen_z_id)
                    
                    z_lvl = chosen_z.get("risk_level", "SAFE")
                    z_badge = "badge-safe" if z_lvl == "SAFE" else ("badge-warning" if z_lvl == "WARNING" else "badge-critical")

                    st.markdown(f"""
                    <div class="crowdnex-card" style="padding:18px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <h3 style="margin:0; color:#F8FAFC; font-size:1.15rem;">{chosen_z['zone_name']}</h3>
                            <span class="{z_badge}">● {z_lvl}</span>
                        </div>
                        <hr style="border-color:rgba(255,255,255,0.08); margin:10px 0;">
                        <div style="font-size:0.8rem; color:#94A3B8;">SECURITY GUARD ALLOCATION:</div>
                        <div style="background:rgba(30,41,59,0.7); padding:10px 14px; border-radius:8px; margin:6px 0 12px 0; border:1px solid rgba(255,255,255,0.06);">
                            <span style="color:#60A5FA; font-weight:700; font-size:1.1rem;">
                                👮 {chosen_z.get('recommended_guards', 1)} Guards Assigned
                            </span>
                            <div style="font-size:0.82rem; color:#CBD5E1; margin-top:2px;">
                                {chosen_z.get('allocation_reason', 'Standard sector coverage')}
                            </div>
                        </div>
                        <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; font-size:0.82rem;">
                            <div>Peak People: <strong>{chosen_z.get('peak_people', 0)} / {chosen_z.get('capacity', 100)}</strong></div>
                            <div>Capacity Util: <strong>{chosen_z.get('peak_utilization', 0):.1f}%</strong></div>
                            <div>Crowd Density: <strong>{chosen_z.get('density_ppm2', 0):.2f} ppl/m²</strong></div>
                            <div>Counterflow Score: <strong>{chosen_z.get('counterflow_score', 0):.0f}/100</strong></div>
                            <div>Turbulence Score: <strong>{chosen_z.get('abnormal_score', 0):.0f}/100</strong></div>
                            <div>Risk Score: <strong style="color:#60A5FA;">{chosen_z.get('risk_score', 0):.0f}/100</strong></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            # Quick Navigation Buttons
            nav_col1, nav_col2, nav_col3 = st.columns(3)
            if nav_col1.button("🎥 Inspect Video Frames & Scrubbing", use_container_width=True):
                st.session_state.current_page = "Live Monitoring"
                st.rerun()
            if nav_col2.button("👮 View Guard Deployment Matrix", use_container_width=True):
                st.session_state.current_page = "Guards"
                st.rerun()
            if nav_col3.button("🚨 View Incident & Alert Queue", use_container_width=True):
                st.session_state.current_page = "Alerts"
                st.rerun()

        else:
            # No video analysis run yet
            st.markdown("""
            <div class="crowdnex-card" style="padding:40px 24px; text-align:center; margin-top:10px;">
                <div style="font-size:3.5rem; margin-bottom:12px;">📹</div>
                <h2 style="color:#F8FAFC; margin-bottom:8px; font-size:1.6rem; font-weight:800;">
                    Video Surveillance Analysis Mode
                </h2>
                <p style="color:#94A3B8; font-size:0.95rem; max-width:620px; margin:0 auto 20px auto; line-height:1.6;">
                    Analyze any uploaded surveillance CCTV video across 100% of its duration using YOLOv8 object detection, ByteTrack tracking, dynamic sector discovery, and proportional security guard allocation.
                </p>
            </div>
            """, unsafe_allow_html=True)

            col_btn1, col_btn2, col_btn3 = st.columns([3, 6, 3])
            with col_btn2:
                if st.button("🚀 GO TO VIDEO AI STUDIO TO UPLOAD VIDEO", type="primary", use_container_width=True):
                    st.session_state.current_page = "Live Monitoring"
                    st.rerun()

        return

    # =========================================================================
    # 3. DEMO SIMULATION OR LIVE CAMERA MODE
    # =========================================================================
    if not zones:
        st.info("No zones are configured. Add zones under 'Zone Diagnostics' or 'Facility Setup' to start monitoring.")
        return

    zone_telemetries = {}
    if mode == "DEMO":
        zone_telemetries = demo.step()

    # Calculate zone risk records
    zone_risks = []
    total_people = 0

    # Query live backend if in LIVE mode
    live_backend_data = None
    if mode != "DEMO":
        try:
            import urllib.request, json
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open("http://127.0.0.1:8000/api/live/metrics", timeout=0.8) as res:
                live_backend_data = json.loads(res.read().decode())
        except Exception:
            live_backend_data = None

    live_zones_map = {z_item["zone_id"]: z_item for z_item in (live_backend_data.get("zones", []) if live_backend_data else [])}

    for z in zones:
        if mode == "DEMO" and z.id in zone_telemetries:
            t = zone_telemetries[z.id]
            p_cnt = t["people_count"]
            rate = t["rate_of_change"]
            abnormal = t["abnormal_score"]
            c_flow = t["counterflow_ratio"]
            audio_lvl = t["audio_level"]
            audio_spk = t["is_audio_spike"]
        elif live_backend_data and z.id in live_zones_map:
            lz = live_zones_map[z.id]
            p_cnt = lz.get("people_count", 0)
            rate = 0.0
            abnormal = lz.get("abnormal_movement_score", 0.0)
            c_flow = lz.get("counterflow_ratio", 0.0)
            aud = live_backend_data.get("audio", {})
            audio_lvl = aud.get("audio_level", 0.0)
            audio_spk = aud.get("is_spike", False)
        else:
            obs_list = db.get_recent_observations(z.id, limit=2)
            p_cnt = obs_list[-1].people_count if obs_list else 0
            rate = obs_list[-1].density_change if obs_list else 0.0
            abnormal = 0.0
            c_flow = 0.0
            audio_lvl = 0.0
            audio_spk = False

        total_people += p_cnt

        rr = risk_engine.evaluate_zone_risk(
            zone_id=z.id,
            people_count=p_cnt,
            capacity=z.capacity,
            rate_of_change=rate,
            abnormal_score=abnormal,
            counterflow_ratio=c_flow,
            audio_level=audio_lvl,
            is_audio_spike=audio_spk
        )

        effective_level, rec_msg, rec_progress = rec_mon.update_zone(rr)
        rr.risk_level = effective_level
        zone_risks.append(rr)

        db.add_observation(Observation(
            zone_id=z.id,
            people_count=p_cnt,
            density=p_cnt / z.area if z.area > 0 else 0.0,
            density_change=rate,
            movement_score=abnormal,
            counterflow_ratio=c_flow,
            abnormal_movement=abnormal > 50.0,
            sound_intensity=audio_lvl
        ))
        db.add_risk_record(rr)

        if effective_level in ["HIGH RISK", "CRITICAL"]:
            # Check ALL active alerts (not just the newest few) to avoid duplicates
            if not db.has_active_alert(z.id, effective_level):
                db.add_alert(Alert(
                    zone_id=z.id,
                    severity=effective_level,
                    risk_score=rr.risk_score,
                    message=f"Zone {z.name} reached {effective_level}: {rr.primary_reason}",
                    status="ACTIVE"
                ))
                recs = generate_action_recommendations(rr)
                for r in recs:
                    db.add_recommendation(r)

    # Demo Scenario Selector if in DEMO Mode
    if mode == "DEMO":
        with st.expander("🎮 **DEMO SIMULATION SCENARIO CONTROLLER**", expanded=True):
            st.caption("Select a pre-configured crowd scenario to test the early warning system and dynamic guard allocations:")
            cols = st.columns(4)
            for idx, sc_name in enumerate(DemoSimulationEngine.SCENARIOS):
                col_idx = idx % 4
                is_active = demo.active_scenario == sc_name
                btn_label = f"▶ {sc_name}" if not is_active else f"🟢 {sc_name}"
                if cols[col_idx].button(btn_label, key=f"sc_btn_{idx}", use_container_width=True):
                    demo.set_scenario(sc_name)
                    st.rerun()

            st.markdown(f"**Active Scenario:** `<span style='color:#60A5FA; font-weight:bold;'>{demo.active_scenario}</span>`", unsafe_allow_html=True)

    # KPI Row
    high_count = sum(1 for r in zone_risks if r.risk_level == "HIGH RISK")
    crit_count = sum(1 for r in zone_risks if r.risk_level == "CRITICAL")
    active_alerts = len(db.get_alerts(status="ACTIVE", limit=None))
    avail_guards = len([g for g in guards if g.status == "AVAILABLE"])

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Total People</div>
        <div class="kpi-value">{total_people:,}</div>
        <div class="kpi-subtitle">Concurrent</div>
    </div>
    """, unsafe_allow_html=True)

    k2.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Active Zones</div>
        <div class="kpi-value">{len(zones)}</div>
        <div class="kpi-subtitle">Monitored</div>
    </div>
    """, unsafe_allow_html=True)

    k3.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">High Risk</div>
        <div class="kpi-value" style="color:{'#FB923C' if high_count>0 else '#F8FAFC'};">{high_count}</div>
        <div class="kpi-subtitle">Warning</div>
    </div>
    """, unsafe_allow_html=True)

    k4.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Critical</div>
        <div class="kpi-value" style="color:{'#F87171' if crit_count>0 else '#F8FAFC'};">{crit_count}</div>
        <div class="kpi-subtitle">Intervention</div>
    </div>
    """, unsafe_allow_html=True)

    k5.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Active Alerts</div>
        <div class="kpi-value" style="color:{'#EF4444' if active_alerts>0 else '#10B981'};">{active_alerts}</div>
        <div class="kpi-subtitle">In queue</div>
    </div>
    """, unsafe_allow_html=True)

    k6.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Guards Ready</div>
        <div class="kpi-value" style="color:#60A5FA;">{avail_guards} / {len(guards)}</div>
        <div class="kpi-subtitle">Available</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # Zone Map & Inspector
    col_map, col_details = st.columns([7, 5])

    with col_map:
        st.subheader("🗺️ Facility Zone Map & Telemetry")
        map_records = []
        risk_map_lookup = {r.zone_id: r for r in zone_risks}
        
        for z in zones:
            r = risk_map_lookup.get(z.id)
            score = r.risk_score if r else 0.0
            level = r.risk_level if r else "SAFE"
            if z.id in zone_telemetries:
                p_cnt = zone_telemetries[z.id]["people_count"]
            elif live_backend_data and z.id in live_zones_map:
                p_cnt = live_zones_map[z.id].get("people_count", 0)
            else:
                obs_list = db.get_recent_observations(z.id, limit=1)
                p_cnt = obs_list[-1].people_count if obs_list else 0

            map_records.append({
                "Zone ID": z.id,
                "Zone Name": z.name,
                "Zone": f"{z.name} ({z.id})",
                "Capacity": z.capacity,
                "People Count": p_cnt,
                "Utilization (%)": round((p_cnt / z.capacity) * 100, 1) if z.capacity > 0 else 0.0,
                "Risk Score": round(score, 1),
                "Risk Level": level
            })

        df_map = pd.DataFrame(map_records)
        color_map = {
            "SAFE": "#10B981",
            "WARNING": "#F59E0B",
            "HIGH RISK": "#F97316",
            "CRITICAL": "#EF4444",
            "RECOVERY": "#3B82F6"
        }

        fig = px.bar(
            df_map,
            x="Zone",
            y="Risk Score",
            color="Risk Level",
            color_discrete_map=color_map,
            hover_data=["Zone Name", "People Count", "Capacity", "Utilization (%)"],
            text="Risk Score",
            title="Real-Time Zone Risk Scores"
        )
        fig.update_layout(
            paper_bgcolor="rgba(15, 23, 42, 0.65)",
            plot_bgcolor="rgba(15, 23, 42, 0.3)",
            font=dict(color="#E2E8F0"),
            yaxis=dict(range=[0, 105], gridcolor="rgba(255,255,255,0.06)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
            height=360,
            margin=dict(l=30, r=20, t=50, b=40)
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_details:
        st.subheader("🔍 Zone Inspector & Diagnostics")
        selected_zone_id = st.selectbox(
            "Select Zone to Inspect:",
            [z.id for z in zones],
            format_func=lambda x: f"{x} - {next(z.name for z in zones if z.id == x)}"
        )
        
        selected_zone = next(z for z in zones if z.id == selected_zone_id)
        selected_risk = next((r for r in zone_risks if r.zone_id == selected_zone_id), None)
        
        if selected_risk:
            lvl = selected_risk.risk_level
            badge_class = "badge-safe"
            if lvl == "WARNING": badge_class = "badge-warning"
            elif lvl == "HIGH RISK": badge_class = "badge-high"
            elif lvl == "CRITICAL": badge_class = "badge-critical"

            st.markdown(f"""
            <div class="crowdnex-card" style="padding:18px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h3 style="margin:0; color:#F8FAFC; font-size:1.15rem;">{selected_zone.name}</h3>
                    <span class="{badge_class}">● {lvl}</span>
                </div>
                <hr style="border-color:rgba(255,255,255,0.08); margin:10px 0;">
                <p style="color:#94A3B8; font-size:0.8rem; margin-bottom:4px;"><strong>PRIMARY DIAGNOSTIC CAUSE:</strong></p>
                <div style="background:rgba(15,23,42,0.7); padding:10px 14px; border-radius:8px; border-left:3px solid #3B82F6; color:#E2E8F0; font-size:0.85rem;">
                    "{selected_risk.primary_reason}"
                </div>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; font-size:0.82rem; margin-top:12px;">
                    <div>Density Score: <strong>{selected_risk.density_score:.0f}/100</strong></div>
                    <div>Δ Influx Rate: <strong>{selected_risk.density_change_score:.0f}/100</strong></div>
                    <div>Turbulence: <strong>{selected_risk.movement_score:.0f}/100</strong></div>
                    <div>Counter-flow: <strong>{selected_risk.counterflow_score:.0f}/100</strong></div>
                    <div>Acoustic Energy: <strong>{selected_risk.audio_score:.0f}/100</strong></div>
                    <div>Overall Score: <strong style="color:#60A5FA;">{selected_risk.risk_score:.0f}/100</strong></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
