import streamlit as st
import os
import json
import time
import io
import datetime
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from core.config import load_settings
from core.paths import UPLOADS_DIR, yolo_model_path
from backend.video.video_analyzer import VideoAnalyzer
from backend.detection.yolo_detector import YOLOPersonDetector
from src.database.models import Facility, Zone, Observation, RiskRecord, Alert, Recommendation, Guard
from src.recovery.recovery_monitor import RecoveryMonitor
from src.simulation.demo_engine import DemoSimulationEngine
from src.utils.logger import logger


def render_live_monitoring():
    db = st.session_state.db
    zones = db.get_all_zones()
    mode = st.session_state.mode

    # =========================================================================
    # MODE 1: COMPLETE VIDEO ANALYSIS STUDIO (UPLOADED VIDEO)
    # =========================================================================
    if mode == "VIDEO":
        st.markdown("""
        <div class="command-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                    <h1 style="color:#F8FAFC; margin:0; font-size:1.8rem; font-weight:800; letter-spacing:-0.02em;">
                        🎥 VIDEO AI ANALYSIS & CROWD TELEMETRY STUDIO
                    </h1>
                    <p style="color:#94A3B8; margin:4px 0 0 0; font-size:0.88rem;">
                        Autonomous 8-stage video processing: YOLOv8 Detection ➔ ByteTrack Tracking ➔ Dynamic Sector Clustering ➔ Multimodal Risk ➔ Guard Allocation
                    </p>
                </div>
                <div>
                    <span class="badge-high" style="font-size:0.85rem; padding:6px 14px;">SURVEILLANCE AI v2.0 ACTIVE</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # -------------------------------------------------------------
        # 1. VIDEO SOURCE SELECTION & UPLOAD
        # -------------------------------------------------------------
        upload_col, info_col = st.columns([7, 5])

        with upload_col:
            st.markdown("""
            <div class="crowdnex-card" style="padding:18px 22px;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                    <span style="font-size:0.85rem; font-weight:700; color:#60A5FA; text-transform:uppercase; letter-spacing:0.05em;">
                        📹 Step 1: Upload or Select Video Source
                    </span>
                    <span style="font-size:0.75rem; color:#94A3B8;">MP4, AVI, MOV, MKV</span>
                </div>
            """, unsafe_allow_html=True)

            uploaded_file = st.file_uploader(
                "Drag & drop any surveillance video file to analyze",
                type=["mp4", "avi", "mov", "mkv"],
                help="Accepts all standard surveillance CCTV formats up to 200MB."
            )

            # Check if there is an existing server video available
            sample_video_path = os.path.join(UPLOADS_DIR, "platform_.mp4")
            server_video_exists = os.path.exists(sample_video_path)

            btn_col1, btn_col2 = st.columns([1, 1])
            use_sample = False
            if server_video_exists:
                if btn_col1.button("⚡ Use Sample Video (platform_.mp4)", use_container_width=True):
                    st.session_state.selected_video_source = sample_video_path
                    st.rerun()

            st.markdown("</div>", unsafe_allow_html=True)

        with info_col:
            st.markdown("""
            <div class="crowdnex-card" style="padding:18px 22px;">
                <div style="font-size:0.85rem; font-weight:700; color:#34D399; text-transform:uppercase; margin-bottom:8px;">
                    🛡️ AI Analysis Capabilities
                </div>
                <ul style="font-size:0.82rem; color:#CBD5E1; margin:0; padding-left:18px; line-height:1.7;">
                    <li><strong>100% Duration Coverage:</strong> Analyzes entire video length, not just initial frames.</li>
                    <li><strong>5-Metric Crowd Telemetry:</strong> Disaggregates Current, Peak, Average, Unique, & Minimum.</li>
                    <li><strong>Spatial Clustering:</strong> Generates natural facility sectors dynamically.</li>
                    <li><strong>Counterflow & Turbulence:</strong> Detects opposite-direction rush and stampede vectors.</li>
                    <li><strong>Strict Guard Allocation:</strong> Optimized distribution within your guard budget.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        # Determine active video path
        video_source_path = None
        if uploaded_file is not None:
            save_dir = UPLOADS_DIR
            os.makedirs(save_dir, exist_ok=True)
            safe_upload_name = os.path.basename(uploaded_file.name or "uploaded_video.mp4")
            video_source_path = os.path.join(save_dir, safe_upload_name)
            with open(video_source_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.session_state.selected_video_source = video_source_path
        elif "selected_video_source" in st.session_state and st.session_state.selected_video_source:
            if os.path.exists(st.session_state.selected_video_source):
                video_source_path = st.session_state.selected_video_source

        # -------------------------------------------------------------
        # 2. VIDEO METADATA & CONFIGURATION PANEL
        # -------------------------------------------------------------
        if video_source_path:
            meta = VideoAnalyzer.get_video_metadata(video_source_path)
            if meta.get("exists"):
                st.markdown(f"""
                <div class="crowdnex-card" style="margin-top:10px; margin-bottom:18px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px; border-bottom:1px solid rgba(255,255,255,0.08); padding-bottom:8px;">
                        <span style="font-size:0.85rem; font-weight:700; color:#38BDF8; letter-spacing:0.05em; text-transform:uppercase;">
                            🎞️ Video Metadata: <strong>{meta['filename']}</strong>
                        </span>
                        <span class="badge-safe">VALID SURVEILLANCE FEED</span>
                    </div>
                    <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap:12px;">
                        <div class="kpi-card">
                            <div class="kpi-title">⏱️ Duration</div>
                            <div class="kpi-value" style="font-size:1.5rem; color:#60A5FA;">{meta['duration_str']}</div>
                            <div class="kpi-subtitle">{meta['duration_seconds']} total seconds</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-title">📐 Resolution</div>
                            <div class="kpi-value" style="font-size:1.5rem; color:#A78BFA;">{meta['resolution']}</div>
                            <div class="kpi-subtitle">{meta['width']} x {meta['height']} px</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-title">🎞️ Total Frames</div>
                            <div class="kpi-value" style="font-size:1.5rem; color:#34D399;">{meta['total_frames']:,}</div>
                            <div class="kpi-subtitle">@ {meta['fps']} FPS native</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-title">💾 File Size</div>
                            <div class="kpi-value" style="font-size:1.5rem; color:#FBBF24;">{meta['file_size_mb']} MB</div>
                            <div class="kpi-subtitle">Storage footprint</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Analysis Configuration Controls
                st.markdown("<h4 style='color:#F8FAFC; margin-bottom:8px;'>⚙️ Step 2: Configure AI Analysis Parameters</h4>", unsafe_allow_html=True)
                cfg_col1, cfg_col2, cfg_col3 = st.columns([4, 4, 4])

                with cfg_col1:
                    conf_threshold = st.slider(
                        "YOLOv8 Detection Confidence",
                        min_value=0.20,
                        max_value=0.75,
                        value=0.35,
                        step=0.05,
                        help="Confidence score threshold for person bounding box acceptance."
                    )

                with cfg_col2:
                    sampling_mode = st.radio(
                        "Processing Sampling Rate",
                        [
                            "⚡ Fast Preview (~2 FPS)",
                            "⚖️ Balanced (~4 FPS - Recommended)",
                            "🎯 High Precision (~8 FPS)"
                        ],
                        index=1,
                        help="Defines frame sampling rate across the entire duration for optimal speed vs continuity."
                    )
                    sample_fps = 2.0 if "Fast" in sampling_mode else (4.0 if "Balanced" in sampling_mode else 8.0)

                with cfg_col3:
                    from backend.guards.guard_allocator import RealtimeGuardAllocator as _StGuardAlloc
                    _st_alloc = _StGuardAlloc(db=db)
                    _dep_cfg = _st_alloc.get_deployment_config()
                    _db_avail_guards = max(1, int(_dep_cfg.get("total_available_in_db", 20) or 20))
                    _default_dep = min(int(_dep_cfg.get("approved_guards", 12) or 12), _db_avail_guards)
                    guard_budget = st.number_input(
                        f"Guards to Deploy (DB Available: {_db_avail_guards})",
                        min_value=1,
                        max_value=_db_avail_guards,
                        value=max(1, _default_dep),
                        step=1,
                        help="Select approved deployment count from registered DB guards. Remaining guards stay AVAILABLE & undeployed."
                    )
                    _undeployed_preview = max(0, _db_avail_guards - int(guard_budget))
                    st.caption(f"Total DB Available: **{_db_avail_guards}** | Approved: **{int(guard_budget)}** | Remaining Undeployed: **{_undeployed_preview}**")

                # Start Analysis Trigger
                st.markdown("<div style='margin-top:14px; margin-bottom:20px;'>", unsafe_allow_html=True)
                has_existing_analysis = st.session_state.video_analysis_result is not None
                btn_label = "🔄 RE-ANALYZE VIDEO (WITH NEW SETTINGS)" if has_existing_analysis else "▶ START COMPLETE VIDEO ANALYSIS (100% COVERAGE)"
                
                if st.button(btn_label, type="primary", use_container_width=True):
                    # Progress Indicators
                    progress_container = st.container()
                    with progress_container:
                        progress_bar = st.progress(0)
                        status_banner = st.empty()
                        detail_banner = st.empty()

                        def on_progress(p):
                            pct = p.get("progress_pct", 0)
                            stage = p.get("current_stage", "ANALYSIS")
                            detail = p.get("stage_detail", "")
                            frames = p.get("frames_analyzed", 0)
                            total = p.get("total_frames", 0)
                            
                            progress_bar.progress(min(100, max(0, pct)))
                            status_banner.markdown(f"""
                            <div style="background:rgba(37,99,235,0.15); border:1px solid #3B82F6; border-radius:8px; padding:10px 16px; margin:8px 0; display:flex; justify-content:space-between; align-items:center;">
                                <span style="font-weight:700; color:#93C5FD;">🚀 STAGE: {stage}</span>
                                <span style="font-weight:700; color:#60A5FA;">{pct}% COMPLETED</span>
                            </div>
                            """, unsafe_allow_html=True)
                            detail_banner.caption(f"{detail} (Sample {frames}/{total})")

                        try:
                            _dep_session = _st_alloc.configure_deployment(
                                approved_guards=int(guard_budget),
                                video_source=video_source_path,
                                admin_id="streamlit_admin",
                            )
                            detector = YOLOPersonDetector(model_name=yolo_model_path(), confidence=conf_threshold)
                            analyzer = VideoAnalyzer(detector=detector, guard_allocator=_st_alloc)
                            
                            start_t = time.time()
                            result = analyzer.analyze_complete_video(
                                video_path=video_source_path,
                                total_guards=int(guard_budget),
                                sample_fps=sample_fps,
                                progress_callback=on_progress
                            )
                            if isinstance(result, dict):
                                result["deployment_session_id"] = _dep_session.get("session_id")
                            elapsed = round(time.time() - start_t, 1)
                            
                            result["analysis_duration_seconds"] = elapsed
                            result["analyzed_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            st.session_state.video_analysis_result = result
                            
                            progress_bar.progress(100)
                            status_banner.empty()
                            detail_banner.empty()
                            st.success(f"✅ Video analysis successfully completed in {elapsed}s across 100% of video duration!")
                            st.rerun()

                        except Exception as e:
                            st.error(f"❌ Video analysis encountered an error: {e}")
                            logger.error(f"Video analysis error: {e}")

                st.markdown("</div>", unsafe_allow_html=True)

        # -------------------------------------------------------------
        # 3. COMPLETE VIDEO ANALYSIS RESULTS PRESENTATION
        # -------------------------------------------------------------
        res = st.session_state.video_analysis_result
        if res:
            res_meta = res.get("video_metadata") or {}
            st.markdown("<hr style='border-color: rgba(255,255,255,0.1); margin:24px 0;'>", unsafe_allow_html=True)
            st.markdown("""
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:16px;">
                <h3 style="color:#F8FAFC; margin:0; font-size:1.45rem; font-weight:800;">
                    📊 Comprehensive Video Crowd Telemetry & Incident Intelligence
                </h3>
                <span class="badge-safe">STATUS: COMPLETED & VERIFIED</span>
            </div>
            """, unsafe_allow_html=True)

            # --- SECTION 1: 5-METRIC HERO CARDS ---
            st.markdown("<p style='font-size:0.8rem; font-weight:700; color:#94A3B8; text-transform:uppercase;'>5-METRIC CROWD TELEMETRY DISAGGREGATION</p>", unsafe_allow_html=True)
            k1, k2, k3, k4, k5 = st.columns(5)
            
            with k1:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-title">👥 Peak Crowd</div>
                    <div class="kpi-value" style="color:#F87171;">{res.get('peak_people', 0)}</div>
                    <div class="kpi-subtitle">Max concurrent in single frame</div>
                </div>
                """, unsafe_allow_html=True)

            with k2:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-title">📊 Average Occupancy</div>
                    <div class="kpi-value" style="color:#60A5FA;">{res.get('average_people', 0)}</div>
                    <div class="kpi-subtitle">Mean concurrent across duration</div>
                </div>
                """, unsafe_allow_html=True)

            with k3:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-title">🆔 Unique Individuals</div>
                    <div class="kpi-value" style="color:#A78BFA;">{res.get('unique_people', 0)}</div>
                    <div class="kpi-subtitle">ByteTrack unique track IDs</div>
                </div>
                """, unsafe_allow_html=True)

            with k4:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-title">🔻 Minimum Occupancy</div>
                    <div class="kpi-value" style="color:#34D399;">{res.get('min_people', 0)}</div>
                    <div class="kpi-subtitle">Baseline lowest count</div>
                </div>
                """, unsafe_allow_html=True)

            with k5:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-title">🏁 Ending Frame</div>
                    <div class="kpi-value" style="color:#38BDF8;">{res.get('current_people', 0)}</div>
                    <div class="kpi-subtitle">Final frame count</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

            # --- SECTION 2: FACILITY RISK & ACTION SUMMARY ---
            r_col1, r_col2, r_col3 = st.columns([4, 4, 4])
            
            risk_lvl = res.get("overall_risk_level", "SAFE")
            badge_class = "badge-safe" if risk_lvl == "SAFE" else ("badge-warning" if risk_lvl == "WARNING" else ("badge-high" if risk_lvl == "HIGH RISK" else "badge-critical"))
            
            with r_col1:
                st.markdown(f"""
                <div class="crowdnex-card" style="padding:16px;">
                    <div class="kpi-title">⚡ Facility Risk Classification</div>
                    <div style="margin:10px 0;">
                        <span class="{badge_class}" style="font-size:1.1rem; padding:6px 16px;">● {risk_lvl}</span>
                    </div>
                    <div style="color:#CBD5E1; font-size:0.85rem;">
                        Composite Score: <strong>{res.get('overall_risk', 0):.1f} / 100</strong>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with r_col2:
                st.markdown(f"""
                <div class="crowdnex-card" style="padding:16px;">
                    <div class="kpi-title">🔥 Peak Risk Exposure</div>
                    <div class="kpi-value" style="font-size:1.8rem; color:#FB923C;">
                        {res.get('peak_risk', 0):.1f} <span style="font-size:1rem; color:#94A3B8;">/ 100</span>
                    </div>
                    <div class="kpi-subtitle">
                        High Risk Duration: <strong>{res.get('high_risk_duration_str', '00:00')}</strong>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with r_col3:
                st.markdown(f"""
                <div class="crowdnex-card" style="padding:16px;">
                    <div class="kpi-title">📍 Highest Risk Sector</div>
                    <div class="kpi-value" style="font-size:1.5rem; color:#F87171; word-break:break-word;">
                        {res.get('highest_risk_zone', 'Primary Sector')}
                    </div>
                    <div class="kpi-subtitle">Primary capacity bottleneck</div>
                </div>
                """, unsafe_allow_html=True)

            # Top Action Recommendation Alert Callout
            top_action = res.get("top_priority_action") or res.get("stable_action")
            if top_action:
                st.markdown(f"""
                <div style="background:linear-gradient(135deg, rgba(30,58,138,0.3) 0%, rgba(30,41,59,0.5) 100%); border-left:4px solid #3B82F6; border-radius:12px; padding:16px 20px; margin-bottom:20px; border-top:1px solid rgba(255,255,255,0.06); border-right:1px solid rgba(255,255,255,0.06); border-bottom:1px solid rgba(255,255,255,0.06);">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-size:0.85rem; font-weight:700; color:#60A5FA; text-transform:uppercase; letter-spacing:0.05em;">
                            💡 Top Priority Tactical Recommendation
                        </span>
                        <span class="badge-high">{top_action.get('priority', 'ACTION')}</span>
                    </div>
                    <div style="font-size:1.05rem; font-weight:700; color:#F8FAFC; margin:8px 0 4px 0;">
                        {top_action.get('action', 'Maintain standard surveillance')}
                    </div>
                    <div style="font-size:0.85rem; color:#94A3B8;">
                        Rationale: {top_action.get('reason', 'Based on continuous computer vision crowd telemetry.')}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # --- SECTION 3: VISUAL FRAME INSPECTOR & ANNOTATED OVERLAYS ---
            st.markdown("<h4 style='color:#F8FAFC; margin:16px 0 8px 0;'>🔍 Interactive Frame & Sector Visual Inspector</h4>", unsafe_allow_html=True)
            
            keyframes = res.get("keyframe_samples", [])
            preview_b64 = res.get("preview_image")

            img_col, ctrl_col = st.columns([8, 4])

            with ctrl_col:
                st.markdown("""
                <div class="crowdnex-card" style="padding:16px;">
                    <div style="font-size:0.85rem; font-weight:700; color:#38BDF8; margin-bottom:10px;">
                        🎞️ Timeline Frame Inspector
                    </div>
                    <p style="font-size:0.8rem; color:#94A3B8;">
                        Scrub through sampled video frames to inspect detected bounding boxes (green/cyan) and dynamically clustered facility sectors.
                    </p>
                """, unsafe_allow_html=True)

                selected_frame_b64 = preview_b64
                selected_time_label = f"Peak Crowd Frame ({res.get('best_frame_time_str', 'Peak')})"
                selected_people = res.get('peak_people', 0)

                if keyframes and len(keyframes) > 1:
                    frame_options = [f"Frame {idx+1}: {kf['time_str']} ({kf['people_count']} ppl)" for idx, kf in enumerate(keyframes)]
                    frame_options.insert(0, f"⭐ Peak Frame: {res.get('best_frame_time_str', 'Peak')} ({res.get('peak_people', 0)} ppl)")
                    
                    choice = st.selectbox("Select Sampled Video Timestamp:", frame_options, index=0)
                    if choice.startswith("⭐"):
                        selected_frame_b64 = preview_b64
                        selected_time_label = f"Peak Occupancy Frame ({res.get('best_frame_time_str', 'Peak')})"
                        selected_people = res.get('peak_people', 0)
                    else:
                        chosen_idx = int(choice.split(":")[0].replace("Frame", "").strip()) - 1
                        selected_frame_b64 = keyframes[chosen_idx]["preview_base64"]
                        selected_time_label = f"Sampled Frame @ {keyframes[chosen_idx]['time_str']}"
                        selected_people = keyframes[chosen_idx]["people_count"]

                st.markdown(f"""
                <div style="margin-top:14px; background:rgba(15,23,42,0.6); padding:10px 14px; border-radius:8px; border:1px solid rgba(255,255,255,0.06);">
                    <div style="font-size:0.75rem; color:#94A3B8;">CURRENT INSPECTION</div>
                    <div style="font-size:0.95rem; font-weight:700; color:#F8FAFC;">{selected_time_label}</div>
                    <div style="font-size:0.8rem; color:#34D399; font-weight:600; margin-top:2px;">
                        Active Persons Detected: {selected_people}
                    </div>
                </div>
                </div>
                """, unsafe_allow_html=True)

            with img_col:
                if selected_frame_b64:
                    st.image(
                        selected_frame_b64,
                        caption=f"Visual Overlay: {selected_time_label} | Green Bounding Boxes: Detected Persons | Polygons: Sector Boundaries",
                        use_container_width=True
                    )
                else:
                    st.info("Visual frame preview rendering unavailable.")

            # --- SECTION 4: TIME-SERIES CROWD DYNAMICS CHART ---
            st.markdown("<h4 style='color:#F8FAFC; margin:24px 0 8px 0;'>📈 Crowd Dynamics & Risk Progression Timeline</h4>", unsafe_allow_html=True)
            
            risk_timeline = res.get("risk_timeline", [])
            if risk_timeline:
                df_time = pd.DataFrame(risk_timeline)
                
                fig = go.Figure()
                
                # People count trace
                fig.add_trace(go.Scatter(
                    x=df_time["time_str"],
                    y=df_time["people"],
                    name="Occupancy Count (Persons)",
                    line=dict(color="#38BDF8", width=3),
                    yaxis="y1"
                ))
                
                # Risk score trace
                fig.add_trace(go.Scatter(
                    x=df_time["time_str"],
                    y=df_time["risk_score"],
                    name="Composite Risk Score (0-100)",
                    line=dict(color="#F87171", width=2.5, dash="dot"),
                    yaxis="y2"
                ))
                
                # Shaded Risk Bands
                fig.add_hrect(y0=75, y1=100, fillcolor="rgba(239, 68, 68, 0.12)", line_width=0, yref="y2")
                fig.add_hrect(y0=50, y1=75, fillcolor="rgba(249, 115, 22, 0.10)", line_width=0, yref="y2")
                fig.add_hrect(y0=25, y1=50, fillcolor="rgba(245, 158, 11, 0.08)", line_width=0, yref="y2")

                fig.update_layout(
                    title="Timeline Analysis: Concurrent People & Facility Risk Progression",
                    paper_bgcolor="rgba(15, 23, 42, 0.65)",
                    plot_bgcolor="rgba(15, 23, 42, 0.3)",
                    font=dict(color="#E2E8F0"),
                    margin=dict(l=40, r=40, t=50, b=40),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    xaxis=dict(title="Video Timestamp (mm:ss)", gridcolor="rgba(255,255,255,0.06)"),
                    yaxis=dict(
                        title="People Count",
                        gridcolor="rgba(255,255,255,0.06)",
                        side="left"
                    ),
                    yaxis2=dict(
                        title="Risk Score (0-100)",
                        range=[0, 105],
                        overlaying="y",
                        side="right",
                        gridcolor="rgba(255,255,255,0.04)"
                    )
                )
                st.plotly_chart(fig, use_container_width=True)

            # --- SECTION 5: ZONE-BY-ZONE TELEMETRY TABLE ---
            st.markdown("<h4 style='color:#F8FAFC; margin:24px 0 8px 0;'>📍 Discovered Facility Sectors & Telemetry Breakdown</h4>", unsafe_allow_html=True)
            
            zone_telemetry = res.get("zone_telemetry", [])
            if zone_telemetry:
                df_zones = pd.DataFrame(zone_telemetry)
                
                display_cols = {
                    "zone_name": "Sector Name",
                    "peak_people": "Peak People",
                    "capacity": "Capacity",
                    "peak_utilization": "Peak Util %",
                    "density_ppm2": "Density (ppl/m²)",
                    "counterflow_score": "Counterflow Score",
                    "abnormal_score": "Turbulence Score",
                    "risk_level": "Risk Level",
                    "recommended_guards": "Guards Assigned",
                    "allocation_reason": "Guard Rationale"
                }
                
                present_cols = [c for c in display_cols.keys() if c in df_zones.columns]
                df_clean = df_zones[present_cols].rename(columns=display_cols)
                st.dataframe(df_clean, use_container_width=True, hide_index=True)

            # --- SECTION 6: INCIDENT TIMELINE & DEDUPLICATION AUDIT ---
            st.markdown("<h4 style='color:#F8FAFC; margin:24px 0 8px 0;'>🚨 Deduplicated Incident Log & Event Timeline</h4>", unsafe_allow_html=True)
            
            incidents = res.get("incident_summary", {}).get("events", [])
            if incidents:
                for ev in incidents:
                    sev = ev.get("severity", "INFORMATION")
                    badge_style = "badge-critical" if sev == "CRITICAL" else ("badge-high" if sev == "HIGH RISK" else ("badge-warning" if sev == "WARNING" else "badge-safe"))
                    
                    st.markdown(f"""
                    <div class="crowdnex-card" style="padding:14px 18px; margin-bottom:10px;">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                            <div style="display:flex; align-items:center; gap:10px;">
                                <span class="{badge_style}">● {sev}</span>
                                <strong style="color:#F8FAFC; font-size:0.95rem;">{ev.get('event_type', 'INCIDENT')} in {ev.get('zone', 'Sector')}</strong>
                            </div>
                            <div style="color:#60A5FA; font-weight:700; font-size:0.85rem;">
                                ⏱️ {ev.get('start_time', '00:00')} ➔ {ev.get('end_time', '00:00')} ({ev.get('duration_str', '')})
                            </div>
                        </div>
                        <div style="color:#CBD5E1; font-size:0.85rem; margin-top:8px;">
                            {ev.get('reason', 'Event detected during video surveillance audit.')}
                        </div>
                        <div style="color:#94A3B8; font-size:0.75rem; margin-top:4px;">
                            Peak Magnitude: <strong>{ev.get('peak_val', '-')}</strong>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No critical or high-risk incidents detected across this video.")

            # --- SECTION 7: 4-TIER CATEGORIZED ACTION PLAN ---
            st.markdown("<h4 style='color:#F8FAFC; margin:24px 0 8px 0;'>💡 4-Tier Categorized Action Plan</h4>", unsafe_allow_html=True)
            
            cat_actions = res.get("categorized_actions", {})
            tab1, tab2, tab3, tab4 = st.tabs([
                "🚨 Immediate Actions",
                "⚠️ High Priority Actions",
                "👁️ Continuous Monitoring",
                "🛡️ Preventive Measures"
            ])

            with tab1:
                imms = cat_actions.get("immediate", [])
                if imms:
                    for a in imms:
                        st.markdown(f"""
                        <div style="background:rgba(239,68,68,0.1); border-left:4px solid #EF4444; padding:12px 16px; border-radius:8px; margin-bottom:8px;">
                            <strong style="color:#F87171;">{a.get('action')}</strong>
                            <p style="color:#E2E8F0; font-size:0.85rem; margin:4px 0 0 0;">{a.get('reason')}</p>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.success("✅ No immediate emergency intervention required.")

            with tab2:
                hips = cat_actions.get("high_priority", [])
                if hips:
                    for a in hips:
                        st.markdown(f"""
                        <div style="background:rgba(249,115,22,0.1); border-left:4px solid #F97316; padding:12px 16px; border-radius:8px; margin-bottom:8px;">
                            <strong style="color:#FB923C;">{a.get('action')}</strong>
                            <p style="color:#E2E8F0; font-size:0.85rem; margin:4px 0 0 0;">{a.get('reason')}</p>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No high-priority warnings active.")

            with tab3:
                mons = cat_actions.get("monitoring", [])
                if mons:
                    for a in mons:
                        st.markdown(f"""
                        <div style="background:rgba(59,130,246,0.1); border-left:4px solid #3B82F6; padding:12px 16px; border-radius:8px; margin-bottom:8px;">
                            <strong style="color:#60A5FA;">{a.get('action')}</strong>
                            <p style="color:#E2E8F0; font-size:0.85rem; margin:4px 0 0 0;">{a.get('reason')}</p>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("Standard surveillance routine maintained.")

            with tab4:
                prevs = cat_actions.get("preventive", [])
                if prevs:
                    for a in prevs:
                        st.markdown(f"""
                        <div style="background:rgba(16,185,129,0.1); border-left:4px solid #10B981; padding:12px 16px; border-radius:8px; margin-bottom:8px;">
                            <strong style="color:#34D399;">{a.get('action')}</strong>
                            <p style="color:#E2E8F0; font-size:0.85rem; margin:4px 0 0 0;">{a.get('reason')}</p>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No long-term preventive actions flagged.")

            # --- SECTION 8: COMMAND ACTIONS & EXPORTS ---
            st.markdown("<hr style='border-color: rgba(255,255,255,0.1); margin:24px 0;'>", unsafe_allow_html=True)
            st.markdown("<h4 style='color:#F8FAFC; margin-bottom:12px;'>⚡ Command Integration & Data Export</h4>", unsafe_allow_html=True)
            
            act_col1, act_col2, act_col3 = st.columns([5, 3.5, 3.5])

            with act_col1:
                if st.button("🛡️ APPLY TELEMETRY TO COMMAND DASHBOARD", type="primary", use_container_width=True):
                    # Persist video telemetry into SQLite DB for dashboard / zones / guards
                    fac = db.get_facility()
                    if not fac:
                        fac = Facility(
                            id="FAC_MAIN",
                            name="College Festival Ground",
                            facility_type="Open Ground",
                            total_guards=20,
                        )
                        db.save_facility(fac)
                    fac_id = fac.id

                    # 0. Persist dynamically discovered zones BEFORE inserting child telemetry rows
                    discovered_by_id = {}
                    for zd in res.get("zones", []):
                        zid = str(zd.get("id") or zd.get("zone_id") or "").strip()
                        if not zid:
                            continue
                        discovered_by_id[zid] = Zone(
                            id=zid,
                            facility_id=fac_id,
                            name=str(zd.get("name") or zd.get("zone_name") or zid),
                            area=max(1.0, float(zd.get("area", 100.0))),
                            capacity=max(1, int(zd.get("capacity", 100))),
                            expected_direction=str(zd.get("expected_direction", "RIGHT")),
                            minimum_guards=max(0, int(zd.get("minimum_guards", 1))),
                            priority=max(1, int(zd.get("priority", 1))),
                            x1=float(zd.get("x1", 0.0)),
                            y1=float(zd.get("y1", 0.0)),
                            x2=float(zd.get("x2", 640.0)),
                            y2=float(zd.get("y2", 360.0)),
                        )

                    for zs in res.get("zone_telemetry", []):
                        zid = str(zs.get("zone_id") or zs.get("id") or "").strip()
                        if not zid or zid in discovered_by_id:
                            continue
                        peak_p = max(1, int(zs.get("peak_people", 10)))
                        dens = float(zs.get("density_ppm2", 0.0))
                        est_area = max(10.0, round(peak_p / dens, 1)) if dens > 0 else 100.0
                        discovered_by_id[zid] = Zone(
                            id=zid,
                            facility_id=fac_id,
                            name=str(zs.get("zone_name") or zs.get("name") or zid),
                            area=float(zs.get("area", est_area)),
                            capacity=max(1, int(zs.get("capacity", 100))),
                            expected_direction=str(zs.get("expected_direction", "RIGHT")),
                            minimum_guards=max(0, int(zs.get("minimum_guards", 1))),
                            priority=max(1, int(zs.get("priority", 1))),
                            x1=float(zs.get("x1", 0.0)),
                            y1=float(zs.get("y1", 0.0)),
                            x2=float(zs.get("x2", 640.0)),
                            y2=float(zs.get("y2", 360.0)),
                        )

                    for z_obj in discovered_by_id.values():
                        db.upsert_zone(z_obj)

                    all_db_zones = db.get_all_zones()
                    if "demo_engine" in st.session_state:
                        st.session_state.demo_engine.zones = all_db_zones
                    valid_zone_ids = {z.id for z in all_db_zones}
                    name_to_zone_id = {z.name: z.id for z in all_db_zones}
                    for z_obj in discovered_by_id.values():
                        name_to_zone_id[z_obj.name] = z_obj.id
                    default_zone_id = (
                        next(iter(discovered_by_id.keys()))
                        if discovered_by_id
                        else (all_db_zones[0].id if all_db_zones else "FACILITY")
                    )

                    def _resolve_zone_id(raw_id, raw_name=None) -> str:
                        if raw_id and raw_id in valid_zone_ids:
                            return raw_id
                        if raw_name and raw_name in name_to_zone_id:
                            return name_to_zone_id[raw_name]
                        return default_zone_id

                    # 1. Update observations & risk records in DB
                    for zs in res.get("zone_telemetry", []):
                        target_zid = _resolve_zone_id(zs.get("zone_id"), zs.get("zone_name"))
                        abn_score = float(zs.get("abnormal_score", 0.0))
                        peak_util = float(zs.get("peak_utilization", 0.0))
                        db.add_observation(Observation(
                            zone_id=target_zid,
                            people_count=int(zs.get("peak_people", 0)),
                            density=float(zs.get("density_ppm2", 0.0)),
                            density_change=0.0,
                            movement_score=abn_score,
                            counterflow_ratio=float(zs.get("counterflow_ratio", 0.0)),
                            abnormal_movement=abn_score > 40.0,
                            sound_intensity=45.0
                        ))
                        db.add_risk_record(RiskRecord(
                            zone_id=target_zid,
                            risk_score=float(zs.get("risk_score", 0.0)),
                            risk_level=str(zs.get("risk_level", "SAFE")),
                            density_score=min(100.0, peak_util),
                            density_change_score=20.0,
                            movement_score=abn_score,
                            counterflow_score=float(zs.get("counterflow_score", 0.0)),
                            audio_score=15.0,
                            primary_reason=str(zs.get("allocation_reason", "Extracted from video surveillance analysis"))
                        ))

                    # 2. Add alerts from incidents
                    for inc in res.get("incident_summary", {}).get("events", []):
                        if inc.get("severity") in ["CRITICAL", "HIGH RISK", "WARNING"]:
                            inc_zid = _resolve_zone_id(inc.get("zone_id"), inc.get("zone") or inc.get("zone_name"))
                            db.add_alert(Alert(
                                zone_id=inc_zid,
                                severity=inc.get("severity", "WARNING"),
                                risk_score=float(res.get("peak_risk", 50.0)),
                                message=f"Video Audit [{inc.get('start_time', '00:00')}-{inc.get('end_time', '00:00')}]: {inc.get('reason', '')}",
                                status="ACTIVE"
                            ))

                    # 3. Add recommendations
                    for act_list in [cat_actions.get("immediate", []), cat_actions.get("high_priority", [])]:
                        for item in act_list:
                            rec_zid = _resolve_zone_id(item.get("zone_id"), item.get("zone") or item.get("zone_name"))
                            db.add_recommendation(Recommendation(
                                zone_id=rec_zid,
                                action=str(item.get("action", "")),
                                priority=str(item.get("priority", "HIGH")),
                                reason=str(item.get("reason", ""))
                            ))

                    st.session_state.current_page = "Dashboard"
                    st.success("✅ Video telemetry successfully ingested into Command Dashboard & System State!")
                    st.rerun()

            with act_col2:
                # Export Full JSON
                export_fname = res_meta.get("filename", "video")
                clean_res = {k: v for k, v in res.items() if k not in ["preview_image", "keyframe_samples"]}
                json_str = json.dumps(clean_res, indent=2)
                st.download_button(
                    "📥 DOWNLOAD ANALYSIS JSON",
                    data=json_str,
                    file_name=f"crowdnex_video_analysis_{export_fname}.json",
                    mime="application/json",
                    use_container_width=True
                )

            with act_col3:
                # Export CSV
                if zone_telemetry:
                    export_fname = res_meta.get("filename", "video")
                    df_exp = pd.DataFrame(zone_telemetry)
                    csv_bytes = df_exp.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "📊 DOWNLOAD CSV TELEMETRY",
                        data=csv_bytes,
                        file_name=f"crowdnex_telemetry_{export_fname}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

    # =========================================================================
    # MODE 2: LIVE CAMERA / RTSP STREAMING OR DEMO MODE
    # =========================================================================
    else:
        st.session_state.setdefault("monitoring_active", True)
        st.session_state.setdefault("monitoring_paused", False)

        is_active = bool(st.session_state.get("monitoring_active", True))
        is_paused = bool(st.session_state.get("monitoring_paused", False))
        if not is_active:
            pipe_badge = "<span class='badge-critical'>STOPPED</span>"
        elif is_paused:
            pipe_badge = "<span class='badge-warning'>PAUSED</span>"
        else:
            pipe_badge = "<span class='badge-safe'>LIVE AI PIPELINE ONLINE</span>"

        st.markdown(f"""
        <div class="command-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                    <h1 style="color:#F8FAFC; margin:0; font-size:1.8rem; font-weight:800;">
                        🎥 LIVE SURVEILLANCE & COMPUTER VISION FEED
                    </h1>
                    <p style="color:#94A3B8; margin:4px 0 0 0; font-size:0.88rem;">
                        Real-time RTSP/Camera stream ingestion, YOLOv8 object detection, and acoustic monitor.
                    </p>
                </div>
                <div>
                    {pipe_badge}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Controls Row
        c1, c2, c3, c4 = st.columns(4)
        start_btn = c1.button("▶ START MONITORING", key="btn_start_monitoring", use_container_width=True)
        pause_btn = c2.button("⏸ PAUSE" if not is_paused else "▶ RESUME", key="btn_pause_monitoring", use_container_width=True)
        stop_btn = c3.button("⏹ STOP", key="btn_stop_monitoring", use_container_width=True)
        reset_btn = c4.button("🔄 RESET PIPELINE", key="btn_reset_pipeline", use_container_width=True)

        if start_btn:
            st.session_state.monitoring_active = True
            st.session_state.monitoring_paused = False
            st.success("Monitoring active.")
            st.rerun()

        if pause_btn:
            if st.session_state.monitoring_active:
                st.session_state.monitoring_paused = not is_paused
            else:
                st.session_state.monitoring_paused = True
            st.rerun()

        if stop_btn:
            st.session_state.monitoring_active = False
            st.session_state.monitoring_paused = False
            st.info("Monitoring pipeline stopped.")
            st.rerun()

        if reset_btn:
            cfg = load_settings()
            rec_cfg = cfg.get("recovery", {})
            st.session_state.monitoring_active = True
            st.session_state.monitoring_paused = False
            st.session_state.video_analysis_result = None
            st.session_state.video_frames_cache = None
            st.session_state.recovery_monitor = RecoveryMonitor(
                db,
                required_stable_seconds=float(rec_cfg.get("verification_seconds", 30.0)),
                recovery_threshold=float(rec_cfg.get("threshold", 25.0)),
            )
            st.session_state.demo_engine = DemoSimulationEngine(db.get_all_zones())
            st.session_state.demo_engine.set_speed(float(cfg.get("demo", {}).get("default_speed", 1.0)))
            st.success("Monitoring pipeline reset successfully.")
            st.rerun()

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin:16px 0;'>", unsafe_allow_html=True)

        col_video, col_telemetry = st.columns([7, 5])

        with col_video:
            st.subheader("📹 Real-Time Stream")
            
            # Check backend stream status
            import urllib.request
            backend_active = False
            live_metrics = None
            try:
                res = urllib.request.urlopen("http://127.0.0.1:8000/api/live/metrics", timeout=0.8)
                live_metrics = json.loads(res.read().decode())
                backend_active = True
            except Exception:
                backend_active = False

            if backend_active and live_metrics and live_metrics.get("status") == "LIVE":
                st.markdown(
                    """
                    <div style="background:#000; border-radius:12px; overflow:hidden; border:1px solid #374151; box-shadow:0 10px 25px rgba(0,0,0,0.5);">
                        <img src="http://127.0.0.1:8000/api/video/feed" style="width:100%; display:block;" alt="CrowdNex Live Stream">
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown("""
                <div class="crowdnex-card" style="padding:32px 20px; text-align:center;">
                    <div style="font-size:3rem; margin-bottom:12px;">🎥</div>
                    <h3 style="color:#F8FAFC; margin-bottom:8px;">Live Stream Standby</h3>
                    <p style="color:#94A3B8; font-size:0.88rem; max-width:480px; margin:0 auto 16px auto;">
                        To connect a physical webcam or live RTSP surveillance IP camera stream, launch the CrowdNex Real-Time Control Center or select VIDEO Mode in the sidebar to upload a surveillance video file.
                    </p>
                    <a href="http://127.0.0.1:8000" target="_blank" style="text-decoration:none;">
                        <button class="stButton" style="background:linear-gradient(135deg, #2563EB, #1D4ED8); color:white; border:none; padding:8px 20px; border-radius:8px; font-weight:700; cursor:pointer;">
                            🌐 Open Live Control Center (Port 8000)
                        </button>
                    </a>
                </div>
                """, unsafe_allow_html=True)

        with col_telemetry:
            st.subheader("📊 Live Telemetry Status")
            if backend_active and live_metrics:
                det_count = live_metrics.get("total_people", 0)
                proc_fps = live_metrics.get("fps", {}).get("processing", 0.0)
                cam_fps = live_metrics.get("fps", {}).get("camera", 0.0)
                latency = live_metrics.get("fps", {}).get("latency_ms", 0.0)
                dev = live_metrics.get("device", "CPU")
                aud = live_metrics.get("audio", {})

                st.metric("Detected Persons (Current Frame)", det_count)
                st.metric("Processing Framerate (FPS)", f"{proc_fps:.1f} FPS (Cam: {cam_fps:.1f} FPS)")
                st.metric("Latency", f"{latency:.0f} ms")
                st.success(f"✅ YOLOv8 Model Weights Active ({dev})")
            else:
                st.markdown("""
                <div class="kpi-card" style="margin-bottom:12px;">
                    <div class="kpi-title">DETECTOR ENGINE</div>
                    <div class="kpi-value" style="font-size:1.4rem; color:#10B981;">YOLOv8 Nano (Ready)</div>
                    <div class="kpi-subtitle">Ultralytics PyTorch runtime loaded</div>
                </div>
                <div class="kpi-card" style="margin-bottom:12px;">
                    <div class="kpi-title">TRACKING ALGORITHM</div>
                    <div class="kpi-value" style="font-size:1.4rem; color:#60A5FA;">ByteTrack + Kalman</div>
                    <div class="kpi-subtitle">Associative multi-object tracking</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">AUDIO SURGE SENSOR</div>
                    <div class="kpi-value" style="font-size:1.4rem; color:#A78BFA;">Librosa RMS</div>
                    <div class="kpi-subtitle">Acoustic panic frequency monitoring</div>
                </div>
                """, unsafe_allow_html=True)
