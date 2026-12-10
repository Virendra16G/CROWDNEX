import streamlit as st
import os
import yaml
import time
import datetime
from core.config import load_settings
from core.auth import AuthService, AuthError, RateLimitError
from src.database.db import DatabaseManager
from src.risk.risk_engine import RiskEngine
from src.recovery.recovery_monitor import RecoveryMonitor
from src.simulation.demo_engine import DemoSimulationEngine
from src.utils.logger import logger

# --- STREAMLIT PAGE CONFIG ---
st.set_page_config(
    page_title="CROWDNEX - Intelligent Crowd Safety Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- MODERN GLASSMORPHIC DESIGN SYSTEM ---
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global Dark Canvas */
    .stApp {
        background: radial-gradient(circle at 15% 15%, rgba(30, 41, 59, 0.45) 0%, rgba(11, 15, 25, 0.98) 85%), #080B11 !important;
        color: #E2E8F0;
        font-family: 'Plus Jakarta Sans', 'Inter', system-ui, -apple-system, sans-serif;
    }

    /* Custom Scrollbars */
    ::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(15, 23, 42, 0.6);
    }
    ::-webkit-scrollbar-thumb {
        background: #334155;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #475569;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D1322 0%, #080B12 100%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.07);
        padding-top: 1rem;
    }

    /* Glassmorphism Cards */
    .crowdnex-card {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.04) 0%, rgba(255, 255, 255, 0.01) 100%), rgba(17, 24, 39, 0.75);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 22px;
        margin-bottom: 20px;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5), inset 0 1px 0 0 rgba(255, 255, 255, 0.08);
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .crowdnex-card:hover {
        border-color: rgba(96, 165, 250, 0.25);
        box-shadow: 0 14px 35px -10px rgba(0, 0, 0, 0.6), inset 0 1px 0 0 rgba(255, 255, 255, 0.12);
    }

    /* KPI Cards */
    .kpi-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.45) 0%, rgba(15, 23, 42, 0.65) 100%);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 16px 20px;
        position: relative;
        overflow: hidden;
    }
    .kpi-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: linear-gradient(90deg, #3B82F6, #8B5CF6);
        opacity: 0.8;
    }
    .kpi-title {
        color: #94A3B8;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 6px;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .kpi-value {
        color: #F8FAFC;
        font-size: 2rem;
        font-weight: 800;
        line-height: 1.1;
        letter-spacing: -0.02em;
    }
    .kpi-subtitle {
        color: #64748B;
        font-size: 0.8rem;
        margin-top: 6px;
        font-weight: 500;
    }

    /* Risk & Status Badges */
    .badge-safe {
        background: rgba(16, 185, 129, 0.15);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.78rem;
        letter-spacing: 0.04em;
        display: inline-flex;
        align-items: center;
        gap: 5px;
    }
    .badge-warning {
        background: rgba(245, 158, 11, 0.15);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.35);
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.78rem;
        letter-spacing: 0.04em;
        display: inline-flex;
        align-items: center;
        gap: 5px;
    }
    .badge-high {
        background: rgba(249, 115, 22, 0.18);
        color: #FB923C;
        border: 1px solid rgba(249, 115, 22, 0.4);
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.78rem;
        letter-spacing: 0.04em;
        display: inline-flex;
        align-items: center;
        gap: 5px;
    }
    .badge-critical {
        background: rgba(239, 68, 68, 0.22);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.5);
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 800;
        font-size: 0.78rem;
        letter-spacing: 0.04em;
        display: inline-flex;
        align-items: center;
        gap: 5px;
        animation: pulseGlow 2s infinite ease-in-out;
    }
    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 10px rgba(239, 68, 68, 0.3); }
        50% { box-shadow: 0 0 20px rgba(239, 68, 68, 0.6); }
    }

    /* Command Center Top Header */
    .command-header {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.6) 0%, rgba(15, 23, 42, 0.8) 100%);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-bottom: 2px solid #3B82F6;
        border-radius: 16px;
        padding: 20px 26px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
    }

    /* Streamlit Button Styling */
    .stButton > button {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.85) 100%);
        color: #E2E8F0;
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 10px;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
        font-size: 0.88rem;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        color: #FFFFFF;
        border-color: #60A5FA;
        box-shadow: 0 6px 18px -4px rgba(37, 99, 235, 0.5);
        transform: translateY(-1px);
    }
    .stButton > button:active {
        transform: translateY(0px);
    }

    /* Streamlit Nav Buttons in Sidebar */
    .sidebar-nav-btn button {
        text-align: left !important;
        justify-content: flex-start !important;
        border-radius: 10px;
        margin-bottom: 4px;
        font-size: 0.86rem;
    }

    /* Active Nav Highlighting */
    div[data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.08) !important;
    }

    /* File uploader container */
    [data-testid="stFileUploader"] {
        background: rgba(15, 23, 42, 0.5);
        border: 1.5px dashed rgba(96, 165, 250, 0.4);
        border-radius: 14px;
        padding: 12px;
        transition: border-color 0.2s;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #60A5FA;
    }

    /* Clean Progress Bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #3B82F6 0%, #8B5CF6 100%) !important;
        border-radius: 10px;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        padding-bottom: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 10px 10px 0 0;
        border: 1px solid transparent;
        padding: 8px 18px;
        color: #94A3B8;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(37, 99, 235, 0.15) !important;
        border-color: rgba(96, 165, 250, 0.3) !important;
        border-bottom-color: transparent !important;
        color: #60A5FA !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# --- SESSION STATE INITIALIZATION ---
def init_session():
    cfg = load_settings()
    if "db" not in st.session_state:
        st.session_state.db = DatabaseManager()
    if "risk_engine" not in st.session_state:
        r_cfg = cfg.get("risk", {})
        st.session_state.risk_engine = RiskEngine(
            weights=cfg.get("weights"),
            thresholds={
                "safe": float(r_cfg.get("safe_threshold", 25.0)),
                "warning": float(r_cfg.get("warning_threshold", 50.0)),
                "high_risk": float(r_cfg.get("high_risk_threshold", 75.0)),
            },
        )
    if "recovery_monitor" not in st.session_state:
        rec_cfg = cfg.get("recovery", {})
        st.session_state.recovery_monitor = RecoveryMonitor(
            st.session_state.db,
            required_stable_seconds=float(rec_cfg.get("verification_seconds", 30.0)),
            recovery_threshold=float(rec_cfg.get("threshold", 25.0)),
        )
    if "mode" not in st.session_state:
        st.session_state.mode = "VIDEO"
    if "monitoring_active" not in st.session_state:
        st.session_state.monitoring_active = True
    if "monitoring_paused" not in st.session_state:
        st.session_state.monitoring_paused = False
    current_zones = st.session_state.db.get_all_zones()
    if "demo_engine" not in st.session_state:
        st.session_state.demo_engine = DemoSimulationEngine(current_zones)
        st.session_state.demo_engine.set_speed(float(cfg.get("demo", {}).get("default_speed", 1.0)))
    else:
        st.session_state.demo_engine.zones = current_zones
    if "current_page" not in st.session_state:
        st.session_state.current_page = "Dashboard"
    if "video_analysis_result" not in st.session_state:
        st.session_state.video_analysis_result = None
    if "video_frames_cache" not in st.session_state:
        st.session_state.video_frames_cache = None

init_session()

# --- STREAMLIT AUTHENTICATION GATE (LOGIN ONLY, NO REGISTRATION) ---
_auth_service = AuthService(db=st.session_state.db)
_auth_sess = _auth_service.validate_session(st.session_state.get("auth_session_id"))
if not _auth_sess:
    st.session_state.pop("auth_session_id", None)
    st.session_state.pop("auth_user", None)
    _col_l, _col_c, _col_r = st.columns([1, 1.4, 1])
    with _col_c:
        st.markdown("""
        <div class="crowdnex-card" style="margin-top:40px; text-align:center;">
            <h2 style="margin:0 0 6px 0; color:#F8FAFC;">🛡️ CROWDNEX</h2>
            <p style="margin:0; color:#94A3B8; font-size:0.88rem;">Administrator Login — Pre-authorized accounts only</p>
        </div>
        """, unsafe_allow_html=True)
        with st.form("st_admin_login_form"):
            _ident = st.text_input("Username or Email", placeholder="admin")
            _pw = st.text_input("Password", type="password", placeholder="Enter password")
            _rem = st.checkbox("Remember me (7 days)")
            _submitted = st.form_submit_button("Sign In to Dashboard", type="primary", use_container_width=True)
            if _submitted:
                try:
                    _res = _auth_service.authenticate_and_create_session(
                        identifier=_ident,
                        password=_pw,
                        remember_me=_rem,
                        ip_address="streamlit",
                    )
                    st.session_state["auth_session_id"] = _res["session_id"]
                    st.session_state["auth_user"] = _res["user"]
                    st.rerun()
                except RateLimitError as rle:
                    st.error(str(rle))
                except AuthError as ae:
                    st.error(str(ae))
    st.stop()
else:
    st.session_state["auth_user"] = _auth_sess["user"]

# --- SIDEBAR BRANDING & MODE ---
st.sidebar.markdown("""
<div style="padding: 10px 4px; margin-bottom: 8px;">
    <div style="display:flex; align-items:center; gap:10px;">
        <div style="background: linear-gradient(135deg, #2563EB, #7C3AED); width:40px; height:40px; border-radius:10px; display:flex; align-items:center; justify-content:center; font-size:1.3rem; box-shadow:0 4px 12px rgba(37, 99, 235, 0.4);">
            🛡️
        </div>
        <div>
            <h2 style="color: #F8FAFC; margin:0; font-size:1.35rem; font-weight:800; letter-spacing:-0.02em;">CROWDNEX</h2>
            <p style="color: #60A5FA; font-size: 0.75rem; margin:0; font-weight:600;">AI Crowd Safety Platform</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Operating Mode Radio Selector
st.sidebar.markdown("<p style='font-size:0.75rem; font-weight:700; color:#94A3B8; margin-bottom:4px; text-transform:uppercase;'>OPERATING MODE</p>", unsafe_allow_html=True)

mode_options = ["VIDEO ANALYSIS (Upload)", "DEMO SIMULATION", "LIVE CAMERA / RTSP"]
mode_index = 0 if st.session_state.mode == "VIDEO" else (1 if st.session_state.mode == "DEMO" else 2)

selected_mode_str = st.sidebar.radio(
    "Select Operating Mode",
    mode_options,
    index=mode_index,
    label_visibility="collapsed"
)

if "VIDEO ANALYSIS" in selected_mode_str:
    st.session_state.mode = "VIDEO"
    st.sidebar.markdown("""
    <div style="background: rgba(59, 130, 246, 0.12); border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 8px; padding: 8px 12px; margin: 6px 0 14px 0; font-size: 0.78rem; color: #93C5FD;">
        📹 <strong>Video Mode Active</strong><br>Upload & analyze any surveillance video with full AI tracking.
    </div>
    """, unsafe_allow_html=True)
elif "DEMO SIMULATION" in selected_mode_str:
    st.session_state.mode = "DEMO"
    st.sidebar.markdown("""
    <div style="background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.3); border-radius: 8px; padding: 8px 12px; margin: 6px 0 14px 0; font-size: 0.78rem; color: #FCD34D;">
        🎮 <strong>Demo Mode Active</strong><br>Deterministic multi-scenario simulation without hardware.
    </div>
    """, unsafe_allow_html=True)
else:
    st.session_state.mode = "LIVE AI"
    st.sidebar.markdown("""
    <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 8px; padding: 8px 12px; margin: 6px 0 14px 0; font-size: 0.78rem; color: #6EE7B7;">
        🎥 <strong>Live Camera Active</strong><br>Connected to local webcam or RTSP feed.
    </div>
    """, unsafe_allow_html=True)

st.sidebar.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 12px 0;'>", unsafe_allow_html=True)

# Simplified, intuitive navigation
st.sidebar.markdown("<p style='font-size:0.75rem; font-weight:700; color:#94A3B8; margin-bottom:6px; text-transform:uppercase;'>NAVIGATION</p>", unsafe_allow_html=True)

nav_items = [
    ("📊 Command Dashboard", "Dashboard"),
    ("🎥 Video AI & Monitoring", "Live Monitoring"),
    ("🏗️ Facility & Zone Setup", "Facility Setup"),
    ("📍 Zone Diagnostics", "Zones"),
    ("👮 Guard Deployment", "Guards"),
    ("🚨 Alerts & Incidents", "Alerts"),
    ("💡 Recommendations", "Recommendations"),
    ("📈 Analytics & Reports", "Analytics"),
    ("⚙️ System Settings", "Settings"),
    ("🏛️ System Overview", "System Overview"),
]

for label, page_key in nav_items:
    is_active = (st.session_state.current_page == page_key)
    btn_type = "primary" if is_active else "secondary"
    if st.sidebar.button(label, key=f"nav_{page_key}", use_container_width=True, type=btn_type):
        st.session_state.current_page = page_key
        st.rerun()

st.sidebar.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 16px 0;'>", unsafe_allow_html=True)

_cur_user = st.session_state.get("auth_user") or {}
st.sidebar.caption(f"Signed in as: **{_cur_user.get('username', 'Admin')}**")
if st.sidebar.button("Logout", key="btn_st_logout", use_container_width=True):
    _auth_service.revoke_session(st.session_state.get("auth_session_id"))
    st.session_state.pop("auth_session_id", None)
    st.session_state.pop("auth_user", None)
    st.rerun()

# Quick System Status Box
has_video_analysis = st.session_state.video_analysis_result is not None
st.sidebar.markdown(f"""
<div style="background: rgba(15, 23, 42, 0.6); border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 10px; padding: 12px; font-size: 0.75rem; color: #94A3B8;">
    <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
        <span>YOLOv8 DETECTOR:</span>
        <span style="color:#10B981; font-weight:bold;">READY (v8n)</span>
    </div>
    <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
        <span>VIDEO TELEMETRY:</span>
        <span style="color:{'#38BDF8' if has_video_analysis else '#64748B'}; font-weight:bold;">
            {'LOADED' if has_video_analysis else 'STANDBY'}
        </span>
    </div>
    <div style="display:flex; justify-content:space-between;">
        <span>SYSTEM VERSION:</span>
        <span style="color:#94A3B8; font-weight:600;">v2.0 Premium</span>
    </div>
</div>
""", unsafe_allow_html=True)

# --- PAGE ROUTER ---
page = st.session_state.current_page

if page == "Dashboard":
    from pages.dashboard import render_dashboard
    render_dashboard()
elif page == "Live Monitoring":
    from pages.live_monitoring import render_live_monitoring
    render_live_monitoring()
elif page == "Facility Setup":
    from pages.facility_setup import render_facility_setup
    render_facility_setup()
elif page == "Zones":
    from pages.zones import render_zones
    render_zones()
elif page == "Guards":
    from pages.guards import render_guards
    render_guards()
elif page == "Alerts":
    from pages.alerts import render_alerts
    render_alerts()
elif page == "Recommendations":
    from pages.recommendations import render_recommendations
    render_recommendations()
elif page == "Analytics":
    from pages.analytics import render_analytics
    render_analytics()
elif page == "Settings":
    from pages.settings import render_settings
    render_settings()
elif page == "System Overview":
    from pages.system_overview import render_system_overview
    render_system_overview()
else:
    from pages.dashboard import render_dashboard
    render_dashboard()
