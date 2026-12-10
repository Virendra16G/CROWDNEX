import streamlit as st
from core.config import load_settings, save_settings

def render_settings():
    st.markdown("""
    <div class="command-header">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <h1 style="color:#F8FAFC; margin:0; font-size:1.8rem; font-weight:800;">
                    ⚙️ SYSTEM CONFIGURATION & THRESHOLDS
                </h1>
                <p style="color:#94A3B8; margin:4px 0 0 0; font-size:0.88rem;">
                    Customize algorithm parameters, multi-factor risk weights, detection thresholds, and recovery verification.
                </p>
            </div>
            <div>
                <span class="badge-safe">SETTINGS PERSISTENT</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    cfg = load_settings()
    th = cfg.get("thresholds", {})

    with st.form("settings_form"):
        st.subheader("🎯 Computer Vision & Detection Parameters")
        c1, c2 = st.columns(2)
        fps = c1.number_input("Target Processing FPS", min_value=1, max_value=60, value=int(cfg["video"]["processing_fps"]))
        conf = c2.slider("YOLO Person Confidence Threshold", 0.10, 0.90, float(cfg["video"]["confidence_threshold"]), 0.05)

        st.markdown("---")
        st.subheader("⚖️ Multimodal Risk Score Component Weights")
        st.caption("Weights are automatically normalised to sum to 1.0 when saved.")
        w = cfg["weights"]
        w1 = st.slider("Density Weight", 0.0, 1.0, float(w["density"]), 0.05)
        w2 = st.slider("Density Rate (Δ Density) Weight", 0.0, 1.0, float(w["density_change"]), 0.05)
        w3 = st.slider("Movement Abnormality Weight", 0.0, 1.0, float(w["movement"]), 0.05)
        w4 = st.slider("Counter-Flow Weight", 0.0, 1.0, float(w["counterflow"]), 0.05)
        w5 = st.slider("Audio Energy Weight", 0.0, 1.0, float(w["audio"]), 0.05)

        total_weight = w1 + w2 + w3 + w4 + w5
        if abs(total_weight - 1.0) > 0.01:
            st.warning(f"⚠️ Current weights sum to {total_weight:.2f}; they will be normalised to 1.0 on save.")

        st.markdown("---")
        st.subheader("⏱️ State Machine & Recovery Settings")
        r_thresh = st.number_input("Recovery Risk Threshold Score", min_value=10.0, max_value=50.0, value=float(cfg["recovery"]["threshold"]))
        r_sec = st.number_input("Required Stable Recovery Duration (Seconds)", min_value=5, max_value=300, value=int(cfg["recovery"]["verification_seconds"]))

        st.markdown("---")
        st.subheader("🎚️ Detection Thresholds (optional)")
        t1, t2, t3 = st.columns(3)
        th_ratio = t1.number_input("Counter-flow ratio", 0.0, 1.0, float(th.get("counterflow_ratio", 0.25)), 0.05)
        th_speed = t2.number_input("Abnormal movement speed", 0.0, 100.0, float(th.get("abnormal_movement_speed", 15.0)), 1.0)
        th_audio = t3.number_input("Audio spike threshold", 0.0, 1.0, float(th.get("audio_spike_threshold", 0.35)), 0.05)

        submitted = st.form_submit_button("💾 SAVE SETTINGS TO CONFIG")
        if submitted:
            saved = save_settings({
                "video": {"processing_fps": int(fps), "confidence_threshold": float(conf)},
                "weights": {"density": w1, "density_change": w2, "movement": w3,
                            "counterflow": w4, "audio": w5},
                "recovery": {"threshold": float(r_thresh), "verification_seconds": int(r_sec)},
                "thresholds": {"counterflow_ratio": float(th_ratio),
                               "abnormal_movement_speed": float(th_speed),
                               "audio_spike_threshold": float(th_audio)},
            })
            apply_runtime_settings(saved)
            st.session_state["settings_saved_weights"] = saved["weights"]
            st.success("Settings saved to config/settings.yaml.")

    saved_w = st.session_state.get("settings_saved_weights")
    if saved_w:
        st.info("Normalised weights in effect: " + ", ".join(f"{k}={v:.3f}" for k, v in saved_w.items()))


def apply_runtime_settings(cfg):
    """Push saved settings into the live session objects."""
    ss = st.session_state
    if "risk_engine" in ss:
        ss.risk_engine.update_weights(cfg["weights"])
        r = cfg["risk"]
        ss.risk_engine.update_thresholds({
            "safe": float(r["safe_threshold"]),
            "warning": float(r["warning_threshold"]),
            "high_risk": float(r["high_risk_threshold"]),
        })
    mon = ss.get("recovery_monitor")
    if mon is not None:
        mon.recovery_threshold = float(cfg["recovery"]["threshold"])
        mon.verification_seconds = int(cfg["recovery"]["verification_seconds"])
