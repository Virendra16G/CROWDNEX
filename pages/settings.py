import streamlit as st
import yaml
import os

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

    settings_file = "config/settings.yaml"
    if os.path.exists(settings_file):
        with open(settings_file, "r") as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {}

    with st.form("settings_form"):
        st.subheader("🎯 Computer Vision & Detection Parameters")
        c1, c2 = st.columns(2)
        fps = c1.number_input("Target Processing FPS", min_value=1, max_value=60, value=cfg.get("video", {}).get("processing_fps", 10))
        conf = c2.slider("YOLO Person Confidence Threshold", 0.10, 0.90, float(cfg.get("video", {}).get("confidence_threshold", 0.40)), 0.05)

        st.markdown("---")
        st.subheader("⚖️ Multimodal Risk Score Component Weights (Must sum to 1.0)")
        w = cfg.get("weights", {})
        w1 = st.slider("Density Weight", 0.0, 1.0, float(w.get("density", 0.30)), 0.05)
        w2 = st.slider("Density Rate (Δ Density) Weight", 0.0, 1.0, float(w.get("density_change", 0.20)), 0.05)
        w3 = st.slider("Movement Abnormality Weight", 0.0, 1.0, float(w.get("movement", 0.20)), 0.05)
        w4 = st.slider("Counter-Flow Weight", 0.0, 1.0, float(w.get("counterflow", 0.20)), 0.05)
        w5 = st.slider("Audio Energy Weight", 0.0, 1.0, float(w.get("audio", 0.10)), 0.05)

        total_weight = w1 + w2 + w3 + w4 + w5
        if abs(total_weight - 1.0) > 0.01:
            st.warning(f"⚠️ Current weights sum to {total_weight:.2f}. Recommended sum is 1.0.")

        st.markdown("---")
        st.subheader("⏱️ State Machine & Recovery Settings")
        r_thresh = st.number_input("Recovery Risk Threshold Score", min_value=10.0, max_value=50.0, value=float(cfg.get("recovery", {}).get("threshold", 25.0)))
        r_sec = st.number_input("Required Stable Recovery Duration (Seconds)", min_value=5, max_value=300, value=int(cfg.get("recovery", {}).get("verification_seconds", 30)))

        submitted = st.form_submit_button("💾 SAVE SETTINGS TO CONFIG")
        if submitted:
            new_cfg = {
                "facility": cfg.get("facility", {}),
                "video": {
                    "processing_fps": int(fps),
                    "confidence_threshold": float(conf),
                    "default_source": cfg.get("video", {}).get("default_source", "demo")
                },
                "risk": cfg.get("risk", {}),
                "weights": {
                    "density": float(w1),
                    "density_change": float(w2),
                    "movement": float(w3),
                    "counterflow": float(w4),
                    "audio": float(w5)
                },
                "recovery": {
                    "threshold": float(r_thresh),
                    "verification_seconds": int(r_sec)
                },
                "guard": cfg.get("guard", {}),
                "demo": cfg.get("demo", {})
            }

            with open(settings_file, "w") as f:
                yaml.dump(new_cfg, f, default_flow_style=False)

            st.session_state.risk_engine.update_weights(new_cfg["weights"])
            st.success("Settings saved successfully to config/settings.yaml!")
            st.rerun()
