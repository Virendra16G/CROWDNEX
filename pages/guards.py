import streamlit as st
import pandas as pd
from src.decision.guard_allocator import allocate_guards
from src.database.models import Guard


def render_guards():
    db = st.session_state.db
    facility = db.get_facility()
    zones = db.get_all_zones()
    guards = db.get_all_guards()
    mode = st.session_state.mode
    video_res = st.session_state.get("video_analysis_result")

    st.markdown("""
    <div class="command-header">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <h1 style="color:#F8FAFC; margin:0; font-size:1.8rem; font-weight:800;">
                    👮 DYNAMIC SECURITY GUARD ALLOCATION ENGINE
                </h1>
                <p style="color:#94A3B8; margin:4px 0 0 0; font-size:0.88rem;">
                    Risk-proportionate personnel distribution algorithm strictly adhering to total budget constraints.
                </p>
            </div>
            <div>
                <span class="badge-safe">ALLOCATION ENGINE ACTIVE</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # If in VIDEO mode and video analysis is available
    if mode == "VIDEO" and video_res and video_res.get("guard_allocation"):
        g_alloc = video_res["guard_allocation"]
        total_g = g_alloc.get("total_available_guards", 10)
        assigned_g = g_alloc.get("allocated_guards", 0)
        reserve_g = g_alloc.get("unassigned_reserve", max(0, total_g - assigned_g))

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Guard Pool Budget</div>
            <div class="kpi-value" style="color:#60A5FA;">{total_g}</div>
            <div class="kpi-subtitle">Available Personnel</div>
        </div>
        """, unsafe_allow_html=True)

        c2.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Allocated Personnel</div>
            <div class="kpi-value" style="color:#38BDF8;">{assigned_g}</div>
            <div class="kpi-subtitle">Deployed to Sectors</div>
        </div>
        """, unsafe_allow_html=True)

        c3.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Reserve Pool</div>
            <div class="kpi-value" style="color:#34D399;">{reserve_g}</div>
            <div class="kpi-subtitle">Rapid Tactical Response</div>
        </div>
        """, unsafe_allow_html=True)

        c4.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Critical Shortage</div>
            <div class="kpi-value" style="color:#10B981;">0</div>
            <div class="kpi-subtitle">Sectors Covered</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

        st.subheader("🛡️ Sector Security Allocation Matrix (Extracted from Video Analysis)")
        alloc_items = g_alloc.get("allocations", [])
        if alloc_items:
            df_g = pd.DataFrame(alloc_items)
            cols_map = {
                "zone_name": "Sector Name",
                "recommended_guards": "Guards Assigned",
                "risk_level": "Risk Level",
                "risk_score": "Risk Score",
                "priority": "Priority Rank"
            }
            clean_cols = [c for c in cols_map.keys() if c in df_g.columns]
            df_clean = df_g[clean_cols].rename(columns=cols_map)
            st.dataframe(df_clean, use_container_width=True, hide_index=True)

        st.info("💡 Guards were dynamically optimized according to detected crowd density, counterflow, and turbulence across the video duration.")
        return

    # Standard database fallback
    total_guards = facility.total_guards if facility else 20
    risk_records = {r.zone_id: r for r in db.get_risk_records(limit=20)}
    alloc_result = allocate_guards(zones, guards, risk_records, total_guards=total_guards)

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Total Guard Pool</div>
        <div class="kpi-value" style="color:#60A5FA;">{total_guards}</div>
        <div class="kpi-subtitle">Full Facility Roster</div>
    </div>
    """, unsafe_allow_html=True)

    c2.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Assigned Guards</div>
        <div class="kpi-value" style="color:#38BDF8;">{alloc_result['assigned_guards']}</div>
        <div class="kpi-subtitle">Active Deployments</div>
    </div>
    """, unsafe_allow_html=True)

    c3.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Reserve Pool</div>
        <div class="kpi-value" style="color:#34D399;">{alloc_result['unassigned_guards']}</div>
        <div class="kpi-subtitle">Standby Reserve</div>
    </div>
    """, unsafe_allow_html=True)

    shortage = sum(m["shortage"] for m in alloc_result["zone_metrics"])
    c4.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Guard Shortage</div>
        <div class="kpi-value" style="color:{'#EF4444' if shortage>0 else '#10B981'};">{shortage}</div>
        <div class="kpi-subtitle">High-Risk Deficit</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # Action Toolbar
    col_act1, col_act2 = st.columns(2)
    if col_act1.button("⚡ RE-RUN AUTO GUARD ALLOCATION", use_container_width=True):
        recommended_map = alloc_result["allocation"]
        guard_idx = 0
        for z_id, rec_cnt in recommended_map.items():
            for _ in range(rec_cnt):
                if guard_idx < len(guards):
                    g = guards[guard_idx]
                    if not g.manual_override:
                        g.assigned_zone = z_id
                        g.status = "ASSIGNED"
                        db.save_guard(g)
                    guard_idx += 1
        db.log_event("GUARD_REALLOCATION", None, "Auto guard allocation executed successfully.")
        st.success("Guard allocation successfully updated across facility zones!")
        st.rerun()

    manual_active = any(g.manual_override for g in guards)
    if manual_active:
        col_act2.warning("⚠️ **MANUAL OVERRIDE ACTIVE**: Manual security guard overrides are in effect.")
    else:
        col_act2.info("🤖 **AUTO MODE ACTIVE**: Algorithm automatically manages security allocations.")

    st.markdown("### Zone-Wise Guard Allocation Table")
    df_metrics = pd.DataFrame(alloc_result["zone_metrics"])
    if not df_metrics.empty:
        df_display = df_metrics[[
            "zone_id", "zone_name", "risk_level", "risk_score",
            "minimum_guards", "recommended_guards", "current_guards", "shortage", "priority"
        ]].copy()
        df_display["risk_score"] = df_display["risk_score"].round(1)
        st.dataframe(df_display, use_container_width=True, hide_index=True)
    else:
        st.info("No zones defined for allocation.")

    st.markdown("---")
    st.subheader("🛠️ Manual Guard Override Manager")
    with st.expander("Configure Manual Guard Overrides per Sector"):
        for z in zones:
            curr_cnt = sum(1 for g in guards if g.assigned_zone == z.id)
            new_val = st.number_input(f"Manual Guards for {z.name} ({z.id})", min_value=0, max_value=total_guards, value=curr_cnt, key=f"ov_{z.id}")
            if st.button(f"Apply Override for {z.id}", key=f"btn_ov_{z.id}"):
                assigned_count = 0
                for g in guards:
                    if assigned_count < new_val:
                        g.assigned_zone = z.id
                        g.status = "ASSIGNED"
                        g.manual_override = True
                        db.save_guard(g)
                        assigned_count += 1
                db.log_event("GUARD_REALLOCATION", z.id, f"Manual override applied: {new_val} guards assigned.")
                st.success(f"Manual override set to {new_val} guards for Zone {z.id}.")
                st.rerun()
