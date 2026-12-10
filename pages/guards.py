from datetime import datetime
import streamlit as st
import pandas as pd
from backend.guards.guard_allocator import RealtimeGuardAllocator
from src.decision.guard_allocator import allocate_guards
from src.database.models import Guard
from src.utils.guard_ops import (
    apply_auto_allocation, apply_manual_override, clear_override,
    latest_risk_by_zone, reconcile_guard_count, overridden_zones,
)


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

    # Unified SQLite-backed RealtimeGuardAllocator (consistent with FastAPI)
    from backend.guards.guard_allocator import RealtimeGuardAllocator
    rt_alloc = RealtimeGuardAllocator(db=db)
    risk_records = latest_risk_by_zone(
        db.get_risk_records(limit=max(200, 20 * max(1, len(zones)))), newest_first=True
    )
    z_dicts = [z.to_dict() if hasattr(z, "to_dict") else {
        "id": z.id, "name": z.name, "capacity": z.capacity,
        "minimum_guards": z.minimum_guards, "priority": z.priority
    } for z in zones]
    z_tel = {
        zid: {
            "zone_id": zid,
            "risk_score": rr.risk_score,
            "risk_level": rr.risk_level,
            "density_score": rr.density_score,
            "abnormal_movement_score": rr.movement_score,
        }
        for zid, rr in risk_records.items()
    }
    rt_alloc.evaluate_high_alert_notifications(z_dicts, z_tel)
    pending_alerts = rt_alloc.get_pending_alert_confirmations()
    for pa in pending_alerts:
        banner_fn = st.error if pa["is_critical"] else st.warning
        banner_fn(
            f"**{pa['risk_level']} ALERT — {pa['zone_name']} ({pa['zone_id']})**  \n"
            f"Deployed: **{pa['current_guards']}** | Recommended Add: **+{pa['recommended_additional']}** | "
            f"Available: **{pa['available_guards_count']}**"
            + (f" | **Shortage: {pa['shortage']}**" if pa["shortage"] > 0 else "")
            + f"  \nReason: {pa['reason']} ({pa['timestamp']})"
        )
        ac1, ac2, ac3 = st.columns([2, 3, 1.5])
        if ac1.button(
            f"Deploy Recommended (+{min(pa['recommended_additional'], pa['available_guards_count'])})",
            key=f"st_alert_rec_{pa['notification_id']}",
            type="primary",
            disabled=pa["available_guards_count"] <= 0,
            use_container_width=True,
        ):
            rt_alloc.deploy_recommended_for_alert(pa["notification_id"], admin_id="streamlit_admin")
            st.rerun()
        avail_opts = [f"{g['guard_id']} - {g['guard_name']}" for g in pa["available_guards"]]
        chosen_lbls = ac2.multiselect(
            "Select Guards Manually",
            options=avail_opts,
            key=f"st_alert_man_sel_{pa['notification_id']}",
            label_visibility="collapsed",
        )
        if ac2.button("Deploy Selected Manually", key=f"st_alert_man_btn_{pa['notification_id']}", disabled=not chosen_lbls):
            sel_ids = [lbl.split(" - ")[0] for lbl in chosen_lbls]
            rt_alloc.deploy_manual_for_alert(pa["notification_id"], sel_ids, admin_id="streamlit_admin")
            st.rerun()
        if ac3.button("Dismiss", key=f"st_alert_dis_{pa['notification_id']}", use_container_width=True):
            rt_alloc.dismiss_alert_notification(pa["notification_id"], admin_id="streamlit_admin")
            st.rerun()

    board = rt_alloc.get_deployment_board(zones=z_dicts, zone_telemetry=z_tel)
    b_sum = board["summary"]

    st.subheader("Central Guard Deployment Board")
    sc1, sc2, sc3 = st.columns(3)
    sc1.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Total Guards</div>
        <div class="kpi-value">{b_sum['total_guards']}</div>
        <div class="kpi-subtitle">Registered in Database</div>
    </div>
    """, unsafe_allow_html=True)
    sc2.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Deployed Guards</div>
        <div class="kpi-value" style="color:#3B82F6;">{b_sum['deployed_guards']}</div>
        <div class="kpi-subtitle">Assigned to Active Zones</div>
    </div>
    """, unsafe_allow_html=True)
    sc3.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Available Guards</div>
        <div class="kpi-value" style="color:#10B981;">{b_sum['available_guards']}</div>
        <div class="kpi-subtitle">Eligible & Unassigned</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    zone_choices = [z["id"] for z in z_dicts]
    for zb in board["zones_board"]:
        with st.expander(
            f"{zb['zone_name']} ({zb['zone_id']}) — Risk: {zb['risk_level']} | Crowd: {zb['people_count']} | Assigned: {zb['assigned_count']} / Required: {zb['required_count']}",
            expanded=True,
        ):
            if not zb["assigned_guards"]:
                st.caption("No guards currently deployed to this zone.")
            else:
                for g in zb["assigned_guards"]:
                    gc1, gc2, gc3, gc4 = st.columns([3, 2, 2.5, 1.5])
                    gc1.markdown(f"**{g['guard_name']}** (`{g['guard_id']}`)  \n🔵 **Deployed** · `{g['allocation_type']}`")
                    gc2.caption(f"Assigned: {str(g.get('assigned_at') or '-')[:19].replace('T', ' ')}")
                    other_zones = [oz for oz in zone_choices if oz != zb["zone_id"]]
                    if other_zones:
                        dest = gc3.selectbox("Transfer to", other_zones, key=f"st_tr_sel_{g['guard_id']}", label_visibility="collapsed")
                        if gc3.button("Transfer", key=f"st_tr_btn_{g['guard_id']}", use_container_width=True):
                            rt_alloc.transfer_guard(g["guard_id"], dest, reason="Streamlit board transfer")
                            st.rerun()
                    if gc4.button("Release", key=f"st_rel_btn_{g['guard_id']}", use_container_width=True):
                        rt_alloc.release_guard(g["guard_id"], reason="Streamlit board release", force=True)
                        st.rerun()

    st.markdown("### Available Guard Pool (Unassigned)")
    if not board["available_pool"]:
        st.info("No eligible unassigned guards available.")
    else:
        for ag in board["available_pool"]:
            ac1, ac2, ac3 = st.columns([3, 3, 2])
            ac1.markdown(f"**{ag['guard_name']}** (`{ag['guard_id']}`) · 🟢 **Available**")
            target_z = ac2.selectbox("Zone", zone_choices or ["ZONE_1"], key=f"st_asg_sel_{ag['guard_id']}", label_visibility="collapsed")
            if ac3.button("Assign Guard", key=f"st_asg_btn_{ag['guard_id']}", type="primary", use_container_width=True):
                rt_alloc.manual_assign_guards(target_z, [ag["guard_id"]], reason="Streamlit board quick assign")
                st.rerun()

    if board["inactive_pool"]:
        st.caption(
            "Offline / Unavailable: "
            + ", ".join(f"{x['guard_name']} ({x['guard_id']} - {x['status']})" for x in board["inactive_pool"])
        )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    # Standard database metrics fallback for existing override controls below
    total_guards = facility.total_guards if facility else 20
    alloc_result = allocate_guards(zones, guards, risk_records, total_guards=total_guards)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # Action Toolbar
    col_act1, col_act2 = st.columns(2)
    if col_act1.button("⚡ RE-RUN AUTO GUARD ALLOCATION", use_container_width=True):
        recommended_map = alloc_result["allocation"]
        for g in apply_auto_allocation(guards, recommended_map):
            db.save_guard(g)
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
        locked = overridden_zones(guards)
        for z in zones:
            curr_cnt = sum(1 for g in guards if g.assigned_zone == z.id)
            new_val = st.number_input(f"Manual Guards for {z.name} ({z.id})", min_value=0,
                                      max_value=max(total_guards, len(guards), 1), value=curr_cnt, key=f"ov_{z.id}")
            c_apply, c_clear = st.columns(2)
            if z.id in locked:
                c_apply.caption("🔒 Manual override active")
            if c_apply.button(f"Apply Override for {z.id}", key=f"btn_ov_{z.id}"):
                changed, actual = apply_manual_override(guards, z.id, int(new_val))
                for g in changed:
                    db.save_guard(g)
                db.log_event("GUARD_REALLOCATION", z.id, f"Manual override applied: {actual} guards assigned.")
                if actual < new_val:
                    st.warning(f"Only {actual} guards could be assigned to {z.id} (others are locked by overrides).")
                else:
                    st.success(f"Manual override set to {actual} guards for Zone {z.id}.")
                st.rerun()
            if c_clear.button(f"Clear override for {z.id}", key=f"btn_clr_{z.id}", disabled=z.id not in locked):
                for g in clear_override(guards, z.id):
                    db.save_guard(g)
                db.log_event("GUARD_REALLOCATION", z.id, "Manual override cleared; zone returned to auto allocation.")
                st.rerun()

    st.markdown("---")
    st.subheader("📡 Smart Guard Dispatch & Acknowledgement")
    avail_guards = [g for g in guards if g.status == "AVAILABLE"]
    st.caption(
        f"Available Reserve Guards ({len(avail_guards)}): "
        + (", ".join(f"{g.id}" for g in avail_guards) if avail_guards else "None currently available")
    )

    if zones:
        d_col1, d_col2, d_col3, d_col4 = st.columns([2, 2, 3, 1.5])
        selected_gid = d_col1.selectbox(
            "Available Guard",
            options=[g.id for g in avail_guards] if avail_guards else ["(None Available)"],
            disabled=not avail_guards,
            key="st_dispatch_guard",
        )
        zone_opts = {f"{z.id} - {z.name}": z for z in zones}
        selected_z_label = d_col2.selectbox("Affected Zone", options=list(zone_opts.keys()), key="st_dispatch_zone")
        dispatch_reason = d_col3.text_input("Dispatch Reason", value="Dispatched to affected sector", key="st_dispatch_reason")
        if d_col4.button("Dispatch", disabled=not avail_guards, use_container_width=True, key="st_btn_dispatch"):
            target_z = zone_opts[selected_z_label]
            target_g = next((g for g in guards if g.id == selected_gid), None)
            if target_g:
                now_iso = datetime.now().isoformat(timespec="seconds")
                aid = f"DSP-{datetime.now().strftime('%H%M%S')}-{target_g.id}"
                r_rec = risk_records.get(target_z.id)
                db.save_guard_assignment({
                    "assignment_id": aid,
                    "guard_id": target_g.id,
                    "guard_name": target_g.name,
                    "zone_id": target_z.id,
                    "zone_name": target_z.name,
                    "risk_level": r_rec.risk_level if r_rec else "WARNING",
                    "risk_score": r_rec.risk_score if r_rec else 0.0,
                    "reason": dispatch_reason,
                    "status": "Pending",
                    "assigned_at": now_iso,
                    "acknowledged": False,
                    "manual": True,
                })
                target_g.status = "ASSIGNED"
                target_g.assigned_zone = target_z.id
                db.save_guard(target_g)
                db.log_event("GUARD_REALLOCATION", target_z.id, f"Dispatched {target_g.id} ({aid}) at {now_iso}.")
                st.success(f"Dispatched {target_g.id} to {target_z.name} (Pending acknowledgement).")
                st.rerun()

    st_assignments = db.get_guard_assignments(limit=30)
    if st_assignments:
        for asg in st_assignments:
            aid = asg["assignment_id"]
            st_val = asg.get("status", "Pending")
            r1, r2, r3, r4, r5 = st.columns([1.4, 1.5, 2.2, 1.4, 2.5])
            r1.markdown(f"**{aid}**  \n`{asg['guard_id']}`")
            r2.markdown(f"**{asg['zone_id']}**  \n{asg.get('zone_name', '')}")
            r3.caption(f"Assigned: {asg['assigned_at']}\n{asg.get('reason', '')}")
            r4.markdown(f"**{st_val}**")
            with r5:
                b1, b2, b3 = st.columns(3)
                if st_val == "Pending" and b1.button("Acknowledge", key=f"st_ack_{aid}"):
                    asg["status"] = "Accepted"
                    asg["acknowledged"] = True
                    asg["acknowledged_at"] = datetime.now().isoformat(timespec="seconds")
                    db.save_guard_assignment(asg)
                    st.rerun()
                if st_val in ("Pending", "Accepted") and b2.button("On Duty", key=f"st_duty_{aid}"):
                    now_iso = datetime.now().isoformat(timespec="seconds")
                    asg["status"] = "On Duty"
                    asg["acknowledged"] = True
                    asg["acknowledged_at"] = asg.get("acknowledged_at") or now_iso
                    asg["on_duty_at"] = now_iso
                    db.save_guard_assignment(asg)
                    st.rerun()
                if st_val in ("Pending", "Accepted", "On Duty") and b3.button("Complete", key=f"st_done_{aid}"):
                    now_iso = datetime.now().isoformat(timespec="seconds")
                    asg["status"] = "Completed"
                    asg["completed_at"] = now_iso
                    db.save_guard_assignment(asg)
                    g_obj = next((g for g in guards if g.id == asg["guard_id"]), None)
                    if g_obj:
                        g_obj.status = "AVAILABLE"
                        g_obj.assigned_zone = None
                        g_obj.manual_override = False
                        db.save_guard(g_obj)
                    st.rerun()
    else:
        st.info("No dispatch assignments recorded yet.")

    st.markdown("---")
    st.subheader("🪪 Persistent Guard Directory, Transfer & Audit History")
    shared_alloc = RealtimeGuardAllocator(db=db)

    with st.expander("➕ Register New Guard (Persistent GRD-1001+ ID)"):
        rc1, rc2, rc3 = st.columns([3, 2, 1.5])
        new_g_name = rc1.text_input("Guard Name", key="st_reg_g_name", placeholder="e.g. Rajesh Kumar")
        new_g_status = rc2.selectbox("Initial Status", ["AVAILABLE", "OFFLINE", "UNAVAILABLE"], key="st_reg_g_status")
        if rc3.button("Register Guard", key="st_btn_reg_guard", use_container_width=True):
            try:
                created = shared_alloc.register_guard(name=new_g_name, status=new_g_status, admin_id="streamlit_admin")
                st.success(f"Registered {created['guard_id']} ({created['guard_name']})")
                st.rerun()
            except ValueError as ve:
                st.error(str(ve))

    # Guard Directory Table
    if guards:
        dir_rows = [
            {
                "Guard ID": g.id,
                "Name": g.name,
                "Status": g.status,
                "Assigned Zone": g.assigned_zone or "—",
                "Allocation Type": getattr(g, "allocation_type", "Automatic"),
                "Assigned At": getattr(g, "assigned_at", None) or "—",
                "Updated At": getattr(g, "updated_at", None) or "—",
            }
            for g in guards
        ]
        st.dataframe(pd.DataFrame(dir_rows), use_container_width=True, hide_index=True)

    # Transfer / Release Controls
    assigned_list = [g for g in guards if g.assigned_zone]
    if assigned_list and zones:
        st.markdown("#### 🔄 Transfer or Release Assigned Guard")
        tc1, tc2, tc3, tc4, tc5 = st.columns([2, 2, 2.5, 1.3, 1.3])
        sel_tr_gid = tc1.selectbox(
            "Assigned Guard",
            options=[g.id for g in assigned_list],
            key="st_tr_gid",
        )
        sel_tr_zone = tc2.selectbox(
            "Destination Zone",
            options=[z.id for z in zones],
            key="st_tr_zone",
        )
        tr_reason = tc3.text_input("Reason", value="Admin tactical transfer", key="st_tr_reason")
        if tc4.button("Transfer", key="st_btn_transfer", use_container_width=True):
            try:
                shared_alloc.transfer_guard(sel_tr_gid, sel_tr_zone, reason=tr_reason, admin_id="streamlit_admin")
                st.success(f"Transferred {sel_tr_gid} to {sel_tr_zone}.")
                st.rerun()
            except ValueError as ve:
                st.error(str(ve))
        if tc5.button("Release", key="st_btn_release", use_container_width=True):
            try:
                shared_alloc.release_guard(sel_tr_gid, reason=tr_reason, admin_id="streamlit_admin", force=True)
                st.success(f"Released {sel_tr_gid} back to AVAILABLE.")
                st.rerun()
            except ValueError as ve:
                st.error(str(ve))

    # Allocation History & Guard Alerts
    st_hist = db.get_allocation_history(limit=50)
    if st_hist:
        with st.expander(f"📜 Allocation History ({len(st_hist)} events)"):
            st.dataframe(pd.DataFrame(list(reversed(st_hist))), use_container_width=True, hide_index=True)

    st_galerts = db.get_guard_alerts(limit=25)
    if st_galerts:
        with st.expander(f"🔔 Guard Alerts & Notifications ({len(st_galerts)})"):
            st.dataframe(pd.DataFrame(st_galerts), use_container_width=True, hide_index=True)
