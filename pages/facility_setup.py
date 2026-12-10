import streamlit as st
from src.database.models import Facility, Zone

def render_facility_setup():
    db = st.session_state.db
    facility = db.get_facility()
    zones = db.get_all_zones()

    st.title("🏗️ Facility & Zone Layout Configuration")
    st.caption("Configure facility metadata, zone area capacities, expected crowd movement directions, and minimum guard allocations.")

    # --- FACILITY METADATA EDITOR ---
    with st.expander("🏢 **Facility Metadata & Security Guard Pool**", expanded=True):
        f_types = ["Event Ground", "Stadium", "Transit Hub", "Shopping Mall", "Religious Complex", "Open Ground"]
        default_type_idx = f_types.index(facility.facility_type) if (facility and facility.facility_type in f_types) else 0
        f_name = st.text_input("Facility Name", value=facility.name if facility else "College Festival Ground")
        f_type = st.selectbox("Facility Type", f_types, index=default_type_idx)
        f_guards = st.number_input("Total Available Security Guards", min_value=1, max_value=500, value=facility.total_guards if facility else 20)

        if st.button("💾 SAVE FACILITY METADATA", use_container_width=True):
            db.save_facility(Facility(
                id=facility.id if facility else "FAC_MAIN",
                name=f_name,
                facility_type=f_type,
                total_guards=int(f_guards)
            ))
            st.success("Facility metadata saved successfully to SQLite database!")
            st.rerun()

    st.markdown("---")

    # --- ZONES MANAGEMENT TABLE & BUILDER ---
    st.subheader("📍 Zone Definitions & Spatial Boundaries")

    col_list, col_form = st.columns([7, 5])

    with col_list:
        st.markdown("### Active Facility Zones")
        for z in zones:
            with st.expander(f"📍 **{z.id}**: {z.name} (Cap: {z.capacity} | Area: {z.area}m²)"):
                st.write(f"- **Expected Movement Direction:** {z.expected_direction}")
                st.write(f"- **Minimum Guards Required:** {z.minimum_guards}")
                st.write(f"- **Zone Priority Level:** Priority {z.priority}")
                st.write(f"- **Coordinates (x1, y1, x2, y2):** ({z.x1}, {z.y1}, {z.x2}, {z.y2})")

                if st.button(f"🗑️ Delete {z.id}", key=f"del_{z.id}"):
                    db.delete_zone(z.id)
                    st.success(f"Zone {z.id} deleted.")
                    st.rerun()

    with col_form:
        st.markdown("### Add / Edit Zone")
        with st.form("zone_form", clear_on_submit=True):
            z_id = st.text_input("Zone ID (e.g., ZONE_F)", value=f"ZONE_{chr(65 + len(zones))}")
            z_name = st.text_input("Zone Name", value="New Sector Pathway")
            z_area = st.number_input("Zone Area (sq meters)", min_value=10.0, max_value=5000.0, value=150.0)
            z_capacity = st.number_input("Maximum Person Capacity", min_value=10, max_value=10000, value=200)
            z_dir = st.selectbox("Expected Crowd Direction", ["RIGHT", "LEFT", "UP", "DOWN", "UP-RIGHT", "DOWN-RIGHT", "UP-LEFT", "DOWN-LEFT"])
            z_min_guards = st.number_input("Minimum Assigned Guards", min_value=0, max_value=20, value=1)
            z_priority = st.slider("Zone Priority Weight (1=Low, 5=Critical)", 1, 5, 2)

            st.caption("Spatial Video Bounding Rectangle Coordinates:")
            c1, c2 = st.columns(2)
            z_x1 = c1.number_input("X1", value=0.0)
            z_y1 = c1.number_input("Y1", value=0.0)
            z_x2 = c2.number_input("X2", value=640.0)
            z_y2 = c2.number_input("Y2", value=360.0)

            submitted = st.form_submit_button("➕ SAVE / UPDATE ZONE")
            if submitted:
                clean_id = z_id.strip().upper()
                clean_name = z_name.strip()
                if not clean_id or not clean_name:
                    st.error("Zone ID and Zone Name cannot be empty.")
                elif float(z_x2) <= float(z_x1) or float(z_y2) <= float(z_y1):
                    st.error("Bounding rectangle requires X2 > X1 and Y2 > Y1.")
                else:
                    new_zone = Zone(
                        id=clean_id,
                        facility_id=facility.id if facility else "FAC_MAIN",
                        name=clean_name,
                        area=float(z_area),
                        capacity=int(z_capacity),
                        expected_direction=z_dir,
                        minimum_guards=int(z_min_guards),
                        priority=int(z_priority),
                        x1=float(z_x1), y1=float(z_y1),
                        x2=float(z_x2), y2=float(z_y2)
                    )
                    db.upsert_zone(new_zone)
                    st.success(f"Zone {clean_id} successfully saved!")
                    st.rerun()
