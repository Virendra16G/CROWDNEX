import pytest
from streamlit.testing.v1 import AppTest

from src.database.db import DatabaseManager
from src.database.models import Alert, Guard, Observation, Recommendation, RiskRecord, Zone
from src.utils.guard_ops import (
    apply_auto_allocation,
    apply_manual_override,
    clear_override,
    latest_risk_by_zone,
    reconcile_guard_count,
)


def test_guard_ops_override_and_resize():
    guards = [Guard(id=f"GUARD_{i:02d}", name=f"Guard {i:02d}") for i in range(1, 6)]
    # Resize up to 7
    to_add, to_del = reconcile_guard_count(guards, 7)
    assert len(to_add) == 2 and not to_del
    guards.extend(to_add)

    # Manual override zone Z1 = 3 guards
    _, cnt = apply_manual_override(guards, "Z1", 3)
    assert cnt == 3
    assert sum(1 for g in guards if g.assigned_zone == "Z1" and g.manual_override) == 3

    # Manual override zone Z2 = 4 guards (must NOT steal Z1's overridden guards)
    _, cnt2 = apply_manual_override(guards, "Z2", 4)
    assert cnt2 == 4
    assert sum(1 for g in guards if g.assigned_zone == "Z1") == 3

    # Manual override down to 0
    _, cnt_zero = apply_manual_override(guards, "Z1", 0)
    assert cnt_zero == 0
    assert sum(1 for g in guards if g.assigned_zone == "Z1") == 0

    # Clear override returns Z2 guards to auto pool
    clear_override(guards, "Z2")
    assert not any(g.manual_override for g in guards)

    apply_auto_allocation(guards, {"Z1": 2, "Z2": 3})
    assert sum(1 for g in guards if g.assigned_zone == "Z1") == 2
    assert sum(1 for g in guards if g.assigned_zone == "Z2") == 3

    # Latest risk helper chooses newest record even when list is newest-first
    recs = [
        RiskRecord(id=2, zone_id="Z1", risk_score=88.0, risk_level="CRITICAL"),
        RiskRecord(id=1, zone_id="Z1", risk_score=12.0, risk_level="SAFE"),
    ]
    assert latest_risk_by_zone(recs, newest_first=True)["Z1"].risk_score == 88.0


def test_dashboard_alert_dedup_above_five_active_alerts(tmp_path):
    db = DatabaseManager(str(tmp_path / "dedup.db"))
    zid = db.get_all_zones()[0].id
    # Insert 6 active alerts for other zones/severities
    for i in range(6):
        db.add_alert(Alert(zone_id=zid, severity=f"SEV_{i}", risk_score=60.0, message="Test", status="ACTIVE"))
    db.add_alert(Alert(zone_id=zid, severity="CRITICAL", risk_score=90.0, message="Target", status="ACTIVE"))

    # Even with >6 active alerts, has_active_alert checks ALL active rows
    assert db.has_active_alert(zid, "CRITICAL") is True
    assert db.has_active_alert(zid, "HIGH RISK") is False
    assert len(db.get_alerts(status="ACTIVE", limit=None)) == 7


def test_recommendation_model_and_zone_fk_ingestion(tmp_path):
    db = DatabaseManager(str(tmp_path / "ingest.db"))
    # Discovered zone not yet in DB must be upserted before Observation/Risk/Alert/Recommendation
    new_z = Zone(id="ZONE_99", facility_id="FAC_MAIN", name="Discovered Sector", area=90.0, capacity=120)
    db.upsert_zone(new_z)
    db.add_observation(Observation(zone_id="ZONE_99", people_count=55, density=0.61))
    db.add_risk_record(RiskRecord(zone_id="ZONE_99", risk_score=76.0, risk_level="CRITICAL", primary_reason="Peak density"))
    db.add_alert(Alert(zone_id="ZONE_99", severity="CRITICAL", risk_score=76.0, message="Video Audit", status="ACTIVE"))
    db.add_recommendation(Recommendation(zone_id="ZONE_99", action="Deploy guards", priority="IMMEDIATE", reason="High risk"))

    assert len(db.get_recommendations(limit=10)) == 1


def test_streamlit_apptest_all_pages_and_edge_cases(tmp_path):
    db = DatabaseManager(str(tmp_path / "st_test.db"))
    # Set first zone capacity to 0 to verify zero-capacity safety on Dashboard
    zones = db.get_all_zones()
    zones[0].capacity = 0
    db.upsert_zone(zones[0])

    from core.auth import AuthService
    auth = AuthService(db=db)
    auth.create_admin_user("st_admin", "st_admin@crowdnex.test", "StAdmin!2026")
    st_sess = auth.authenticate_and_create_session("st_admin", "StAdmin!2026")

    at = AppTest.from_file("app.py", default_timeout=45)
    at.session_state["db"] = db
    at.session_state["auth_session_id"] = st_sess["session_id"]
    at.session_state["mode"] = "DEMO"
    at.run()
    assert not at.exception

    # Navigate across every page button in the sidebar
    nav_keys = [
        "nav_Dashboard",
        "nav_Live Monitoring",
        "nav_Facility Setup",
        "nav_Zones",
        "nav_Guards",
        "nav_Alerts",
        "nav_Recommendations",
        "nav_Analytics",
        "nav_Settings",
        "nav_System Overview",
    ]
    for key in nav_keys:
        at.button(key).click().run()
        assert not at.exception, f"Exception on Streamlit page {key}: {at.exception}"

    # Empty zones safety check on Dashboard
    for z in db.get_all_zones():
        db.delete_zone(z.id)
    at.button("nav_Dashboard").click().run()
    assert not at.exception
