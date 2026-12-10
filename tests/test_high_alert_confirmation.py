import pytest
from fastapi.testclient import TestClient

import backend.main as main_mod
from backend.guards.guard_allocator import RealtimeGuardAllocator
from src.database.db import DatabaseManager
from tests.auth_helpers import login_test_client


def _zones():
    return [
        {"id": "ZONE_1", "name": "Temple Entrance", "capacity": 50, "minimum_guards": 1, "priority": 3},
        {"id": "ZONE_2", "name": "Courtyard", "capacity": 80, "minimum_guards": 1, "priority": 1},
    ]


def test_high_alert_no_auto_assign_dedup_escalation_and_actions(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "high_alert.db"))
    alloc = RealtimeGuardAllocator(db=db)
    zones = _zones()

    # Pre-assign 1 guard to ZONE_2 so we verify already-assigned guards never appear in available_guards
    alloc.manual_assign_guards("ZONE_2", ["GRD-1001"], reason="Baseline post")

    high_risks = {
        "ZONE_1": {
            "risk_score": 82.0,
            "risk_level": "HIGH RISK",
            "people_count": 46,
            "utilization": 92.0,
            "primary_reason": "High density + counterflow at Temple Entrance",
        },
        "ZONE_2": {"risk_score": 15.0, "risk_level": "SAFE", "people_count": 5, "utilization": 6.2},
    }

    # Evaluate alert: must NOT auto-assign any guard to ZONE_1
    notifs = alloc.evaluate_high_alert_notifications(zones, high_risks)
    assert len(notifs) == 1
    n1 = notifs[0]
    assert n1["zone_id"] == "ZONE_1"
    assert n1["risk_level"] == "HIGH RISK"
    assert n1["is_critical"] is False
    assert n1["current_guards"] == 0
    assert n1["recommended_additional"] >= 2
    assert "GRD-1001" not in {g["guard_id"] for g in n1["available_guards"]}
    # Verify ZONE_1 still has 0 guards until admin acts
    assert sum(1 for a in alloc._active_assignments.values() if a["zone_id"] == "ZONE_1") == 0

    # Action 3: Dismiss without changing assignments
    alloc.dismiss_alert_notification(n1["notification_id"], admin_id="admin_1")
    assert alloc.get_pending_alert_confirmations() == []
    assert sum(1 for a in alloc._active_assignments.values() if a["zone_id"] == "ZONE_1") == 0

    # Continuing HIGH RISK alert must NOT produce a duplicate popup
    assert alloc.evaluate_high_alert_notifications(zones, high_risks) == []

    # Escalation HIGH RISK -> CRITICAL MUST produce a new prominent CRITICAL popup
    crit_risks = dict(high_risks)
    crit_risks["ZONE_1"] = {
        "risk_score": 95.0,
        "risk_level": "CRITICAL",
        "people_count": 55,
        "utilization": 110.0,
        "primary_reason": "Critical crowd surge + abnormal movement",
    }
    crit_notifs = alloc.evaluate_high_alert_notifications(zones, crit_risks)
    assert len(crit_notifs) == 1
    n2 = crit_notifs[0]
    assert n2["notification_id"] != n1["notification_id"]
    assert n2["is_critical"] is True
    assert n2["risk_level"] == "CRITICAL"

    # Reject already-assigned guard in manual deploy
    with pytest.raises(ValueError, match="already assigned"):
        alloc.deploy_manual_for_alert(n2["notification_id"], ["GRD-1001"])

    # Action 2: Select Guards Manually using an eligible available guard
    chosen_gid = n2["available_guards"][0]["guard_id"]
    man_res = alloc.deploy_manual_for_alert(n2["notification_id"], [chosen_gid], admin_id="admin_1")
    assert len(man_res["deployed_assignments"]) == 1
    assert sum(1 for a in alloc._active_assignments.values() if a["zone_id"] == "ZONE_1") == 1
    assert alloc.get_pending_alert_confirmations() == []

    # Recover to SAFE then re-enter HIGH RISK -> triggers a fresh notification
    safe_risks = {
        "ZONE_1": {"risk_score": 15.0, "risk_level": "SAFE", "people_count": 5, "utilization": 10.0},
        "ZONE_2": {"risk_score": 15.0, "risk_level": "SAFE", "people_count": 5, "utilization": 6.2},
    }
    assert alloc.evaluate_high_alert_notifications(zones, safe_risks) == []
    re_notifs = alloc.evaluate_high_alert_notifications(zones, high_risks)
    assert len(re_notifs) == 1
    n3 = re_notifs[0]

    # Action 1: Deploy Recommended Guards
    rec_res = alloc.deploy_recommended_for_alert(n3["notification_id"], admin_id="admin_1")
    assert len(rec_res["deployed_assignments"]) == n3["recommended_additional"]
    hist_types = {h["event_type"] for h in db.get_allocation_history()}
    assert {"HIGH ALERT MANUAL DEPLOYMENT", "HIGH ALERT DEPLOYMENT"}.issubset(hist_types)


def test_high_alert_shortage_and_fastapi_endpoints(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "shortage.db"))
    alloc = RealtimeGuardAllocator(db=db)
    # Mark 19 of 20 guards UNAVAILABLE so only 1 guard remains available
    for i in range(1002, 1021):
        alloc.set_guard_status(f"GRD-{i}", "UNAVAILABLE")

    zones = _zones()
    crit_risks = {
        "ZONE_1": {"risk_score": 96.0, "risk_level": "CRITICAL", "people_count": 55, "utilization": 110.0},
    }
    notifs = alloc.evaluate_high_alert_notifications(zones, crit_risks)
    assert len(notifs) == 1
    assert notifs[0]["available_guards_count"] == 1
    assert notifs[0]["shortage"] >= 1

    # FastAPI endpoints roundtrip
    client = login_test_client(TestClient(main_mod.app))
    try:
        main_mod.guard_allocator.evaluate_high_alert_notifications(
            [z.to_dict() for z in main_mod.zone_mgr.get_all_zones()],
            {"ZONE_1": {"risk_score": 93.0, "risk_level": "CRITICAL", "people_count": 60, "utilization": 120.0}},
        )
        r_list = client.get("/api/guards/alert_notifications")
        assert r_list.status_code == 200
        api_notifs = r_list.json()["notifications"]
        assert len(api_notifs) >= 1
        nid = api_notifs[0]["notification_id"]

        r_dis = client.post("/api/guards/alert_notifications/dismiss", json={"notification_id": nid})
        assert r_dis.status_code == 200
        assert r_dis.json()["notification"]["status"] == "DISMISSED"
    finally:
        main_mod.guard_allocator.reset_dispatches(total_guards=main_mod.total_facility_guards, clear_manual=True)
