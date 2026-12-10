import pytest
from fastapi.testclient import TestClient

import backend.main as main_mod
from tests.auth_helpers import login_test_client
from backend.guards.guard_allocator import RealtimeGuardAllocator
from src.database.db import DatabaseManager


def _sample_zones():
    return [
        {"id": "ZONE_1", "name": "Gate Critical", "capacity": 50, "minimum_guards": 1, "priority": 3},
        {"id": "ZONE_2", "name": "Hall High", "capacity": 50, "minimum_guards": 1, "priority": 2},
        {"id": "ZONE_3", "name": "Plaza Warn", "capacity": 50, "minimum_guards": 1, "priority": 2},
        {"id": "ZONE_4", "name": "Exit Safe", "capacity": 50, "minimum_guards": 1, "priority": 1},
    ]


def test_deployment_config_validation_and_session_persistence(tmp_path):
    db_file = str(tmp_path / "deploy_cfg.db")
    db = DatabaseManager(db_path=db_file)
    alloc = RealtimeGuardAllocator(db=db)

    cfg = alloc.get_deployment_config()
    assert cfg["total_available_in_db"] == 20

    # Reject exceeding available DB guards
    with pytest.raises(ValueError, match="exceeds available"):
        alloc.configure_deployment(approved_guards=25, video_source="crowd.mp4")

    # Approve 15 of 20 guards -> 5 remaining undeployed
    saved = alloc.configure_deployment(approved_guards=15, video_source="crowd.mp4", admin_id="admin_1")
    assert saved["approved_guards"] == 15
    assert saved["undeployed_guards"] == 5
    sid = saved["session_id"]
    assert sid.startswith("VID-")

    # Simulate restart: fresh DatabaseManager + RealtimeGuardAllocator restores session & limit
    db2 = DatabaseManager(db_path=db_file)
    alloc2 = RealtimeGuardAllocator(db=db2)
    restored = alloc2.get_deployment_config()
    assert restored["session_id"] == sid
    assert restored["approved_guards"] == 15
    assert restored["undeployed_guards"] == 5
    assert restored["total_registered_guards"] == 20


def test_initial_allocation_risk_priority_unmet_and_additional_approval(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "priority_deploy.db"))
    alloc = RealtimeGuardAllocator(db=db, stability_seconds=5.5, cooldown_seconds=0.0)
    alloc.configure_deployment(approved_guards=6, video_source="temple.mp4")

    zones = _sample_zones()
    risks = {
        "ZONE_1": {"risk_score": 94.0, "risk_level": "CRITICAL", "people_count": 55, "utilization": 110.0},
        "ZONE_2": {"risk_score": 78.0, "risk_level": "HIGH RISK", "people_count": 42, "utilization": 84.0},
        "ZONE_3": {"risk_score": 52.0, "risk_level": "WARNING", "people_count": 25, "utilization": 50.0},
        "ZONE_4": {"risk_score": 12.0, "risk_level": "SAFE", "people_count": 5, "utilization": 10.0},
    }

    res = alloc.allocate(zones, risks, total_guards=6, now=0.0, is_initial=True)
    # Strict limit enforcement: never exceeds approved 6
    assert res["allocated_guards"] == 6
    assert res["approved_deployment"] == 6
    assert res["currently_assigned_guards"] == 6
    assert res["remaining_approved_guards"] == 0
    assert res["undeployed_guards"] == 14
    assert res["unmet_requirements"] > 0
    assert res["additional_deployment_needed"] is True

    by_zone = {a["zone_id"]: a for a in res["allocations"]}
    # CRITICAL + HIGH RISK prioritized over SAFE
    assert by_zone["ZONE_1"]["recommended_guards"] >= by_zone["ZONE_4"]["recommended_guards"]
    assert by_zone["ZONE_2"]["recommended_guards"] >= by_zone["ZONE_4"]["recommended_guards"]

    # No duplicate guard IDs across zones and all IDs are persistent GRD-*
    assigned_ids = [aid for a in res["allocations"] for aid in a["assigned_guard_ids"]]
    assert len(assigned_ids) == 6
    assert len(set(assigned_ids)) == 6
    assert all(gid.startswith("GRD-") for gid in assigned_ids)

    # Confirm 14 undeployed guards remain AVAILABLE and unassigned
    avail_ids = {g["guard_id"] for g in alloc.get_available_guards()}
    assert len(avail_ids) == 14
    assert avail_ids.isdisjoint(set(assigned_ids))

    # Admin confirms +4 additional guards -> new approved limit = 10
    upd = alloc.approve_additional_deployment(additional_count=4, admin_id="admin_1")
    assert upd["approved_guards"] == 10
    assert upd["undeployed_guards"] == 10

    res2 = alloc.allocate(zones, risks, total_guards=10, now=1.0, is_initial=True)
    assert res2["allocated_guards"] == 10
    assert res2["undeployed_guards"] == 10


def test_stability_5_to_6s_respects_approved_limit(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "stab_deploy.db"))
    alloc = RealtimeGuardAllocator(db=db, stability_seconds=5.5, cooldown_seconds=0.0, min_assignment_duration=0.0)
    alloc.configure_deployment(approved_guards=8, video_source="gate.mp4")

    zones = _sample_zones()
    idle_risks = {
        z["id"]: {"risk_score": 10.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0}
        for z in zones
    }
    r0 = alloc.allocate(zones, idle_risks, total_guards=8, hold_reserve_when_idle=True, now=0.0, is_initial=True)
    assert r0["allocated_guards"] == 4
    assert r0["remaining_approved_guards"] == 4
    assert r0["undeployed_guards"] == 12

    # Spike in ZONE_1 < 5.5s -> stays at 4 assigned
    surge = dict(idle_risks)
    surge["ZONE_1"] = {"risk_score": 92.0, "risk_level": "CRITICAL", "people_count": 60, "utilization": 120.0}
    r_short = alloc.allocate(zones, surge, total_guards=8, now=3.0)
    assert r_short["allocated_guards"] == 4
    assert len(r_short["pending_reallocations"]) == 1

    # Sustained >= 5.5s -> uses remaining approved guards without touching undeployed 12
    r_sust = alloc.allocate(zones, surge, total_guards=8, now=9.0)
    assert r_sust["allocated_guards"] <= 8
    assert r_sust["undeployed_guards"] == 12


def test_fastapi_deployment_config_endpoints():
    client = login_test_client(TestClient(main_mod.app))
    orig_limit = main_mod.guard_allocator._approved_limit
    orig_sid = main_mod.guard_allocator._deployment_session_id
    orig_budget = main_mod.total_facility_guards
    try:
        r_get = client.get("/api/guards/deployment_config")
        assert r_get.status_code == 200
        avail = r_get.json()["total_available_in_db"]
        assert avail >= 1

        # Reject invalid count > DB available
        r_bad = client.post("/api/guards/deployment_config", json={"approved_guards": avail + 50, "video_source": "x.mp4"})
        assert r_bad.status_code == 400

        target = min(10, avail)
        r_set = client.post("/api/guards/deployment_config", json={"approved_guards": target, "video_source": "x.mp4"})
        assert r_set.status_code == 200
        body = r_set.json()
        assert body["approved_guards"] == target
        assert body["undeployed_guards"] == avail - target

        if avail > target:
            r_add = client.post("/api/guards/approve_additional", json={"additional_count": 1, "reason": "Test approval"})
            assert r_add.status_code == 200
            assert r_add.json()["approved_guards"] == target + 1
    finally:
        main_mod.guard_allocator._approved_limit = orig_limit
        main_mod.guard_allocator._deployment_session_id = orig_sid
        main_mod.total_facility_guards = orig_budget
        main_mod.guard_allocator.reset_dispatches(total_guards=orig_budget, clear_manual=True)
