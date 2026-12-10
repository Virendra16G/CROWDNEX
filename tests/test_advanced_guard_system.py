import concurrent.futures
import pytest
from fastapi.testclient import TestClient

from backend.guards.guard_allocator import RealtimeGuardAllocator
import backend.main as main_mod
from src.database.db import DatabaseManager
from tests.auth_helpers import login_test_client


def _make_zones():
    return [
        {"id": "ZONE_A", "name": "Gate A", "minimum_guards": 1, "priority": 3},
        {"id": "ZONE_B", "name": "Plaza B", "minimum_guards": 1, "priority": 2},
        {"id": "ZONE_C", "name": "Exit C", "minimum_guards": 1, "priority": 1},
    ]


# ------------------------------------------------------------------
# Initial Allocation (Scenarios 1 - 4)
# ------------------------------------------------------------------
def test_initial_allocation_counts_remaining_and_persistent_ids(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "init_alloc.db"))
    alloc = RealtimeGuardAllocator(db=db, stability_seconds=5.5)

    # DB seeds 20 persistent GRD-1001..GRD-1020
    ids_before = [g.id for g in db.get_all_guards()]
    assert len(ids_before) == 20
    assert ids_before[0] == "GRD-1001"

    zones = _make_zones()
    risks = {
        "ZONE_A": {"risk_score": 70.0, "risk_level": "HIGH RISK", "people_count": 60, "utilization": 75.0},
        "ZONE_B": {"risk_score": 35.0, "risk_level": "WARNING", "people_count": 30, "utilization": 40.0},
        "ZONE_C": {"risk_score": 10.0, "risk_level": "SAFE", "people_count": 5, "utilization": 10.0},
    }
    res = alloc.allocate(zones, risks, total_guards=10, now=100.0, is_initial=True)

    assert res["allocated_guards"] == 10
    assert res["remaining_guards"] == len(res["available_guards"])
    by_zone = {a["zone_id"]: a["recommended_guards"] for a in res["allocations"]}
    assert by_zone["ZONE_A"] > by_zone["ZONE_B"] >= by_zone["ZONE_C"]
    # Guard IDs remain unchanged after allocation / upload
    ids_after = [g.id for g in db.get_all_guards()]
    assert ids_after == ids_before


def test_remaining_available_guards_shown_when_idle(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "idle_rem.db"))
    alloc = RealtimeGuardAllocator(db=db)
    zones = _make_zones()
    risks = {
        "ZONE_A": {"risk_score": 5.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0},
        "ZONE_B": {"risk_score": 5.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0},
        "ZONE_C": {"risk_score": 5.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0},
    }
    res = alloc.allocate(zones, risks, total_guards=20, hold_reserve_when_idle=True, now=1.0, is_initial=True)
    assert res["allocated_guards"] == 3  # 1 minimum per zone
    assert res["remaining_guards"] == 17  # 20 registered - 3 assigned = 17 AVAILABLE
    assert res["guard_status_counts"]["AVAILABLE"] == 17


# ------------------------------------------------------------------
# Stability Validation (Scenarios 5 - 10)
# ------------------------------------------------------------------
def test_stability_validation_5_to_6s_cancel_hysteresis_and_cooldown():
    alloc = RealtimeGuardAllocator(
        initial_guards=8, stability_seconds=5.5, cooldown_seconds=8.0, min_assignment_duration=10.0
    )
    zones = _make_zones()
    safe_risks = {
        "ZONE_A": {"risk_score": 10.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0},
        "ZONE_B": {"risk_score": 10.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0},
        "ZONE_C": {"risk_score": 10.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0},
    }
    r0 = alloc.allocate(zones, safe_risks, total_guards=8, hold_reserve_when_idle=True, now=0.0, is_initial=True)
    init_a = {a["zone_id"]: a["recommended_guards"] for a in r0["allocations"]}["ZONE_A"]
    assert init_a == 1

    # Small density fluctuation within SAFE -> no reallocation, no pending
    fluct_risks = dict(safe_risks)
    fluct_risks["ZONE_A"] = {"risk_score": 18.0, "risk_level": "SAFE", "people_count": 9, "utilization": 18.0}
    r_fluct = alloc.allocate(zones, fluct_risks, total_guards=8, now=1.0)
    assert {a["zone_id"]: a["recommended_guards"] for a in r_fluct["allocations"]}["ZONE_A"] == 1
    assert len(r_fluct["pending_reallocations"]) == 0

    # Crowd increase lasting < 5s (at t=2.0 and t=5.0 -> 3.0s elapsed < 5.5s): still held steady
    crit_risks = dict(safe_risks)
    crit_risks["ZONE_A"] = {"risk_score": 92.0, "risk_level": "CRITICAL", "people_count": 85, "utilization": 92.0}
    r_t2 = alloc.allocate(zones, crit_risks, total_guards=8, now=2.0)
    assert {a["zone_id"]: a["recommended_guards"] for a in r_t2["allocations"]}["ZONE_A"] == 1
    assert len(r_t2["pending_reallocations"]) == 1

    r_t5 = alloc.allocate(zones, crit_risks, total_guards=8, now=5.0)
    assert {a["zone_id"]: a["recommended_guards"] for a in r_t5["allocations"]}["ZONE_A"] == 1

    # Return to normal before 5.5s completes -> cancels pending reallocation
    r_cancel = alloc.allocate(zones, safe_risks, total_guards=8, now=6.0)
    assert {a["zone_id"]: a["recommended_guards"] for a in r_cancel["allocations"]}["ZONE_A"] == 1
    assert len(r_cancel["pending_reallocations"]) == 0

    # Sustained crowd increase for >= 5.5s (t=10.0 -> t=16.0): commits additional guards cleanly
    alloc.allocate(zones, crit_risks, total_guards=8, now=10.0)
    r_commit = alloc.allocate(zones, crit_risks, total_guards=8, now=16.0)
    after_a = {a["zone_id"]: a["recommended_guards"] for a in r_commit["allocations"]}["ZONE_A"]
    assert after_a > init_a
    assert len(r_commit["pending_reallocations"]) == 0

    # Cooldown prevents immediate flip-flop right after reallocation (t=17.0)
    r_cool = alloc.allocate(zones, safe_risks, total_guards=8, now=17.0)
    assert {a["zone_id"]: a["recommended_guards"] for a in r_cool["allocations"]}["ZONE_A"] == after_a


# ------------------------------------------------------------------
# Manual Admin Operations (Scenarios 11 - 18)
# ------------------------------------------------------------------
def test_manual_assign_transfer_release_protection_and_emergency(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "manual_ops.db"))
    alloc = RealtimeGuardAllocator(db=db, stability_seconds=5.5)

    # Register a new persistent guard
    reg = alloc.register_guard("Officer Priya", status="AVAILABLE", admin_id="admin_1")
    assert reg["guard_id"].startswith("GRD-")

    # Offline guard cannot be assigned
    off = alloc.register_guard("Officer Offline", status="OFFLINE", admin_id="admin_1")
    with pytest.raises(ValueError):
        alloc.manual_assign_guards("ZONE_A", [off["guard_id"]], reason="Should fail")

    # Assign 1 guard, then 2 additional guards immediately (no 5-6s wait)
    r1 = alloc.manual_assign_guards("ZONE_A", ["GRD-1001"], reason="Initial boost", admin_id="admin_1")
    assert r1["assigned_count"] == 1
    r2 = alloc.manual_assign_guards("ZONE_A", ["GRD-1002", "GRD-1003"], reason="Gate surge", admin_id="admin_1")
    assert r2["assigned_count"] == 2

    # Selecting already assigned guard fails
    with pytest.raises(ValueError):
        alloc.manual_assign_guards("ZONE_B", ["GRD-1001"], reason="Double assign blocked")

    # Manual assignments remain protected from normal automatic allocation
    zones = _make_zones()
    safe_risks = {z["id"]: {"risk_score": 5.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0} for z in zones}
    res_auto = alloc.allocate(zones, safe_risks, total_guards=10, hold_reserve_when_idle=True, now=1.0, is_initial=True)
    by_z = {a["zone_id"]: a for a in res_auto["allocations"]}
    assert by_z["ZONE_A"]["recommended_guards"] >= 3
    assert "GRD-1001" in by_z["ZONE_A"]["assigned_guard_ids"]

    # Transfer guard preserves ID and updates both zones + history
    tr = alloc.transfer_guard("GRD-1001", "ZONE_B", reason="Move to Plaza B", admin_id="admin_1")
    assert tr["guard_id"] == "GRD-1001"
    assert tr["zone_id"] == "ZONE_B"

    # Release guard returns it to AVAILABLE
    rel = alloc.release_guard("GRD-1002", reason="Shift completed", admin_id="admin_1")
    assert rel["status"] == "Completed"
    assert alloc.get_guard_details("GRD-1002")["status"] == "AVAILABLE"

    # Emergency escalation requests authorized review without silently overwriting manual
    emg = alloc.request_emergency_escalation("ZONE_C", requested_guards=2, reason="Critical choke point")
    assert emg["status"] == "AWAITING_REVIEW"
    assert alloc.get_guard_details("GRD-1001")["assigned_zone"] == "ZONE_B"

    # Audit history distinguishes event types
    hist_types = {h["event_type"] for h in db.get_allocation_history()}
    assert {"GUARD REGISTERED", "MANUAL ASSIGNMENT", "MANUAL TRANSFER", "MANUAL RELEASE"}.issubset(hist_types)


# ------------------------------------------------------------------
# Persistence, Concurrency, Multi-Zone & Consistency (Scenarios 19 - 24)
# ------------------------------------------------------------------
def test_restart_persistence_simultaneous_requests_and_consistency(tmp_path):
    db_file = str(tmp_path / "persist.db")
    db1 = DatabaseManager(db_path=db_file)
    a1 = RealtimeGuardAllocator(db=db1)
    new_g = a1.register_guard("Officer Persisted", status="AVAILABLE")
    a1.manual_assign_guards("ZONE_A", [new_g["guard_id"]], reason="Night shift", admin_id="admin_2")

    # Simulate application restart with fresh DB + Allocator
    db2 = DatabaseManager(db_path=db_file)
    a2 = RealtimeGuardAllocator(db=db2)
    restored = a2.get_guard_details(new_g["guard_id"])
    assert restored is not None
    assert restored["guard_name"] == "Officer Persisted"
    assert restored["status"] == "ASSIGNED"
    assert restored["assigned_zone"] == "ZONE_A"
    assert restored["allocation_type"] == "Manual"

    # Simultaneous manual assignment attempts on the same guard: only one can succeed
    target_gid = "GRD-1005"

    def try_assign(z):
        return a2.manual_assign_guards(z, [target_gid], reason="Race test")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(try_assign, f"ZONE_{c}") for c in ("A", "B", "C", "A")]
        successes = 0
        failures = 0
        for f in futs:
            try:
                f.result()
                successes += 1
            except ValueError:
                failures += 1
        assert successes == 1
        assert failures == 3


def test_fastapi_guard_management_endpoints_roundtrip():
    client = login_test_client(TestClient(main_mod.app))
    r_reg = client.post("/api/guards/register", json={"name": "API Guard Test", "status": "AVAILABLE"})
    assert r_reg.status_code == 200
    gid = r_reg.json()["guard"]["guard_id"]
    assert gid.startswith("GRD-")

    try:
        r_list = client.get(f"/api/guards/list?q={gid}")
        assert r_list.status_code == 200
        assert any(g["guard_id"] == gid for g in r_list.json()["guards"])

        r_det = client.get(f"/api/guards/{gid}")
        assert r_det.status_code == 200
        assert r_det.json()["guard"]["guard_id"] == gid

        r_man = client.post("/api/guards/manual_assign", json={
            "zone_id": "ZONE_1",
            "guard_ids": [gid],
            "reason": "API manual test",
        })
        assert r_man.status_code == 200

        r_tr = client.post("/api/guards/transfer", json={
            "guard_id": gid,
            "to_zone_id": "ZONE_2",
            "reason": "API transfer test",
        })
        assert r_tr.status_code == 200
        assert r_tr.json()["assignment"]["zone_id"] == "ZONE_2"

        r_rel = client.post("/api/guards/release", json={
            "guard_id": gid,
            "reason": "API release test",
            "force": True,
        })
        assert r_rel.status_code == 200

        r_hist = client.get("/api/guards/history")
        assert r_hist.status_code == 200
        assert len(r_hist.json()["history"]) > 0

        r_pend = client.get("/api/guards/pending")
        assert r_pend.status_code == 200
        assert "stability_config" in r_pend.json()
    finally:
        # Clean up test guard from shared DB so seeded state stays tidy
        main_mod.db.delete_guard(gid)
        main_mod.guard_allocator._guards.pop(gid, None)
