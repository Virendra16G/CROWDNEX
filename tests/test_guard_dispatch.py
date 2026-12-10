import re
from fastapi.testclient import TestClient
from tests.auth_helpers import login_test_client

from backend.guards.guard_allocator import RealtimeGuardAllocator
import backend.main as main_mod
from src.database.db import DatabaseManager


def test_guard_allocator_shows_available_guards_and_records_assignment_time():
    allocator = RealtimeGuardAllocator(initial_guards=5)
    avail = allocator.get_available_guards()
    assert len(avail) == 5
    assert [g["guard_id"] for g in avail] == [
        "GUARD_01", "GUARD_02", "GUARD_03", "GUARD_04", "GUARD_05"
    ]

    zones = [
        {"id": "ZONE_1", "name": "Main Gate", "minimum_guards": 1, "priority": 2},
        {"id": "ZONE_2", "name": "Exit Plaza", "minimum_guards": 1, "priority": 3},
    ]
    risks = {
        "ZONE_1": {"risk_score": 15.0, "risk_level": "SAFE", "people_count": 5, "utilization": 10.0},
        "ZONE_2": {"risk_score": 90.0, "risk_level": "CRITICAL", "people_count": 80, "utilization": 92.0},
    }
    res = allocator.allocate(zones, risks, total_guards=5)
    assert res["allocated_guards"] == 5
    assert res["available_guard_count"] == 0
    assert len(res["active_assignments"]) == 5

    for asg in res["active_assignments"]:
        assert asg["status"] == "Pending"
        assert asg["acknowledged"] is False
        assert asg["assigned_at"]
        assert re.match(r"^\d{2}:\d{2}:\d{2}$", asg["assigned_time"])


def test_guard_dispatch_acknowledge_and_full_lifecycle():
    allocator = RealtimeGuardAllocator(initial_guards=3)

    # Dispatch specific guard to affected zone
    asg = allocator.dispatch_guard(
        zone_id="ZONE_3",
        zone_name="Temple Entrance",
        guard_id="GUARD_02",
        risk_level="CRITICAL",
        risk_score=92.0,
        reason="High density + counterflow",
    )
    assert asg["guard_id"] == "GUARD_02"
    assert asg["zone_id"] == "ZONE_3"
    assert asg["status"] == "Pending"
    assert asg["assigned_at"]
    assert asg["acknowledged"] is False

    # Available guards count drops from 3 to 2
    avail_ids = [g["guard_id"] for g in allocator.get_available_guards()]
    assert avail_ids == ["GUARD_01", "GUARD_03"]

    # Acknowledge -> Accepted
    acked = allocator.acknowledge_assignment(asg["assignment_id"])
    assert acked["status"] == "Accepted"
    assert acked["acknowledged"] is True
    assert acked["acknowledged_at"] is not None

    # Accepted -> On Duty
    on_duty = allocator.update_assignment_status(asg["assignment_id"], "On Duty")
    assert on_duty["status"] == "On Duty"
    assert on_duty["on_duty_at"] is not None

    # Invalid backwards transition should raise ValueError
    try:
        allocator.update_assignment_status(asg["assignment_id"], "Pending")
        assert False, "Expected ValueError on backwards status transition"
    except ValueError:
        pass

    # On Duty -> Completed frees guard back into available pool
    completed = allocator.update_assignment_status(asg["assignment_id"], "Completed")
    assert completed["status"] == "Completed"
    assert completed["completed_at"] is not None
    assert len(allocator.get_available_guards()) == 3
    assert len(allocator.get_dispatch_snapshot()["completed_assignments"]) == 1

    # Cannot acknowledge an already Completed assignment
    try:
        allocator.acknowledge_assignment(asg["assignment_id"])
        assert False, "Expected ValueError on acknowledging completed assignment"
    except ValueError:
        pass


def test_manual_dispatch_preserved_during_auto_allocate():
    allocator = RealtimeGuardAllocator(initial_guards=4)
    asg = allocator.dispatch_guard(
        zone_id="ZONE_A",
        zone_name="Sector A",
        guard_id="GUARD_01",
        reason="VIP Gate Escalation",
    )
    allocator.acknowledge_assignment(asg["assignment_id"])

    zones = [
        {"id": "ZONE_A", "name": "Sector A", "minimum_guards": 0, "priority": 1},
        {"id": "ZONE_B", "name": "Sector B", "minimum_guards": 1, "priority": 2},
    ]
    risks = {
        "ZONE_A": {"risk_score": 0.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0},
        "ZONE_B": {"risk_score": 0.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0},
    }
    res = allocator.allocate(zones, risks, total_guards=4, hold_reserve_when_idle=True)
    alloc_map = {a["zone_id"]: a["recommended_guards"] for a in res["allocations"]}
    assert alloc_map["ZONE_A"] >= 1
    assert res["allocated_guards"] + res["unallocated_guards"] == 4
    active_ids = {a["assignment_id"]: a for a in res["active_assignments"]}
    assert active_ids[asg["assignment_id"]]["status"] == "Accepted"


def test_sqlite_guard_assignments_persistence(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "dispatch_test.db"))
    rec = {
        "assignment_id": "DSP-9001",
        "guard_id": "GUARD_01",
        "guard_name": "Guard 01",
        "zone_id": "ZONE_1",
        "zone_name": "Main Gate",
        "risk_level": "HIGH RISK",
        "risk_score": 78.5,
        "reason": "Density threshold exceeded",
        "status": "Pending",
        "assigned_at": "2026-12-09T16:40:00",
        "acknowledged": False,
        "manual": True,
    }
    db.save_guard_assignment(rec)
    rows = db.get_guard_assignments()
    assert len(rows) == 1
    assert rows[0]["assignment_id"] == "DSP-9001"
    assert rows[0]["status"] == "Pending"

    rec["status"] = "Accepted"
    rec["acknowledged"] = True
    rec["acknowledged_at"] = "2026-12-09T16:40:12"
    db.save_guard_assignment(rec)
    accepted_rows = db.get_guard_assignments(status="Accepted")
    assert len(accepted_rows) == 1
    assert accepted_rows[0]["acknowledged"] == 1


def test_guard_dispatch_fastapi_endpoints():
    budget = main_mod.total_facility_guards
    main_mod.guard_allocator.reset_dispatches(total_guards=budget, clear_manual=True)
    client = login_test_client(TestClient(main_mod.app))

    try:
        r_status = client.get("/api/guards/status")
        assert r_status.status_code == 200
        s_data = r_status.json()
        assert len(s_data["available_guards"]) == budget

        r_disp = client.post("/api/guards/dispatch", json={
            "zone_id": "ZONE_1",
            "reason": "Surge near gate",
        })
        assert r_disp.status_code == 200
        d_data = r_disp.json()
        asg = d_data["assignment"]
        assert asg["status"] == "Pending"
        assert asg["assigned_at"]
        assert len(d_data["guard_allocation"]["available_guards"]) == budget - 1

        r_ack = client.post("/api/guards/acknowledge", json={"assignment_id": asg["assignment_id"]})
        assert r_ack.status_code == 200
        assert r_ack.json()["assignment"]["status"] == "Accepted"

        r_duty = client.post("/api/guards/status", json={"assignment_id": asg["assignment_id"], "status": "On Duty"})
        assert r_duty.status_code == 200
        assert r_duty.json()["assignment"]["status"] == "On Duty"

        r_done = client.post("/api/guards/status", json={"assignment_id": asg["assignment_id"], "status": "Completed"})
        assert r_done.status_code == 200
        done_data = r_done.json()
        assert done_data["assignment"]["status"] == "Completed"
        assert len(done_data["guard_allocation"]["available_guards"]) == budget
    finally:
        main_mod.guard_allocator.reset_dispatches(total_guards=main_mod.total_facility_guards)


def test_video_stream_returns_total_per_zone_and_remaining_guards(tmp_path):
    import cv2
    import numpy as np

    video_path = str(tmp_path / "demo_test.mp4")
    out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(15):
        out.write(np.zeros((240, 320, 3), dtype=np.uint8))
    out.release()

    assert main_mod.video_analyzer.guard_allocator is main_mod.guard_allocator

    client = login_test_client(TestClient(main_mod.app))
    orig_guards = main_mod.total_facility_guards
    try:
        resp = client.post("/api/camera/start", json={
            "source": video_path,
            "source_type": "VIDEO",
            "total_guards": 12,
        })
        assert resp.status_code == 200
        body = resp.json()
        ga = body["guard_allocation"]
        assert ga["total_guards"] == 12
        assert ga["allocated_guards"] + ga["remaining_guards"] == 12
        assert len(ga["zone_breakdown"]) == len(ga["allocations"])
        assert sum(z["assigned_guards"] for z in ga["zone_breakdown"]) == ga["allocated_guards"]
    finally:
        client.post("/api/camera/stop")
        main_mod.total_facility_guards = orig_guards
        main_mod.guard_allocator.reset_dispatches(total_guards=orig_guards)
