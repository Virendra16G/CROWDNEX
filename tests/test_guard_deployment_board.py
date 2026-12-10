from fastapi.testclient import TestClient

import backend.main as main_mod
from backend.guards.guard_allocator import RealtimeGuardAllocator
from src.database.db import DatabaseManager
from tests.auth_helpers import login_test_client


def _zones():
    return [
        {"id": "ZONE_1", "name": "North Gate", "capacity": 60, "minimum_guards": 1, "priority": 3},
        {"id": "ZONE_2", "name": "Central Plaza", "capacity": 80, "minimum_guards": 1, "priority": 2},
    ]


def _board_id_sets(board):
    deployed_ids = [
        g["guard_id"]
        for z in board["zones_board"]
        for g in z["assigned_guards"]
    ]
    avail_ids = [g["guard_id"] for g in board["available_pool"]]
    inact_ids = [g["guard_id"] for g in board["inactive_pool"]]
    return deployed_ids, avail_ids, inact_ids


def test_board_mutual_exclusion_assign_transfer_release_and_restart(tmp_path):
    db_file = str(tmp_path / "board.db")
    db1 = DatabaseManager(db_path=db_file)
    alloc1 = RealtimeGuardAllocator(db=db1)
    zones = _zones()

    # Initial automatic allocation (1 guard per zone)
    alloc1.allocate(
        zones,
        {
            "ZONE_1": {"risk_score": 10.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0},
            "ZONE_2": {"risk_score": 10.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0},
        },
        total_guards=10,
        hold_reserve_when_idle=True,
        now=0.0,
        is_initial=True,
    )

    # Mark one guard OFFLINE and one UNAVAILABLE
    alloc1.set_guard_status("GRD-1019", "OFFLINE")
    alloc1.set_guard_status("GRD-1020", "UNAVAILABLE")

    b0 = alloc1.get_deployment_board(zones=zones)
    dep0, av0, in0 = _board_id_sets(b0)
    assert len(dep0) == 2
    assert len(av0) == 16
    assert len(in0) == 2
    # Mutual exclusion: zero overlap and zero duplicates
    assert len(dep0) == len(set(dep0))
    assert set(dep0).isdisjoint(set(av0))
    assert set(dep0).isdisjoint(set(in0))
    assert set(av0).isdisjoint(set(in0))
    assert b0["summary"]["total_guards"] == 20
    assert b0["summary"]["deployed_guards"] == 2
    assert b0["summary"]["available_guards"] == 16

    # Manual assign from available pool
    target_gid = av0[0]
    alloc1.manual_assign_guards("ZONE_1", [target_gid], reason="Extra gate coverage")
    b1 = alloc1.get_deployment_board(zones=zones)
    dep1, av1, _ = _board_id_sets(b1)
    assert target_gid in dep1
    assert target_gid not in av1  # Assigned guard never in Available Pool
    z1_cards = {g["guard_id"]: g for g in next(z for z in b1["zones_board"] if z["zone_id"] == "ZONE_1")["assigned_guards"]}
    assert z1_cards[target_gid]["allocation_type"] == "Manual"
    assert z1_cards[target_gid]["status"] == "Deployed"

    # Transfer to ZONE_2
    alloc1.transfer_guard(target_gid, "ZONE_2", reason="Rebalance to plaza")
    b2 = alloc1.get_deployment_board(zones=zones)
    z1_ids = {g["guard_id"] for g in next(z for z in b2["zones_board"] if z["zone_id"] == "ZONE_1")["assigned_guards"]}
    z2_ids = {g["guard_id"] for g in next(z for z in b2["zones_board"] if z["zone_id"] == "ZONE_2")["assigned_guards"]}
    assert target_gid not in z1_ids
    assert target_gid in z2_ids

    # Restart persistence: fresh DatabaseManager + RealtimeGuardAllocator preserves board
    db2 = DatabaseManager(db_path=db_file)
    alloc2 = RealtimeGuardAllocator(db=db2)
    b_restart = alloc2.get_deployment_board(zones=zones)
    z2_restart_ids = {g["guard_id"] for g in next(z for z in b_restart["zones_board"] if z["zone_id"] == "ZONE_2")["assigned_guards"]}
    assert target_gid in z2_restart_ids
    assert b_restart["summary"]["deployed_guards"] == 3

    # Release back to Available Pool
    alloc2.release_guard(target_gid, reason="Shift complete", force=True)
    b3 = alloc2.get_deployment_board(zones=zones)
    dep3, av3, _ = _board_id_sets(b3)
    assert target_gid not in dep3
    assert target_gid in av3
    assert b3["summary"]["deployed_guards"] == 2
    assert b3["summary"]["available_guards"] == 16


def test_fastapi_guard_board_and_sync_after_release():
    client = login_test_client(TestClient(main_mod.app))
    r_reg = client.post("/api/guards/register", json={"name": "Board Test Officer", "status": "AVAILABLE"})
    assert r_reg.status_code == 200
    gid = r_reg.json()["guard"]["guard_id"]

    try:
        r_b0 = client.get("/api/guards/board")
        assert r_b0.status_code == 200
        b0 = r_b0.json()
        assert any(g["guard_id"] == gid for g in b0["available_pool"])

        # Assign
        r_asg = client.post("/api/guards/manual_assign", json={
            "zone_id": "ZONE_1",
            "guard_ids": [gid],
            "reason": "Board API assign",
        })
        assert r_asg.status_code == 200
        b1 = r_asg.json()["guard_allocation"]["deployment_board"]
        assert not any(g["guard_id"] == gid for g in b1["available_pool"])
        assert any(
            g["guard_id"] == gid
            for z in b1["zones_board"] if z["zone_id"] == "ZONE_1"
            for g in z["assigned_guards"]
        )

        # Transfer
        r_tr = client.post("/api/guards/transfer", json={
            "guard_id": gid,
            "to_zone_id": "ZONE_2",
            "reason": "Board API transfer",
        })
        assert r_tr.status_code == 200
        b2 = r_tr.json()["guard_allocation"]["deployment_board"]
        assert any(
            g["guard_id"] == gid
            for z in b2["zones_board"] if z["zone_id"] == "ZONE_2"
            for g in z["assigned_guards"]
        )

        # Release
        r_rel = client.post("/api/guards/release", json={
            "guard_id": gid,
            "reason": "Board API release",
            "force": True,
        })
        assert r_rel.status_code == 200
        b3 = r_rel.json()["guard_allocation"]["deployment_board"]
        assert any(g["guard_id"] == gid for g in b3["available_pool"])
        assert not any(
            g["guard_id"] == gid
            for z in b3["zones_board"]
            for g in z["assigned_guards"]
        )
    finally:
        main_mod.db.delete_guard(gid)
        main_mod.guard_allocator._guards.pop(gid, None)
