import pytest
import numpy as np
from backend.zones.zone_discoverer import ZoneDiscoverer
from backend.guards.guard_allocator import RealtimeGuardAllocator
from backend.zones.zone_manager import ZoneManager
from fastapi.testclient import TestClient
from tests.auth_helpers import login_test_client
from backend.main import app

def test_semantic_zone_naming():
    discoverer = ZoneDiscoverer()
    
    # Test center point
    name_center, dir_center = discoverer._synthesize_semantic_name(320, 240, 640, 480, 0, 3)
    assert "Central" in name_center
    
    # Test top-left (North West)
    name_nw, dir_nw = discoverer._synthesize_semantic_name(100, 50, 640, 480, 0, 3)
    assert "North" in name_nw or "West" in name_nw
    
    # Test bottom-right (South East)
    name_se, dir_se = discoverer._synthesize_semantic_name(580, 450, 640, 480, 0, 3)
    assert "South" in name_se or "East" in name_se

def test_cluster_and_generate_zones_synthetic():
    discoverer = ZoneDiscoverer()
    
    # Generate 3 distinct point clusters (representing 3 distinct crowd groups)
    c1 = np.random.normal(loc=[100, 150], scale=15, size=(15, 2)).tolist()
    c2 = np.random.normal(loc=[320, 240], scale=20, size=(25, 2)).tolist()
    c3 = np.random.normal(loc=[520, 380], scale=15, size=(12, 2)).tolist()
    all_points = c1 + c2 + c3
    
    zones = discoverer._cluster_and_generate_zones(
        centers=all_points,
        frame_w=640,
        frame_h=480,
        total_people=len(all_points)
    )
    
    # Must identify natural clusters (at least 2, max 5)
    assert 2 <= len(zones) <= 5
    for z in zones:
        assert "id" in z
        assert "name" in z
        assert z["capacity"] >= 20
        assert len(z["polygon"]) == 4
        assert z["x2"] > z["x1"]
        assert z["y2"] > z["y1"]

def test_guard_allocation_strict_budget_5_guards():
    allocator = RealtimeGuardAllocator()
    zones = [
        {"id": "ZONE_NORTH", "name": "North Gate", "minimum_guards": 1, "priority": 1},
        {"id": "ZONE_CENTRAL", "name": "Central Atrium", "minimum_guards": 2, "priority": 3},
        {"id": "ZONE_SOUTH", "name": "South Exit", "minimum_guards": 1, "priority": 2}
    ]
    risks = {
        "ZONE_NORTH": {"risk_score": 10.0, "risk_level": "SAFE", "people_count": 5, "utilization": 10.0},
        "ZONE_CENTRAL": {"risk_score": 90.0, "risk_level": "CRITICAL", "people_count": 80, "utilization": 85.0},
        "ZONE_SOUTH": {"risk_score": 25.0, "risk_level": "SAFE", "people_count": 10, "utilization": 20.0}
    }
    
    result = allocator.allocate(zones, risks, total_guards=5)
    
    # Must strictly NOT exceed 5 guards!
    assert result["total_available_guards"] == 5
    assert result["allocated_guards"] <= 5
    assert result["allocated_guards"] + result["unallocated_guards"] == 5
    
    alloc_map = {a["zone_id"]: a["recommended_guards"] for a in result["allocations"]}
    # Critical zone Central Atrium must get majority of guards
    assert alloc_map["ZONE_CENTRAL"] >= 3
    # Low-risk zones must get few or 0 guards
    assert alloc_map["ZONE_NORTH"] <= 1
    assert "CRITICAL" in result["reallocation_reason"] or "reinforced" in result["reallocation_reason"] or "Guard" in result["reallocation_reason"]

def test_guard_allocation_strict_budget_12_guards():
    allocator = RealtimeGuardAllocator()
    zones = [
        {"id": "ZONE_1", "name": "Main Entrance", "minimum_guards": 1, "priority": 2},
        {"id": "ZONE_2", "name": "Food Plaza", "minimum_guards": 1, "priority": 2},
        {"id": "ZONE_3", "name": "Concourse", "minimum_guards": 1, "priority": 2},
        {"id": "ZONE_4", "name": "Emergency Exit", "minimum_guards": 2, "priority": 4}
    ]
    risks = {
        "ZONE_1": {"risk_score": 30.0, "risk_level": "WARNING", "people_count": 25, "utilization": 40.0},
        "ZONE_2": {"risk_score": 15.0, "risk_level": "SAFE", "people_count": 10, "utilization": 20.0},
        "ZONE_3": {"risk_score": 20.0, "risk_level": "SAFE", "people_count": 15, "utilization": 25.0},
        "ZONE_4": {"risk_score": 75.0, "risk_level": "HIGH RISK", "people_count": 60, "utilization": 75.0}
    }
    
    result = allocator.allocate(zones, risks, total_guards=12)
    assert result["total_available_guards"] == 12
    assert result["allocated_guards"] <= 12
    
    alloc_map = {a["zone_id"]: a["recommended_guards"] for a in result["allocations"]}
    assert alloc_map["ZONE_4"] > alloc_map["ZONE_2"]
    assert sum(alloc_map.values()) <= 12

def test_api_session_start_configured_reset():
    from backend.main import zone_mgr
    orig_zones = [z.to_dict() for z in zone_mgr.get_all_zones()]
    client = login_test_client(TestClient(app))

    custom_zones = [
        {
            "id": "CUSTOM_NORTH",
            "name": "North Gate",
            "capacity": 80,
            "area": 100.0,
            "expected_direction": "DOWN",
            "minimum_guards": 1,
            "priority": 2,
            "x1": 10, "y1": 10, "x2": 300, "y2": 200
        },
        {
            "id": "CUSTOM_SOUTH",
            "name": "South Concourse",
            "capacity": 120,
            "area": 150.0,
            "expected_direction": "UP",
            "minimum_guards": 2,
            "priority": 3,
            "x1": 10, "y1": 220, "x2": 300, "y2": 450
        }
    ]

    try:
        resp = client.post("/api/session/start_configured", json={
            "source": "DEMO",
            "source_type": "DEMO",
            "total_guards": 8,
            "zones": custom_zones
        })

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "SUCCESS"
        assert data["total_guards"] == 8
        assert len(data["zones"]) == 2
        assert data["zones"][0]["name"] == "North Gate"
        assert data["zones"][1]["name"] == "South Concourse"
    finally:
        client.post("/api/camera/stop")
        if orig_zones:
            zone_mgr.set_zones(orig_zones)
