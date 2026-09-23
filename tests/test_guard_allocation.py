import pytest
from src.database.models import Zone, Guard, RiskRecord
from src.decision.guard_allocator import allocate_guards

def test_guard_allocation():
    zones = [
        Zone(id="ZONE_A", facility_id="F1", name="A", area=100, capacity=200, minimum_guards=1, priority=1),
        Zone(id="ZONE_B", facility_id="F1", name="B", area=100, capacity=200, minimum_guards=2, priority=3)
    ]
    guards = [Guard(id=f"G{i}", name=f"Guard {i}") for i in range(1, 11)]
    risk_records = {
        "ZONE_A": RiskRecord(zone_id="ZONE_A", risk_score=10.0, risk_level="SAFE"),
        "ZONE_B": RiskRecord(zone_id="ZONE_B", risk_score=85.0, risk_level="CRITICAL")
    }

    res = allocate_guards(zones, guards, risk_records, total_guards=10)
    alloc = res["allocation"]

    assert alloc["ZONE_B"] > alloc["ZONE_A"]
    assert sum(alloc.values()) <= 10
