import pytest
from src.database.models import Zone
from src.simulation.demo_engine import DemoSimulationEngine

def test_demo_scenarios():
    zones = [
        Zone(id="ZONE_A", facility_id="F1", name="A", area=100, capacity=200),
        Zone(id="ZONE_B", facility_id="F1", name="B", area=100, capacity=200)
    ]
    engine = DemoSimulationEngine(zones)

    for sc in DemoSimulationEngine.SCENARIOS:
        engine.set_scenario(sc)
        step_res = engine.step()
        assert "ZONE_A" in step_res
        assert step_res["ZONE_A"]["people_count"] >= 0
        assert len(step_res["ZONE_A"]["detections"]) > 0
