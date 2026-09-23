import pytest
from src.tracking.bytetrack_tracker import TrackedPerson
from src.crowd.counterflow import calculate_counterflow

def test_counterflow_detection():
    tracks = [
        TrackedPerson(track_id=1, current_position=(10,0), previous_position=(0,0), direction="RIGHT"),
        TrackedPerson(track_id=2, current_position=(10,0), previous_position=(0,0), direction="RIGHT"),
        TrackedPerson(track_id=3, current_position=(0,0), previous_position=(10,0), direction="LEFT")
    ]
    res = calculate_counterflow(tracks, expected_direction="RIGHT", threshold=0.25)
    assert res["opposite_count"] == 1
    assert pytest.approx(res["counterflow_ratio"], 0.01) == 1.0 / 3.0
    assert res["counterflow_detected"] is True
