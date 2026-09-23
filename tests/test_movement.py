import pytest
from src.tracking.bytetrack_tracker import TrackedPerson
from src.crowd.movement import analyze_movement

def test_movement_analysis_empty():
    res = analyze_movement([])
    assert res["average_speed"] == 0.0
    assert res["dominant_direction"] == "STATIONARY"

def test_movement_analysis_populated():
    tracks = [
        TrackedPerson(track_id=1, current_position=(10,10), previous_position=(0,0), velocity=(10,0), speed=10.0, direction="RIGHT"),
        TrackedPerson(track_id=2, current_position=(20,10), previous_position=(10,0), velocity=(10,0), speed=10.0, direction="RIGHT"),
        TrackedPerson(track_id=3, current_position=(5,5), previous_position=(0,0), velocity=(-5,0), speed=5.0, direction="LEFT")
    ]
    res = analyze_movement(tracks)
    assert res["dominant_direction"] == "RIGHT"
    assert res["average_speed"] == (10.0 + 10.0 + 5.0) / 3.0
    assert res["movement_consistency"] == 2.0 / 3.0
