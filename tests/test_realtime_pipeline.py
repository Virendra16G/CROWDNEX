import time
import numpy as np
import pytest
from backend.detection.yolo_detector import YOLOPersonDetector, DetectionBox
from backend.tracking.tracker import RealtimeTracker
from backend.zones.zone_manager import ZoneManager
from backend.analytics.density import compute_zone_density_metrics, compute_density_rate_of_change
from backend.analytics.counterflow import compute_zone_counterflow
from backend.analytics.abnormal import detect_realtime_abnormal_movement
from backend.risk.risk_engine import RealtimeRiskEngine
from backend.alerts.alert_manager import RealtimeAlertManager
from backend.guards.guard_allocator import RealtimeGuardAllocator
from backend.sessions.session_manager import SessionManager
from backend.streaming.stream_manager import StreamManager

def test_yolo_detector_initialization():
    detector = YOLOPersonDetector(model_name="yolov8n.pt", confidence=0.40)
    assert detector.is_loaded is True
    assert detector.device in ["CPU", "GPU"]
    
    # Test detection on synthetic blank frame
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = detector.detect(blank)
    assert isinstance(dets, list)

def test_realtime_tracker_persistence():
    tracker = RealtimeTracker()
    # Frame 1: person at (100, 100)
    det1 = DetectionBox(80, 80, 120, 120, confidence=0.85)
    tracks_f1 = tracker.update([det1], timestamp=1000.0)
    assert len(tracks_f1) == 1
    t1_id = tracks_f1[0].track_id
    assert tracks_f1[0].current_position == (100.0, 100.0)

    # Frame 2: person moved to (120, 100) (moving RIGHT)
    det2 = DetectionBox(100, 80, 140, 120, confidence=0.88)
    tracks_f2 = tracker.update([det2], timestamp=1001.0)
    assert len(tracks_f2) == 1
    assert tracks_f2[0].track_id == t1_id  # Track ID must be persistent!
    assert tracks_f2[0].direction == "RIGHT"

def test_zone_manager_containment():
    zm = ZoneManager()
    zones = zm.get_all_zones()
    assert len(zones) >= 1
    
    # Test point assignment
    z_first = zones[0]
    cx = (z_first.x1 + z_first.x2) / 2.0
    cy = (z_first.y1 + z_first.y2) / 2.0
    assigned_id = zm.assign_point_to_zone(cx, cy)
    assert assigned_id == z_first.id

def test_counterflow_calculation():
    tracker = RealtimeTracker()
    # Person moving LEFT
    p1 = DetectionBox(100, 100, 140, 140, confidence=0.9)
    tracker.update([p1], timestamp=10.0)
    p1_moved = DetectionBox(80, 100, 120, 140, confidence=0.9)
    tracks = tracker.update([p1_moved], timestamp=11.0)

    assert tracks[0].direction == "LEFT"
    cf_res = compute_zone_counterflow(tracks, expected_direction="RIGHT", threshold=0.20)
    assert cf_res["counterflow_detected"] is True
    assert cf_res["counterflow_ratio"] == 1.0

def test_risk_and_alerts_debouncing():
    risk_engine = RealtimeRiskEngine()
    alert_mgr = RealtimeAlertManager(cooldown_seconds=2.0)

    # Normal conditions
    r_safe = risk_engine.evaluate_zone_risk(
        zone_id="ZONE_A",
        density_score=20.0,
        density_rate=0.0,
        movement_score=15.0,
        counterflow_score=0.0,
        abnormal_score=0.0
    )
    assert r_safe["risk_level"] == "SAFE"

    # Critical conditions
    r_crit = risk_engine.evaluate_zone_risk(
        zone_id="ZONE_A",
        density_score=95.0,
        density_rate=4.0,
        movement_score=80.0,
        counterflow_score=90.0,
        abnormal_score=85.0
    )
    assert r_crit["risk_level"] == "CRITICAL"

    # Evaluate alerts twice to test debouncing (duration increment instead of duplicate)
    alert_mgr.evaluate_telemetry("ZONE_A", r_crit["risk_level"], r_crit["risk_score"], 95.0, {}, {}, r_crit["primary_reason"])
    alerts1 = alert_mgr.get_live_alerts()
    assert len(alerts1) == 1

    time.sleep(0.1)
    alert_mgr.evaluate_telemetry("ZONE_A", r_crit["risk_level"], r_crit["risk_score"], 95.0, {}, {}, r_crit["primary_reason"])
    alerts2 = alert_mgr.get_live_alerts()
    # Must STILL be 1 alert (not duplicated!), with updated duration
    assert len(alerts2) == 1
    assert alerts2[0]["duration_sec"] >= 0

def test_guard_allocation():
    allocator = RealtimeGuardAllocator()
    zones = [
        {"id": "ZONE_A", "name": "Zone A", "minimum_guards": 2, "priority": 1},
        {"id": "ZONE_B", "name": "Zone B", "minimum_guards": 3, "priority": 4}
    ]
    risks = {
        "ZONE_A": {"risk_score": 10.0, "risk_level": "SAFE"},
        "ZONE_B": {"risk_score": 85.0, "risk_level": "CRITICAL"}
    }
    result = allocator.allocate(zones, risks, total_guards=20)
    assert result["total_guards"] == 20
    assert result["assigned_guards"] <= 20
    # Zone B (Critical + Priority 4) must receive significantly more guards than Zone A
    z_b_guards = next(a["recommended_guards"] for a in result["allocations"] if a["zone_id"] == "ZONE_B")
    z_a_guards = next(a["recommended_guards"] for a in result["allocations"] if a["zone_id"] == "ZONE_A")
    assert z_b_guards > z_a_guards

def test_session_manager_and_csv_export():
    sm = SessionManager()
    session = sm.create_session("0", "LIVE")
    assert session.session_id.startswith("LIVE-")

    # Update with telemetry
    session.update_metrics(
        current_people=15,
        overall_risk=65.0,
        zone_data=[{"zone_id": "ZONE_A", "people_count": 15, "capacity": 100, "utilization": 15.0, "movement_score": 20.0, "counterflow_score": 0.0, "abnormal_movement_score": 0.0, "audio_score": 0.0, "risk_score": 65.0, "risk_level": "HIGH RISK"}],
        alerts=[]
    )
    assert session.peak_people == 15
    assert session.peak_risk == 65.0

    csv_out = sm.export_csv()
    assert "timestamp,zone,people_count" in csv_out
    assert "ZONE_A" in csv_out
