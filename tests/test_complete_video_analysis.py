import os
import time
import pytest
import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app, video_analyzer, rec_engine, alert_mgr
from tests.auth_helpers import login_test_client
from backend.video.video_analyzer import VideoAnalyzer
from backend.recommendations.recommendation_engine import ActionChangeTracker, RealtimeRecommendationEngine
from backend.alerts.alert_manager import RealtimeAlertManager

client = login_test_client(TestClient(app))


@pytest.fixture(scope="module", autouse=True)
def _preserve_zones_json():
    zones_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "zones.json")
    orig = None
    if os.path.exists(zones_path):
        with open(zones_path, "r", encoding="utf-8") as f:
            orig = f.read()
    yield
    if orig is not None:
        with open(zones_path, "w", encoding="utf-8") as f:
            f.write(orig)

@pytest.fixture
def dummy_video_file(tmp_path):
    """Creates a temporary 3-second MP4 test video with synthetic frames."""
    video_path = str(tmp_path / "test_crowd.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = 10.0
    width, height = 320, 240
    out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

    # Generate 30 frames
    for i in range(30):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Draw 3 circle spots representing people
        cv2.circle(frame, (60 + i, 80), 12, (255, 255, 255), -1)
        cv2.circle(frame, (180, 100), 14, (255, 255, 255), -1)
        cv2.circle(frame, (250, 180), 10, (255, 255, 255), -1)
        out.write(frame)

    out.release()
    return video_path


def test_video_metadata_extraction(dummy_video_file):
    """Tests metadata extraction: duration, resolution, fps, file size, frames."""
    analyzer = VideoAnalyzer()
    meta = analyzer.get_video_metadata(dummy_video_file)

    assert meta["total_frames"] == 30
    assert meta["fps"] == 10.0
    assert meta["width"] == 320
    assert meta["height"] == 240
    assert meta["resolution"] == "320x240"
    assert "00:03" in meta["duration_str"]


def test_action_change_tracker_debouncing_and_history():
    """
    Verifies that ActionChangeTracker:
    1. Keeps action stable during minor frame variations (no jitter).
    2. Logs change history only upon confirmed risk/zone transitions.
    """
    tracker = ActionChangeTracker(cooldown_seconds=0.1)

    # Initial safe evaluation
    zone_evals_safe = [{
        "zone_id": "ZONE_A",
        "zone_name": "Main Hallway",
        "risk_level": "SAFE",
        "risk_score": 15.0,
        "primary_reason": "Normal movement"
    }]
    fac_risk_safe = {"risk_level": "SAFE", "overall_risk": 15.0}

    action1 = tracker.update(zone_evals_safe, fac_risk_safe)
    assert action1 is not None
    assert action1["priority"] in ["NORMAL", "MONITORING"]
    history = tracker.get_history()
    assert len(history) == 1

    # Same state immediate update: should NOT log a new history entry
    action2 = tracker.update(zone_evals_safe, fac_risk_safe)
    assert len(tracker.get_history()) == 1

    # Meaningful shift to CRITICAL condition
    time.sleep(0.12)  # pass cooldown
    zone_evals_crit = [{
        "zone_id": "ZONE_A",
        "zone_name": "Main Hallway",
        "risk_level": "CRITICAL",
        "risk_score": 90.0,
        "primary_reason": "High density bottleneck with counter-flow"
    }]
    fac_risk_crit = {"risk_level": "CRITICAL", "overall_risk": 90.0}

    action3 = tracker.update(zone_evals_crit, fac_risk_crit)
    assert action3["priority"] in ["URGENT", "IMMEDIATE", "CRITICAL"]
    history_after = tracker.get_history()
    assert len(history_after) == 2
    latest_hist = history_after[0]
    assert latest_hist["new_action"] == action3["action"]
    assert any(word in latest_hist["reason"].upper() for word in ["CRITICAL", "IMMEDIATE", "ESCALAT"])


def test_complete_video_analysis_pipeline(dummy_video_file):
    """
    Tests end-to-end multi-stage video analysis:
    - 5 People metrics (Current, Peak, Average, Unique, Minimum)
    - Progress callback across the stages
    - 4-tier Categorized recommendations
    - Deduplicated incidents
    - Guard budget allocation strictly adhered to
    """
    analyzer = VideoAnalyzer()
    stages_visited = []

    def on_progress(p):
        st = p.get("current_stage")
        if st and st not in stages_visited:
            stages_visited.append(st)

    result = analyzer.analyze_complete_video(
        video_path=dummy_video_file,
        total_guards=10,
        sample_fps=5.0,
        progress_callback=on_progress
    )

    # 1. 5 People Metrics verified
    assert "current_people" in result
    assert "peak_people" in result
    assert "average_people" in result
    assert "unique_people" in result
    assert "min_people" in result
    assert result["peak_people"] >= result["min_people"]

    # 2. Stage progression verified
    assert "PERSON DETECTION" in stages_visited or len(stages_visited) > 0

    # 3. Categorized recommendations verified
    assert "categorized_actions" in result
    cats = result["categorized_actions"]
    assert "immediate" in cats
    assert "high_priority" in cats
    assert "monitoring" in cats
    assert "preventive" in cats

    # 4. Guard allocation verified strictly within budget 10
    assert "guard_allocation" in result
    g_alloc = result["guard_allocation"]
    total_assigned = g_alloc["allocated_guards"]
    assert total_assigned <= 10
    assert g_alloc["total_available_guards"] == 10

    # 5. Incident summary verified
    assert "incident_summary" in result
    assert "incidents" in result["incident_summary"]


def test_api_video_metadata_and_status(dummy_video_file):
    """Tests /api/video/metadata, /api/video/analyze_complete, /api/video/analysis_status, and /api/video/allocate_guards."""
    # 1. Metadata Endpoint
    meta_resp = client.post("/api/video/metadata", json={"source": dummy_video_file})
    assert meta_resp.status_code == 200
    meta_data = meta_resp.json()
    assert meta_data["total_frames"] == 30

    # 2. Complete Analysis Endpoint
    start_resp = client.post("/api/video/analyze_complete", json={
        "source": dummy_video_file,
        "total_guards": 8,
        "sample_fps": 2.0
    })
    assert start_resp.status_code == 200
    assert start_resp.json()["status"] in ["STARTED", "ALREADY_RUNNING"]

    # 3. Poll status until complete (or max 90s to allow cold YOLO CPU load)
    completed = False
    for _ in range(180):
        time.sleep(0.5)
        st_resp = client.get("/api/video/analysis_status")
        st_data = st_resp.json()
        if st_data["status"] == "COMPLETED":
            completed = True
            break

    assert completed is True
    assert st_data["result"] is not None
    assert st_data["result"]["guard_allocation"]["total_available_guards"] == 8

    # 4. Reallocate Guards Endpoint
    realloc_resp = client.post("/api/video/allocate_guards", json={"total_guards": 14})
    assert realloc_resp.status_code == 200
    realloc_data = realloc_resp.json()
    assert realloc_data["guard_allocation"]["total_available_guards"] == 14
    assert realloc_data["guard_allocation"]["allocated_guards"] <= 14


def test_api_live_action_history_and_filtered_alerts():
    """Tests /api/live/action_history and /api/live/alerts_filtered."""
    hist_resp = client.get("/api/live/action_history")
    assert hist_resp.status_code == 200
    assert "action_change_history" in hist_resp.json()

    alerts_resp = client.get("/api/live/alerts_filtered?severity=ALL")
    assert alerts_resp.status_code == 200
    assert "incidents" in alerts_resp.json()
