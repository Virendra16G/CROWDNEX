import os
import re
import threading
import time
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from tests.auth_helpers import login_test_client

from backend.main import app, camera_mgr, detector, video_analysis_job, video_analysis_lock, zone_mgr
from backend.camera.camera_manager import CameraManager
from core.paths import project_path


@pytest.fixture
def temp_mp4(tmp_path):
    p = str(tmp_path / "sample.mp4")
    writer = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for i in range(15):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.circle(frame, (50 + i * 5, 120), 12, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return p


def test_camera_manager_restart_and_concurrency_no_deadlock(temp_mp4):
    cm = CameraManager(max_queue_size=2)
    try:
        for _ in range(3):
            ok, msg = cm.start(source=temp_mp4, source_type="VIDEO")
            assert ok is True, msg
            time.sleep(0.05)

        errors = []

        def worker():
            try:
                for _ in range(3):
                    cm.start(source=temp_mp4, source_type="VIDEO")
                    time.sleep(0.02)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "Deadlock detected during concurrent CameraManager.start()"
        assert not errors
    finally:
        cm.stop()


def test_yolo_detector_thread_safety():
    detector.ensure_loaded()
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    results = []
    errors = []

    def run_det():
        try:
            dets = detector.detect(blank)
            results.append(len(dets))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run_det) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()
    assert not errors
    assert len(results) == 4


def test_zone_upsert_validation_and_api_errors():
    client = login_test_client(TestClient(app))
    orig_zones = [z.to_dict() for z in zone_mgr.get_all_zones()]
    try:
        # Blank zone ID rejected
        r1 = client.post("/api/zones", json={"id": "   ", "name": "Bad", "capacity": 50})
        assert r1.status_code == 400

        # Non-numeric / negative capacity rejected
        r2 = client.post("/api/zones", json={"id": "TEST_BAD", "name": "Bad", "capacity": -5})
        assert r2.status_code == 400

        r3 = client.post("/api/zones", json={"id": "TEST_BAD", "name": "Bad", "capacity": None})
        assert r3.status_code == 400
    finally:
        if orig_zones:
            zone_mgr.set_zones(orig_zones)


def test_upload_sanitization_and_rejection():
    client = login_test_client(TestClient(app))
    # 1. Path traversal stripped safely inside uploads dir
    r_trav = client.post(
        "/api/video/upload",
        files={"file": ("..\\..\\evil_payload.mp4", b"fake-mp4-bytes", "video/mp4")},
    )
    assert r_trav.status_code == 200
    data = r_trav.json()
    assert os.path.basename(data["file_path"]) == "evil_payload.mp4"
    assert os.path.dirname(data["file_path"]).endswith(os.path.join("data", "uploads"))
    if os.path.exists(data["file_path"]):
        os.remove(data["file_path"])

    # 2. Unsupported extension rejected
    r_bad_ext = client.post(
        "/api/video/upload",
        files={"file": ("shell.py", b"print(1)", "text/plain")},
    )
    assert r_bad_ext.status_code == 400

    # 3. Missing file rejected
    r_none = client.post("/api/video/upload")
    assert r_none.status_code == 400


def test_websocket_10hz_broadcaster_two_clients():
    with TestClient(app) as client:
        login_test_client(client)
        with client.websocket_connect("/ws/live") as ws1, client.websocket_connect("/ws/live") as ws2:
            msg1 = ws1.receive_json()
            msg2 = ws2.receive_json()
            assert "overall_risk" in msg1
            assert "zones" in msg1
            assert "overall_risk" in msg2
            assert "zones" in msg2


def test_video_allocate_guards_preserves_risk_telemetry():
    client = login_test_client(TestClient(app))
    with video_analysis_lock:
        prev_res = video_analysis_job.get("result")
        video_analysis_job["result"] = {
            "zones": [
                {"id": "Z_LOW", "name": "Low Zone", "capacity": 100, "minimum_guards": 1, "priority": 1},
                {"id": "Z_CRIT", "name": "Crit Zone", "capacity": 100, "minimum_guards": 1, "priority": 4},
            ],
            "zone_telemetry": [
                {
                    "zone_id": "Z_LOW", "zone_name": "Low Zone", "risk_score": 5.0,
                    "risk_level": "SAFE", "people_count": 2, "utilization": 2.0, "abnormal_movement_score": 0.0,
                },
                {
                    "zone_id": "Z_CRIT", "zone_name": "Crit Zone", "risk_score": 92.0,
                    "risk_level": "CRITICAL", "people_count": 95, "utilization": 95.0, "abnormal_movement_score": 80.0,
                },
            ],
        }
    try:
        resp = client.post("/api/video/allocate_guards", json={"total_guards": 10})
        assert resp.status_code == 200
        alloc = resp.json()["guard_allocation"]["allocations"]
        by_id = {a["zone_id"]: a for a in alloc}
        assert by_id["Z_CRIT"]["risk_score"] == 92.0
        assert by_id["Z_CRIT"]["recommended_guards"] > by_id["Z_LOW"]["recommended_guards"]
    finally:
        with video_analysis_lock:
            video_analysis_job["result"] = prev_res
        from backend.main import guard_allocator, total_facility_guards
        guard_allocator.reset_dispatches(total_guards=total_facility_guards, clear_manual=True)


def test_frontend_backend_dom_and_json_contract():
    with open(project_path("frontend", "app.js"), "r", encoding="utf-8") as f:
        js = f.read()
    with open(project_path("frontend", "index.html"), "r", encoding="utf-8") as f:
        html = f.read()

    # No developer personal Windows path left behind
    assert "C:\\Users\\Shankar" not in js and "C:\\\\Users\\\\Shankar" not in js

    # Tab 4 deep dive container must be populated
    assert "zonesDeepDiveContainer" in js
    assert 'id="zonesDeepDiveContainer"' in html

    # Every document.getElementById("...") in app.js must exist in index.html
    dom_ids = set(re.findall(r'document\.getElementById\(["\']([A-Za-z0-9_-]+)["\']\)', js))
    html_ids = set(re.findall(r'id=["\']([A-Za-z0-9_-]+)["\']', html))
    missing = dom_ids - html_ids
    assert not missing, f"DOM IDs referenced in app.js missing from index.html: {missing}"
