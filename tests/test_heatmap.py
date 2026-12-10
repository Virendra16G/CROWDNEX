import numpy as np
from fastapi.testclient import TestClient
from tests.auth_helpers import login_test_client

from backend.analytics.heatmap import (
    classify_density_tier,
    build_heatmap_payload,
    render_heatmap_frame_overlay,
)
from backend.streaming.stream_manager import StreamManager
from backend.tracking.tracker import TrackedPerson
from backend.zones.zone_manager import FacilityZone
from backend.main import app, stream_mgr


def test_classify_density_tier_exact_four_colors():
    low = classify_density_tier(15.0)
    assert low["level"] == "LOW"
    assert low["color_name"] == "Green"

    mod = classify_density_tier(45.0)
    assert mod["level"] == "MODERATE"
    assert mod["color_name"] == "Yellow"

    high = classify_density_tier(72.0)
    assert high["level"] == "HIGH"
    assert high["color_name"] == "Orange"

    crit = classify_density_tier(91.0)
    assert crit["level"] == "CRITICAL"
    assert crit["color_name"] == "Red"


def _make_track(tid: int, cx: float, cy: float, zone_id: str) -> TrackedPerson:
    tp = TrackedPerson(
        track_id=tid,
        center_x=cx,
        center_y=cy,
        bbox=(cx - 20.0, cy - 40.0, cx + 20.0, cy + 40.0),
        timestamp=1.0,
    )
    tp.zone_id = zone_id
    return tp


def test_build_heatmap_payload_concentration_and_zones():
    zones = [
        FacilityZone(zone_id="ZONE_1", name="Sparse Entry", capacity=100, area=50.0, x1=0, y1=0, x2=320, y2=480),
        FacilityZone(zone_id="ZONE_2", name="Packed Gate", capacity=50, area=50.0, x1=320, y1=0, x2=640, y2=480),
    ]
    tracks = [
        _make_track(1, 80.0, 240.0, "ZONE_1"),
        _make_track(2, 480.0, 240.0, "ZONE_2"),
        _make_track(3, 490.0, 245.0, "ZONE_2"),
        _make_track(4, 475.0, 235.0, "ZONE_2"),
    ]
    zone_evals = {
        "ZONE_1": {"people_count": 5, "utilization": 10.0, "density_score": 10.0},
        "ZONE_2": {"people_count": 46, "utilization": 92.0, "density_score": 92.0},
    }

    payload = build_heatmap_payload(tracks, zones, zone_evals, frame_w=640, frame_h=480)
    assert payload["grid_rows"] == 24
    assert payload["grid_cols"] == 32
    assert len(payload["points"]) == 4

    z_by_id = {z["zone_id"]: z for z in payload["zones"]}
    assert z_by_id["ZONE_1"]["color_name"] == "Green"
    assert z_by_id["ZONE_2"]["color_name"] == "Red"

    grid = np.array(payload["grid"])
    # Right half (ZONE_2) must be significantly hotter than left half (ZONE_1)
    left_peak = float(grid[:, :12].max())
    right_peak = float(grid[:, 20:].max())
    assert right_peak > left_peak


def test_stream_manager_default_untouched_and_heatmap_overlay_safe():
    sm = StreamManager()
    assert sm.show_heatmap is False

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    zones = [FacilityZone(zone_id="ZONE_1", name="Test", capacity=100, area=50.0, x1=10, y1=10, x2=300, y2=220)]
    tracks = [_make_track(1, 150.0, 120.0, "ZONE_1")]

    # Default rendering succeeds cleanly
    jpg_default = sm.render_and_encode(frame, tracks, zones, {"ZONE_1": {"risk_level": "SAFE", "people_count": 1}}, 20.0, 20.0, 5.0)
    assert len(jpg_default) > 100

    # Direct overlay helper modifies pixels accurately
    overlaid = render_heatmap_frame_overlay(frame, tracks, zones, {"ZONE_1": {"utilization": 88.0, "density_score": 88.0}})
    assert overlaid.shape == frame.shape
    assert float(overlaid.sum()) > 0.0


def test_heatmap_fastapi_endpoints():
    orig_flag = stream_mgr.show_heatmap
    client = login_test_client(TestClient(app))
    try:
        r_hm = client.get("/api/live/heatmap")
        assert r_hm.status_code == 200
        hm = r_hm.json()
        assert "grid" in hm and "legend" in hm and "overlay_enabled" in hm
        assert [item["color"] for item in hm["legend"]] == ["Green", "Yellow", "Orange", "Red"]

        r_on = client.post("/api/live/heatmap/overlay", json={"enabled": True})
        assert r_on.status_code == 200
        assert r_on.json()["overlay_enabled"] is True

        r_off = client.post("/api/live/heatmap/overlay", json={"enabled": False})
        assert r_off.status_code == 200
        assert r_off.json()["overlay_enabled"] is False
    finally:
        stream_mgr.show_heatmap = orig_flag
