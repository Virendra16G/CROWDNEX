import json
import math
import numpy as np
import pytest

from core.paths import ZONES_JSON
from core.tracking_math import normalize_movement_score
from backend.detection.yolo_detector import DetectionBox
from backend.tracking.tracker import RealtimeTracker
from backend.analytics.abnormal import detect_realtime_abnormal_movement
from backend.analytics.density import compute_density_rate_of_change
from backend.risk.risk_engine import RealtimeRiskEngine
from backend.zones.zone_discoverer import ZoneDiscoverer
from backend.guards.guard_allocator import RealtimeGuardAllocator
from backend.recommendations.recommendation_engine import RealtimeRecommendationEngine
from backend.audio.audio_analyzer import RealtimeAudioAnalyzer
from backend.video.video_analyzer import VideoAnalyzer
from src.audio.audio_analyzer import AudioAnalyzer
from src.audio.sound_features import extract_rms_energy
from src.database.db import DatabaseManager
from src.database.models import Guard, RiskRecord, Zone
from src.decision.guard_allocator import allocate_guards
from src.detection.person_detector import PersonDetection
from src.recovery.recovery_monitor import RecoveryMonitor
from src.risk.risk_rules import compute_density_score
from src.simulation.demo_engine import DemoSimulationEngine
from src.tracking.bytetrack_tracker import ByteTrackTracker


def test_tracker_hides_disappeared_and_reassociates():
    rt = RealtimeTracker(max_disappeared=5, max_distance=80.0, ref_dt=0.1)
    d1 = DetectionBox(100, 100, 140, 180, 0.9)
    d2 = DetectionBox(300, 100, 340, 180, 0.9)

    res1 = rt.update([d1, d2], timestamp=1.0)
    assert len(res1) == 2
    ids1 = {t.track_id for t in res1}

    # Both temporarily occluded -> active returned count must be 0 (no ghost inflation!)
    res_empty = rt.update([], timestamp=1.1)
    assert len(res_empty) == 0
    assert len(rt.tracks) == 2

    # One person reappears near (305, 105) -> re-associates to existing track_id
    res2 = rt.update([DetectionBox(305, 105, 345, 185, 0.9)], timestamp=1.2)
    assert len(res2) == 1
    assert res2[0].track_id in ids1


def test_tracker_hungarian_prevents_duplicate_ids_and_scales_dt():
    rt = RealtimeTracker(max_disappeared=5, max_distance=50.0, ref_dt=0.1)
    # Two nearby people where greedy argmin could collide
    p1 = DetectionBox(100, 100, 130, 160, 0.9)
    p2 = DetectionBox(145, 100, 175, 160, 0.9)
    t1 = rt.update([p1, p2], timestamp=0.0)
    assert len(t1) == 2
    orig_ids = [t.track_id for t in sorted(t1, key=lambda x: x.current_position[0])]

    # Sparse frame jump dt = 0.5s (5x ref_dt -> gate scales to 250px): moved 120px right
    p1_moved = DetectionBox(220, 100, 250, 160, 0.9)
    p2_moved = DetectionBox(265, 100, 295, 160, 0.9)
    t2 = rt.update([p1_moved, p2_moved], timestamp=0.5)
    assert len(t2) == 2
    new_ids = [t.track_id for t in sorted(t2, key=lambda x: x.current_position[0])]
    assert new_ids == orig_ids
    # Velocity computed from video timestamps (120px / 0.5s = 240 px/s)
    assert pytest.approx(t2[0].speed, rel=0.1) == 240.0


def test_bytetrack_accepts_zone_dataclasses_and_dicts():
    bt = ByteTrackTracker(max_disappeared=3, max_distance=60.0)
    zone_dc = Zone(id="Z1", facility_id="F1", name="Z1", area=50.0, capacity=50, x1=0, y1=0, x2=200, y2=200)
    det = PersonDetection(confidence=0.9, x1=40, y1=40, x2=80, y2=120)
    tracks = bt.update([det], zones=[zone_dc], timestamp=1.0)
    assert len(tracks) == 1
    assert tracks[0].zone_id == "Z1"
    assert bt.update([], zones=[zone_dc], timestamp=1.1) == []


def test_normalized_movement_abnormal_monotonic_and_critical_without_audio():
    # Resolution invariance: same 1.0 body-height/sec speed in 480p (h=90) vs 1080p (h=220)
    s_480 = normalize_movement_score(90.0, median_bbox_height=90.0)
    s_1080 = normalize_movement_score(220.0, median_bbox_height=220.0)
    assert s_480 == s_1080 == 35.0

    # Monotonic abnormal scoring: adding speed variance must never drop directional chaos score
    rt = RealtimeTracker()
    tracks_chaos = []
    dirs = [(20, 0), (-20, 0), (0, 20), (0, -20)]
    for i, (dx, dy) in enumerate(dirs):
        t = rt._new_track(DetectionBox(100 + i * 50, 100, 130 + i * 50, 160, 0.9), 0.0)
        tr = rt.tracks[t]
        tr.update(115 + i * 50 + dx, 130 + dy, (100 + i * 50, 100, 130 + i * 50, 160), 1.0)
        tracks_chaos.append(tr)
    ab_base = detect_realtime_abnormal_movement(tracks_chaos, speed_threshold=60.0)
    assert ab_base["is_abnormal"] is True

    # Worsen speed variance by boosting one runner past threshold
    tracks_chaos[0].speed = 150.0
    ab_worse = detect_realtime_abnormal_movement(tracks_chaos, speed_threshold=60.0)
    assert ab_worse["abnormal_score"] >= ab_base["abnormal_score"]
    assert ab_worse["is_abnormal"] is True

    # Risk engine without audio must renormalize weights and reach CRITICAL (>=75)
    re = RealtimeRiskEngine()
    assert pytest.approx(sum(re.weights.values()), rel=1e-5) == 1.0
    ev = re.evaluate_zone_risk(
        zone_id="Z1",
        density_score=95.0,
        density_rate=4.0,
        movement_score=80.0,
        counterflow_score=80.0,
        abnormal_score=85.0,
        audio_score=None,
        audio_available=False,
    )
    assert ev["audio_available"] is False
    assert ev["risk_score"] >= 75.0
    assert ev["risk_level"] == "CRITICAL"

    # Density rate calculation and clamp
    rate = compute_density_rate_of_change([(0.0, 10), (2.0, 18)])
    assert pytest.approx(rate, rel=0.05) == 4.0
    assert compute_density_score(-10.0) == 0.0


def test_recovery_latched_high_risk_through_warning_and_spike():
    db = DatabaseManager(db_path=":memory:")
    rm = RecoveryMonitor(db, required_stable_seconds=30.0, recovery_threshold=25.0)

    # 1. CRITICAL at t=0
    st, _, _ = rm.update_zone(RiskRecord(zone_id="Z1", risk_score=82.0, risk_level="CRITICAL"), now=0.0)
    assert st == "CRITICAL"

    # 2. Gradual dispersal through WARNING at t=5
    st, _, _ = rm.update_zone(RiskRecord(zone_id="Z1", risk_score=38.0, risk_level="WARNING"), now=5.0)
    assert st == "WARNING"
    assert rm.zone_states["Z1"]["latched_high_risk"] is True

    # 3. Drops below threshold (<25) at t=10 -> MUST enter RECOVERY (not jump to SAFE!)
    st, _, prog = rm.update_zone(RiskRecord(zone_id="Z1", risk_score=15.0, risk_level="SAFE"), now=10.0)
    assert st == "RECOVERY"
    assert prog == 0.0

    # 4. At t=39 (29s stable) -> STILL in RECOVERY
    st, _, prog = rm.update_zone(RiskRecord(zone_id="Z1", risk_score=15.0, risk_level="SAFE"), now=39.0)
    assert st == "RECOVERY"
    assert prog < 100.0

    # 5. Spike to WARNING at t=39.5 cancels recovery timer, keeps latch
    st, _, _ = rm.update_zone(RiskRecord(zone_id="Z1", risk_score=30.0, risk_level="WARNING"), now=39.5)
    assert st == "WARNING"
    assert rm.zone_states["Z1"]["latched_high_risk"] is True

    # 6. Drops <25 at t=40 -> re-enters RECOVERY
    st, _, _ = rm.update_zone(RiskRecord(zone_id="Z1", risk_score=10.0, risk_level="SAFE"), now=40.0)
    assert st == "RECOVERY"

    # 7. Full 30s continuous stability at t=70 -> verified SAFE & latch cleared
    st, _, prog = rm.update_zone(RiskRecord(zone_id="Z1", risk_score=10.0, risk_level="SAFE"), now=70.0)
    assert st == "SAFE"
    assert prog == 100.0
    assert rm.zone_states["Z1"]["latched_high_risk"] is False


def test_zone_geometry_non_overlapping_and_unique_names():
    with open(ZONES_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    zones = data["zones"]
    assert len(zones) == 4

    # Pairwise overlap area must be 0
    for i in range(len(zones)):
        for j in range(i + 1, len(zones)):
            a, b = zones[i], zones[j]
            ox = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
            oy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
            assert ox * oy == 0.0

    # ZoneDiscoverer overlapping clusters clipped & unique names
    zd = ZoneDiscoverer()
    c1 = np.random.RandomState(1).normal(loc=[200, 200], scale=20, size=(30, 2)).tolist()
    c2 = np.random.RandomState(2).normal(loc=[260, 220], scale=20, size=(30, 2)).tolist()
    c3 = np.random.RandomState(3).normal(loc=[500, 350], scale=20, size=(30, 2)).tolist()
    disc = zd._cluster_and_generate_zones(c1 + c2 + c3, frame_w=640, frame_h=480, total_people=15, num_samples=6)
    names = [z["name"] for z in disc]
    assert len(names) == len(set(names))
    for i in range(len(disc)):
        for j in range(i + 1, len(disc)):
            a, b = disc[i], disc[j]
            ox = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
            oy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
            assert ox * oy <= 1.0  # tolerance for 0.1 rounding


def test_audio_int16_overflow_adaptive_baseline_and_stop_reset():
    loud_int16 = np.array([25000, -28000, 22000, -24000] * 100, dtype=np.int16)
    rms = extract_rms_energy(loud_int16)
    assert math.isfinite(rms) and 0.5 < rms < 1.0

    aa = AudioAnalyzer()
    # Feed quiet baseline frames first
    quiet = (np.ones(512, dtype=np.int16) * 500)
    for _ in range(5):
        q_res = aa.analyze_buffer(quiet)
        assert q_res["is_spike"] is False

    spike_res = aa.analyze_buffer(loud_int16)
    assert spike_res["is_spike"] is True
    assert spike_res["audio_score"] >= 75.0

    # RealtimeAudioAnalyzer process_chunk & stop reset
    ra = RealtimeAudioAnalyzer()
    ra.is_available = True
    for _ in range(4):
        ra.process_chunk(quiet)
    ra.process_chunk(loud_int16)
    assert ra.get_metrics()["is_spike"] is True
    ra.stop()
    m_after = ra.get_metrics()
    assert m_after["is_spike"] is False
    assert m_after["audio_level"] == 0.0
    assert m_after["score"] == 0.0


def test_guard_allocation_minimums_overrides_and_largest_remainder():
    # 1. Exact 4 zones / 6 guards rounding test (banker's rounding used to lose 2 guards!)
    zones = [Zone(id=f"Z{i}", facility_id="F", name=f"Z{i}", area=50, capacity=100, minimum_guards=1, priority=2) for i in range(4)]
    guards = [Guard(id=f"G{i}", name=f"G{i}") for i in range(6)]
    risks = {f"Z{i}": RiskRecord(zone_id=f"Z{i}", risk_score=40.0, risk_level="WARNING") for i in range(4)}
    res = allocate_guards(zones, guards, risks, total_guards=6)
    assert res["allocated_guards"] + res["unallocated_guards"] == 6
    assert res["allocated_guards"] == 6

    # 2. Manual override respected & deducted from pool
    guards[0].manual_override = True
    guards[0].assigned_zone = "Z0"
    guards[1].manual_override = True
    guards[1].assigned_zone = "Z0"
    res_ov = allocate_guards(zones, guards, risks, total_guards=6)
    assert res_ov["allocation"]["Z0"] == 2
    assert res_ov["allocated_guards"] + res_ov["unallocated_guards"] == 6

    # 3. Idle SAFE reserve pool when all unlocked zones have 0 people and SAFE
    rga = RealtimeGuardAllocator()
    z_dicts = [{"id": f"Z{i}", "name": f"Z{i}", "minimum_guards": 1, "priority": 2} for i in range(4)]
    idle_risks = {f"Z{i}": {"risk_score": 0.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0} for i in range(4)}
    res_idle = rga.allocate(z_dicts, idle_risks, total_guards=10)
    assert res_idle["allocated_guards"] == 4
    assert res_idle["unallocated_guards"] == 6
    assert res_idle["allocated_guards"] + res_idle["unallocated_guards"] == 10

    # 4. Budget smaller than sum of minimums scales down deterministically without exceeding budget
    res_tight = rga.allocate(z_dicts, idle_risks, total_guards=2)
    assert res_tight["allocated_guards"] == 2
    assert res_tight["unallocated_guards"] == 0


def test_recommendations_and_multizone_incident_dedup_and_demo_vectors():
    rec_eng = RealtimeRecommendationEngine()
    cats = rec_eng.generate_categorized_recommendations([{
        "zone_id": "Z1",
        "zone_name": "North Gate",
        "risk_level": "HIGH RISK",
        "risk_score": 68.0,
        "utilization": 72.0,
        "density_score": 60.0,
        "density_change_score": 65.0,
        "counterflow_ratio": 0.30,
        "counterflow_score": 45.0,
        "abnormal_movement_score": 70.0,
        "expected_direction": "DOWN",
    }])
    actions_txt = " | ".join(a["action"] + " " + a["reason"] for a in cats["high_priority"])
    assert "72%" in actions_txt
    assert "30%" in actions_txt
    assert "Investigate Movement Turbulence" in actions_txt
    assert "Pre-Position Perimeter Guards" in actions_txt
    assert all(a.get("zone_id") for a in cats["high_priority"])

    # Multi-zone incident deduplication must NOT shatter when Z1 & Z2 alternate on same timestamps
    va = VideoAnalyzer()
    raw = []
    for sec in (1.0, 2.0, 3.0):
        t_str = f"00:0{int(sec)}"
        for zid in ("Z1", "Z2"):
            raw.append({
                "time_sec": sec,
                "time_str": t_str,
                "zone_id": zid,
                "zone_name": zid,
                "severity": "HIGH RISK",
                "event_type": "HIGH DENSITY EVENT",
                "reason": "High density",
                "peak_numeric": 80.0 + sec,
                "peak_val": f"Util {80 + int(sec)}%",
            })
    dedup = va._deduplicate_events(raw)
    assert len(dedup) == 2
    assert {d["zone_id"] for d in dedup} == {"Z1", "Z2"}
    assert all(d["peak_val"] == "Util 83%" for d in dedup)

    # DemoSimulationEngine vertical & diagonal velocities + non-negative counts
    diag_zone = Zone(id="ZD", facility_id="F", name="Diag", area=50, capacity=2, expected_direction="UP-RIGHT")
    de = DemoSimulationEngine([diag_zone])
    de.set_scenario("COUNTER-FLOW")
    step = de.step()["ZD"]
    assert step["people_count"] >= 0
    assert all(tr.speed > 0.0 for tr in step["tracks"])


def test_video_analyzer_keyframes_snapshot_positions_independently(tmp_path, monkeypatch):
    """Regression test: keyframes must snapshot TrackedPerson positions per frame (not mutate in-place)."""
    import cv2

    vid_p = str(tmp_path / "move.mp4")
    w = cv2.VideoWriter(vid_p, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(12):
        w.write(np.zeros((240, 320, 3), dtype=np.uint8))
    w.release()

    va = VideoAnalyzer()
    step_calls = {"i": 0}

    def fake_detect(_frame):
        x = 40.0 + step_calls["i"] * 18.0
        step_calls["i"] += 1
        return [DetectionBox(x, 60.0, x + 30.0, 140.0, 0.92)]

    monkeypatch.setattr(va.detector, "detect", fake_detect)
    res = va.analyze_complete_video(vid_p, total_guards=4, sample_fps=10.0)
    kfs = res["keyframe_samples"]
    assert len(kfs) >= 2
    assert kfs[0]["preview_base64"] != kfs[-1]["preview_base64"]
