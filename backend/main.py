import os
import re
import sys
import math
import time
import shutil
import asyncio
import datetime
import threading
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional, List

import cv2
import numpy as np

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request, UploadFile, File
from fastapi.responses import StreamingResponse, Response, JSONResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from core.paths import UPLOADS_DIR, project_path, yolo_model_path
from core.config import load_settings, save_settings, normalize_weights
from core.auth import (
    AuthService,
    AuthError,
    RateLimitError,
    SESSION_COOKIE_NAME,
    CSRF_COOKIE_NAME,
    get_auth_secret,
)
from backend.camera.camera_manager import CameraManager
from backend.detection.yolo_detector import YOLOPersonDetector
from backend.tracking.tracker import RealtimeTracker
from backend.zones.zone_manager import ZoneManager
from backend.zones.zone_discoverer import ZoneDiscoverer
from backend.analytics.density import compute_zone_density_metrics, compute_density_rate_of_change
from backend.analytics.movement import compute_movement_vectors
from backend.analytics.counterflow import compute_zone_counterflow
from backend.analytics.abnormal import detect_realtime_abnormal_movement
from backend.analytics.heatmap import build_heatmap_payload
from backend.audio.audio_analyzer import RealtimeAudioAnalyzer
from backend.risk.risk_engine import RealtimeRiskEngine
from backend.alerts.alert_manager import RealtimeAlertManager
from backend.recommendations.recommendation_engine import RealtimeRecommendationEngine
from backend.guards.guard_allocator import RealtimeGuardAllocator
from backend.sessions.session_manager import SessionManager
from backend.streaming.stream_manager import StreamManager
from backend.websocket.live_socket import LiveSocketManager
from backend.database.database import LiveDatabase
from backend.video.video_analyzer import VideoAnalyzer
from src.simulation.demo_engine import DemoSimulationEngine
from src.utils.logger import logger

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

# Core service singletons (lazy YOLO model load avoids heavy double initialization on import)
_initial_cfg = load_settings()
_initial_conf = float(_initial_cfg.get("video", {}).get("confidence_threshold", 0.40))
_initial_guards = max(1, int(_initial_cfg.get("facility", {}).get("total_guards", 20)))

get_auth_secret()
db = LiveDatabase()
auth_service = AuthService(db=db)
camera_mgr = CameraManager(max_queue_size=2)
detector = YOLOPersonDetector(model_name=yolo_model_path(), confidence=_initial_conf, load=False)
tracker = RealtimeTracker()
zone_mgr = ZoneManager()
zone_discoverer = ZoneDiscoverer(detector=detector)
audio_analyzer = RealtimeAudioAnalyzer(
    spike_threshold=float(_initial_cfg.get("thresholds", {}).get("audio_spike_threshold", 0.35))
)
risk_engine = RealtimeRiskEngine()
alert_mgr = RealtimeAlertManager()
rec_engine = RealtimeRecommendationEngine()
guard_allocator = RealtimeGuardAllocator(initial_guards=_initial_guards, db=db)
session_mgr = SessionManager()
stream_mgr = StreamManager()
ws_mgr = LiveSocketManager()
video_analyzer = VideoAnalyzer(detector=detector, guard_allocator=guard_allocator)

# Background complete video analysis job state
video_analysis_job: Dict[str, Any] = {
    "status": "IDLE",  # "IDLE", "PROCESSING", "COMPLETED", "ERROR"
    "progress_pct": 0,
    "frames_analyzed": 0,
    "total_frames": 0,
    "current_stage": "READY",
    "stage_detail": "Ready for complete video analysis",
    "result": None,
    "error": None
}
video_analysis_lock = threading.RLock()
video_analysis_thread: Optional[threading.Thread] = None

# Pipeline execution controls
pipeline_running = False
pipeline_thread: Optional[threading.Thread] = None
pipeline_lock = threading.RLock()
current_mode = "LIVE"  # "LIVE", "VIDEO", "DEMO"
total_facility_guards = _initial_guards

# Rolling density histories for rate-of-change calculation: {zone_id: [(timestamp, count)]}
zone_count_histories: Dict[str, List] = {}

# Demo Simulation Engine instance for DEMO mode
demo_engine: Optional[DemoSimulationEngine] = None

# Shutdown & single 10 Hz WebSocket broadcaster task state
_shutdown_flag = threading.Event()
_broadcaster_task: Optional[asyncio.Task] = None
_broadcaster_loop: Optional[asyncio.AbstractEventLoop] = None
_standby_jpeg_cache: Optional[bytes] = None


def _apply_settings_config(cfg: Dict[str, Any]):
    """Applies loaded settings.yaml configuration to runtime engines."""
    global total_facility_guards
    fac_cfg = cfg.get("facility", {})
    vid_cfg = cfg.get("video", {})
    risk_cfg = cfg.get("risk", {})
    weights_cfg = cfg.get("weights", {})

    if "total_guards" in fac_cfg and fac_cfg["total_guards"] is not None:
        total_facility_guards = max(1, int(fac_cfg["total_guards"]))
        guard_allocator.get_dispatch_snapshot(total_guards=total_facility_guards)

    if "confidence_threshold" in vid_cfg and vid_cfg["confidence_threshold"] is not None:
        detector.set_confidence(float(vid_cfg["confidence_threshold"]))

    if isinstance(weights_cfg, dict) and weights_cfg:
        risk_engine.update_weights(weights_cfg)
        video_analyzer.risk_engine.update_weights(weights_cfg)

    if isinstance(risk_cfg, dict) and risk_cfg:
        mapped_thresholds = {}
        if "safe_threshold" in risk_cfg:
            mapped_thresholds["safe"] = float(risk_cfg["safe_threshold"])
        elif "safe" in risk_cfg:
            mapped_thresholds["safe"] = float(risk_cfg["safe"])
        if "warning_threshold" in risk_cfg:
            mapped_thresholds["warning"] = float(risk_cfg["warning_threshold"])
        elif "warning" in risk_cfg:
            mapped_thresholds["warning"] = float(risk_cfg["warning"])
        if "high_risk_threshold" in risk_cfg:
            mapped_thresholds["high_risk"] = float(risk_cfg["high_risk_threshold"])
        elif "high_risk" in risk_cfg:
            mapped_thresholds["high_risk"] = float(risk_cfg["high_risk"])
        if mapped_thresholds:
            risk_engine.update_thresholds(mapped_thresholds)
            video_analyzer.risk_engine.update_thresholds(mapped_thresholds)


_apply_settings_config(_initial_cfg)


# Telemetry state cache
latest_state_payload: Dict[str, Any] = {
    "status": "STOPPED",
    "mode": "LIVE CAMERA",
    "source": "0",
    "session_id": "NONE",
    "total_people": 0,
    "current_people": 0,
    "peak_people": 0,
    "average_people": 0.0,
    "unique_people": 0,
    "min_people": 0,
    "active_zones": 0,
    "high_risk_zones": 0,
    "critical_zones": 0,
    "active_alerts_count": 0,
    "overall_risk": 0.0,
    "risk_level": "SAFE",
    "zones": [],
    "alerts": [],
    "recommendations": [],
    "stable_action": None,
    "categorized_actions": {
        "immediate": [],
        "high_priority": [],
        "monitoring": [],
        "preventive": []
    },
    "action_change_history": [],
    "guard_allocation": {
        "total_available_guards": total_facility_guards,
        "total_guards": total_facility_guards,
        "allocated_guards": 0,
        "assigned_guards": 0,
        "unallocated_guards": total_facility_guards,
        "unassigned_guards": total_facility_guards,
        "reallocation_reason": "Monitoring standby. Set available guards to begin.",
        "allocations": [],
        **guard_allocator.get_dispatch_snapshot(total_guards=total_facility_guards),
    },
    "fps": {"camera": 0.0, "processing": 0.0, "latency_ms": 0.0},
    "audio": {"available": False, "status": "AUDIO: UNAVAILABLE", "audio_level": 0.0, "decibels": 0.0, "score": 0.0},
    "heatmap": build_heatmap_payload([], zone_mgr.get_all_zones(), {}),
    "device": detector.device
}
ws_mgr.last_state = latest_state_payload


def datetime_now_iso() -> str:
    return datetime.datetime.now().isoformat()


def _normalize_movement_score(mov_metrics: Dict[str, Any], tracks: List[Any], frame_h: int) -> float:
    """Computes a resolution-normalized 0-100 movement score when not precomputed."""
    if "movement_score" in mov_metrics and mov_metrics["movement_score"] is not None:
        return round(max(0.0, min(100.0, float(mov_metrics["movement_score"]))), 1)

    avg_speed = float(mov_metrics.get("average_speed", 0.0) or 0.0)
    if avg_speed <= 0.0:
        return 0.0

    heights = [
        float(getattr(t, "height", 0.0) or (t.bounding_box[3] - t.bounding_box[1]))
        for t in tracks
        if getattr(t, "bounding_box", None) is not None
    ]
    valid_heights = [h for h in heights if h > 10.0]
    ref_height = float(np.median(valid_heights)) if valid_heights else max(48.0, float(frame_h) * 0.22)
    # ~1 body-height/sec -> ~40 score; >=2.5 body-heights/sec -> 100 score
    norm_score = (avg_speed / max(10.0, ref_height)) * 40.0
    return round(max(0.0, min(100.0, norm_score)), 1)


def _attach_assigned_guards(zone_payloads: List[Dict[str, Any]], guard_alloc_data: Dict[str, Any]):
    alloc_by_zone = {
        a["zone_id"]: int(a.get("recommended_guards", 0))
        for a in guard_alloc_data.get("allocations", [])
        if "zone_id" in a
    }
    for zp in zone_payloads:
        assigned = alloc_by_zone.get(zp["zone_id"], 0)
        zp["assigned_guards"] = assigned
        zp["recommended_guards"] = assigned


def _step_demo_simulation_once():
    """Advances DEMO mode once per 10 Hz tick, renders synthetic frame, and updates telemetry."""
    global latest_state_payload
    with pipeline_lock:
        if current_mode != "DEMO" or demo_engine is None:
            return
        engine = demo_engine
        guards_budget = total_facility_guards
        active_session = session_mgr.get_current_session()

    zones = zone_mgr.get_all_zones()
    engine.zones = zones
    telemetries = engine.step()

    demo_zones: List[Dict[str, Any]] = []
    demo_zone_map: Dict[str, Dict[str, Any]] = {}
    all_demo_tracks: List[Any] = []
    total_p = 0
    max_audio_level = 0.0
    any_audio_spike = False

    for z in zones:
        t = telemetries.get(
            z.id,
            {
                "people_count": 30,
                "rate_of_change": 0.0,
                "abnormal_score": 10.0,
                "counterflow_ratio": 0.05,
                "audio_level": 0.25,
                "is_audio_spike": False,
                "tracks": [],
            },
        )
        p = int(max(0, t.get("people_count", 0)))
        total_p += p
        all_demo_tracks.extend(t.get("tracks", []))

        den_metrics = compute_zone_density_metrics(p, z.capacity, z.area)
        den_rate = float(t.get("rate_of_change", 0.0))
        cf_ratio = float(t.get("counterflow_ratio", 0.0))
        cf_score = min(100.0, max(0.0, cf_ratio * 100.0))
        cf_detected = cf_ratio > 0.20
        ab_score = float(t.get("abnormal_score", 0.0))
        ab_detected = ab_score >= 50.0
        aud_lvl = float(t.get("audio_level", 0.0))
        is_spike = bool(t.get("is_audio_spike", False))
        max_audio_level = max(max_audio_level, aud_lvl)
        any_audio_spike = any_audio_spike or is_spike

        mov_score = round(min(100.0, max(10.0, ab_score * 0.85)), 1)
        aud_score = round(min(100.0, aud_lvl * 100.0), 1)

        r_eval = risk_engine.evaluate_zone_risk(
            zone_id=z.id,
            density_score=den_metrics["density_score"],
            density_rate=den_rate,
            movement_score=mov_score,
            counterflow_score=cf_score,
            abnormal_score=ab_score,
            audio_score=aud_score,
            audio_available=True,
        )

        alert_mgr.evaluate_telemetry(
            zone_id=z.id,
            risk_level=r_eval["risk_level"],
            risk_score=r_eval["risk_score"],
            utilization=den_metrics["utilization_pct"],
            counterflow_data={
                "counterflow_detected": cf_detected,
                "counterflow_ratio": cf_ratio,
                "score": cf_score,
            },
            abnormal_data={
                "is_abnormal": ab_detected,
                "abnormal_score": ab_score,
                "reasons": ["Simulated movement turbulence"],
            },
            primary_reason=r_eval["primary_reason"],
            audio_telemetry={
                "available": True,
                "is_spike": is_spike,
                "audio_level_pct": aud_score,
                "score": max(aud_score, 75.0) if is_spike else aud_score,
            },
        )

        zp = {
            "id": z.id,
            "zone_id": z.id,
            "name": z.name,
            "zone_name": z.name,
            "capacity": z.capacity,
            "area": z.area,
            "people_count": p,
            "utilization": den_metrics["utilization_pct"],
            "density_ppm2": den_metrics["density_ppm2"],
            "density_score": r_eval["density_score"],
            "density_rate": round(den_rate, 2),
            "density_change_score": r_eval["density_change_score"],
            "movement_score": r_eval["movement_score"],
            "counterflow_score": r_eval["counterflow_score"],
            "counterflow_ratio": round(cf_ratio, 3),
            "counterflow_detected": cf_detected,
            "abnormal_movement_score": r_eval["abnormal_score"],
            "abnormal_score": r_eval["abnormal_score"],
            "abnormal_detected": ab_detected,
            "audio_score": r_eval["audio_score"],
            "risk_score": r_eval["risk_score"],
            "risk_level": r_eval["risk_level"],
            "primary_reason": r_eval["primary_reason"],
            "expected_direction": z.expected_direction,
            "minimum_guards": z.minimum_guards,
            "priority": z.priority,
            "polygon": z.polygon,
        }
        demo_zones.append(zp)
        demo_zone_map[z.id] = zp

    fac_risk = risk_engine.evaluate_overall_facility_risk(demo_zones)
    recs = rec_engine.generate_recommendations(demo_zones)
    cat_recs = rec_engine.generate_categorized_recommendations(demo_zones, fac_risk)
    stable_act = rec_engine.live_tracker.update(demo_zones, fac_risk)
    g_alloc = guard_allocator.allocate(
        [z.to_dict() for z in zones],
        demo_zone_map,
        total_guards=guards_budget,
    )
    _attach_assigned_guards(demo_zones, g_alloc)

    live_alerts = alert_mgr.get_live_alerts(limit=25)
    active_alerts_cnt = alert_mgr.get_active_count()

    if active_session:
        active_session.update_metrics(
            current_people=total_p,
            overall_risk=fac_risk["overall_risk"],
            zone_data=demo_zones,
            alerts=live_alerts,
        )

    # Render synthetic demo frame into stream_mgr so MJPEG viewers see live demo simulation
    canvas = np.full((480, 640, 3), (18, 24, 38), dtype=np.uint8)
    for gx in range(0, 640, 40):
        cv2.line(canvas, (gx, 36), (gx, 480), (28, 36, 52), 1)
    for gy in range(40, 480, 40):
        cv2.line(canvas, (0, gy), (640, gy), (28, 36, 52), 1)
    stream_mgr.render_and_encode(
        frame=canvas,
        tracks=all_demo_tracks,
        zones=zones,
        zone_evals=demo_zone_map,
        camera_fps=10.0,
        inference_fps=10.0,
        latency_ms=8.0,
        mode_label=f"DEMO ({engine.active_scenario})",
        device="SIM",
    )

    session_id = active_session.session_id if active_session else "DEMO"
    demo_audio = {
        "available": True,
        "status": "SUDDEN SOUND SPIKE" if any_audio_spike else "SIMULATED NORMAL",
        "audio_level": round(max_audio_level, 3),
        "audio_level_pct": round(max_audio_level * 100.0, 1),
        "decibels": round(60.0 + max_audio_level * 35.0, 1),
        "is_spike": any_audio_spike,
        "score": round(max_audio_level * 100.0, 1),
    }

    heatmap_payload = build_heatmap_payload(
        tracks=all_demo_tracks,
        zones=zones,
        zone_evals=demo_zone_map,
        frame_w=640,
        frame_h=480,
    )

    latest_state_payload = {
        "status": "LIVE",
        "mode": "DEMO SIMULATION",
        "source": "DEMO",
        "session_id": session_id,
        "total_people": total_p,
        "current_people": total_p,
        "peak_people": active_session.peak_people if active_session else total_p,
        "average_people": active_session.avg_people if active_session else float(total_p),
        "unique_people": active_session.unique_people if active_session else total_p,
        "min_people": active_session.min_people if (active_session and active_session.min_people is not None) else total_p,
        "active_zones": len(demo_zones),
        "high_risk_zones": fac_risk.get("high_count", 0),
        "critical_zones": fac_risk.get("critical_count", 0),
        "active_alerts_count": active_alerts_cnt,
        "overall_risk": fac_risk["overall_risk"],
        "risk_level": fac_risk["risk_level"],
        "zones": demo_zones,
        "alerts": live_alerts,
        "recommendations": recs,
        "stable_action": stable_act,
        "categorized_actions": cat_recs,
        "action_change_history": rec_engine.get_action_change_history(),
        "guard_allocation": g_alloc,
        "fps": {"camera": 10.0, "processing": 10.0, "latency_ms": 8.0},
        "audio": demo_audio,
        "heatmap": heatmap_payload,
        "device": detector.device,
        "timestamp": datetime_now_iso(),
    }


async def _websocket_broadcaster_loop(stop_event: asyncio.Event):
    """Single 10 Hz background task stepping DEMO once per tick and broadcasting O(N)."""
    logger.info("10 Hz WebSocket broadcaster task started.")
    try:
        while not stop_event.is_set() and not _shutdown_flag.is_set():
            try:
                if current_mode == "DEMO" and demo_engine is not None:
                    await asyncio.to_thread(_step_demo_simulation_once)
                ws_mgr.last_state = latest_state_payload
                if ws_mgr.active_connections:
                    await ws_mgr.broadcast(latest_state_payload)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Broadcaster loop tick error: {e}")

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=0.1)
            except asyncio.TimeoutError:
                pass
    except asyncio.CancelledError:
        pass
    finally:
        logger.info("10 Hz WebSocket broadcaster task stopped.")


def _ensure_broadcaster_task() -> asyncio.Task:
    """Ensures exactly one 10 Hz broadcaster task exists on the running event loop."""
    global _broadcaster_task, _broadcaster_loop
    loop = asyncio.get_running_loop()
    if (
        _broadcaster_task is None
        or _broadcaster_task.done()
        or _broadcaster_loop is not loop
    ):
        stop_evt = asyncio.Event()
        _broadcaster_loop = loop
        _broadcaster_task = loop.create_task(_websocket_broadcaster_loop(stop_evt))
        _broadcaster_task._crowdnex_stop_event = stop_evt  # type: ignore[attr-defined]
    return _broadcaster_task


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """FastAPI lifespan: initializes settings, starts single 10 Hz broadcaster, cleans up on exit."""
    global _broadcaster_task
    _shutdown_flag.clear()
    _apply_settings_config(load_settings())
    task = _ensure_broadcaster_task()
    try:
        yield
    finally:
        _shutdown_flag.set()
        stop_evt = getattr(task, "_crowdnex_stop_event", None)
        if stop_evt is not None:
            stop_evt.set()
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        _broadcaster_task = None
        try:
            stop_camera()
        except Exception as e:
            logger.debug(f"Shutdown stop_camera error: {e}")


app = FastAPI(title="CrowdNex Real-Time Core API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


_PUBLIC_PATHS = {
    "/login",
    "/api/auth/login",
    "/api/auth/logout",
    "/api/auth/me",
    "/static/login.html",
    "/static/login.js",
    "/static/style.css",
    "/favicon.ico",
}


@app.middleware("http")
async def enforce_auth_and_headers(request: Request, call_next):
    path = request.url.path
    sid = request.cookies.get(SESSION_COOKIE_NAME)
    auth_sess = auth_service.validate_session(sid)

    if path not in _PUBLIC_PATHS:
        if not auth_sess:
            if path.startswith("/api/"):
                return JSONResponse(status_code=401, content={"detail": "Authentication required."})
            return RedirectResponse(url="/login", status_code=302)

        if request.method in ("POST", "PUT", "PATCH", "DELETE") and path.startswith("/api/"):
            csrf_hdr = request.headers.get("X-CSRF-Token")
            if not auth_service.verify_csrf(auth_sess, csrf_hdr):
                return JSONResponse(status_code=403, content={"detail": "Invalid or missing CSRF token."})

    request.state.auth_session = auth_sess
    request.state.auth_user = auth_sess["user"] if auth_sess else None

    response = await call_next(request)
    if path in ("/", "/login") or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


def background_ai_pipeline():
    """
    Dedicated AI Processing Worker Thread.
    Decoupled from camera capture thread.
    Wrapped in per-frame try/except and guaranteed finally cleanup so it never dies permanently.
    """
    global pipeline_running, latest_state_payload

    logger.info("AI Processing Worker Thread started.")
    proc_fps_counter = 0
    proc_fps_timer = time.time()
    current_processing_fps = 0.0

    try:
        while pipeline_running and not _shutdown_flag.is_set():
            try:
                if current_mode == "DEMO":
                    time.sleep(0.1)
                    continue

                frame_item = camera_mgr.get_latest_frame()
                if frame_item is None:
                    time.sleep(0.01)
                    continue

                raw_frame, capture_timestamp = frame_item
                if raw_frame is None or getattr(raw_frame, "size", 0) == 0:
                    continue

                ai_start_time = time.time()
                frame_h = int(raw_frame.shape[0]) if raw_frame.ndim >= 2 else 480
                frame_w = int(raw_frame.shape[1]) if raw_frame.ndim >= 2 else 640

                # 1. Real-time YOLOv8 Person Detection
                detections = detector.detect(raw_frame)

                # 2. Real-time Multi-Object Tracking
                tracked_people = tracker.update(detections, timestamp=ai_start_time)

                # 3. Spatial Zone Assignment
                zones = zone_mgr.get_all_zones()
                zone_tracks_map: Dict[str, List] = {z.id: [] for z in zones}

                for person in tracked_people:
                    zid = zone_mgr.assign_point_to_zone(
                        person.current_position[0], person.current_position[1]
                    )
                    person.zone_id = zid
                    if zid and zid in zone_tracks_map:
                        zone_tracks_map[zid].append(person)

                # 4. Multimodal Real-Time Analytics & Risk Calculation per Zone
                zone_eval_results: List[Dict[str, Any]] = []
                zone_eval_map: Dict[str, Dict[str, Any]] = {}
                now = time.time()
                audio_metrics = audio_analyzer.get_metrics()
                audio_avail = bool(audio_metrics.get("available", False))
                aud_score = float(audio_metrics.get("score", 0.0)) if audio_avail else None

                for idx, z in enumerate(zones):
                    z_tracks = zone_tracks_map[z.id]
                    p_cnt = len(z_tracks)

                    hist = zone_count_histories.setdefault(z.id, [])
                    hist.append((now, p_cnt))
                    zone_count_histories[z.id] = [h for h in hist if now - h[0] <= 10.0]

                    den_metrics = compute_zone_density_metrics(p_cnt, z.capacity, z.area)
                    den_rate = compute_density_rate_of_change(zone_count_histories[z.id])
                    mov_metrics = compute_movement_vectors(z_tracks)
                    mov_score = _normalize_movement_score(mov_metrics, z_tracks, frame_h)
                    cf_metrics = compute_zone_counterflow(z_tracks, z.expected_direction)
                    ab_metrics = detect_realtime_abnormal_movement(z_tracks)

                    r_eval = risk_engine.evaluate_zone_risk(
                        zone_id=z.id,
                        density_score=den_metrics["density_score"],
                        density_rate=den_rate,
                        movement_score=mov_score,
                        counterflow_score=cf_metrics["score"],
                        abnormal_score=ab_metrics["abnormal_score"],
                        audio_score=aud_score,
                        audio_available=audio_avail,
                    )

                    # Evaluate alerts (pass facility mic telemetry once on primary zone to avoid N duplicates)
                    alert_mgr.evaluate_telemetry(
                        zone_id=z.id,
                        risk_level=r_eval["risk_level"],
                        risk_score=r_eval["risk_score"],
                        utilization=den_metrics["utilization_pct"],
                        counterflow_data=cf_metrics,
                        abnormal_data=ab_metrics,
                        primary_reason=r_eval["primary_reason"],
                        audio_telemetry=audio_metrics if idx == 0 else None,
                    )

                    zone_payload = {
                        "id": z.id,
                        "zone_id": z.id,
                        "name": z.name,
                        "zone_name": z.name,
                        "capacity": z.capacity,
                        "area": z.area,
                        "people_count": p_cnt,
                        "utilization": den_metrics["utilization_pct"],
                        "density_ppm2": den_metrics["density_ppm2"],
                        "density_score": r_eval["density_score"],
                        "density_rate": round(den_rate, 2),
                        "density_change_score": r_eval["density_change_score"],
                        "movement_score": r_eval["movement_score"],
                        "average_speed": mov_metrics.get("average_speed", 0.0),
                        "counterflow_score": r_eval["counterflow_score"],
                        "counterflow_ratio": cf_metrics["counterflow_ratio"],
                        "counterflow_detected": cf_metrics["counterflow_detected"],
                        "abnormal_movement_score": r_eval["abnormal_score"],
                        "abnormal_score": r_eval["abnormal_score"],
                        "abnormal_detected": ab_metrics["is_abnormal"],
                        "audio_score": r_eval["audio_score"],
                        "risk_score": r_eval["risk_score"],
                        "risk_level": r_eval["risk_level"],
                        "primary_reason": r_eval["primary_reason"],
                        "expected_direction": z.expected_direction,
                        "minimum_guards": z.minimum_guards,
                        "priority": z.priority,
                        "polygon": z.polygon,
                    }
                    zone_eval_results.append(zone_payload)
                    zone_eval_map[z.id] = zone_payload

                # Facility Aggregate Risk
                facility_risk = risk_engine.evaluate_overall_facility_risk(zone_eval_results)
                total_people = len(tracked_people)

                # Dynamic Recommendations & Stable Action Tracking
                recommendations = rec_engine.generate_recommendations(zone_eval_results)
                stable_action = rec_engine.live_tracker.update(zone_eval_results, facility_risk)
                categorized_actions = rec_engine.generate_categorized_recommendations(
                    zone_eval_results, facility_risk
                )
                action_change_history = rec_engine.get_action_change_history()

                # Guard Allocations
                guard_alloc_data = guard_allocator.allocate(
                    zones=[z.to_dict() for z in zones],
                    zone_risks=zone_eval_map,
                    total_guards=total_facility_guards,
                )
                _attach_assigned_guards(zone_eval_results, guard_alloc_data)

                # Live Alerts Queue (active + retained resolved history; strict active count)
                live_alerts = alert_mgr.get_live_alerts(limit=25)
                active_alerts_cnt = alert_mgr.get_active_count()

                # Update Session Metrics
                active_session = session_mgr.get_current_session()
                session_id = active_session.session_id if active_session else "STANDBY"
                track_ids = [p.track_id for p in tracked_people]
                if active_session:
                    active_session.update_metrics(
                        current_people=total_people,
                        overall_risk=facility_risk["overall_risk"],
                        zone_data=zone_eval_results,
                        alerts=live_alerts,
                        tracked_ids=track_ids,
                    )

                total_latency_ms = (time.time() - capture_timestamp) * 1000.0
                proc_fps_counter += 1
                elapsed_fps = time.time() - proc_fps_timer
                if elapsed_fps >= 1.0:
                    current_processing_fps = round(proc_fps_counter / elapsed_fps, 1)
                    proc_fps_counter = 0
                    proc_fps_timer = time.time()

                # 5. Render Video Overlay & Encode JPEG
                mode_str = "LIVE CAMERA" if current_mode == "LIVE" else "VIDEO FILE"
                stream_mgr.render_and_encode(
                    frame=raw_frame,
                    tracks=tracked_people,
                    zones=zones,
                    zone_evals=zone_eval_map,
                    camera_fps=camera_mgr.camera_fps,
                    inference_fps=current_processing_fps,
                    latency_ms=total_latency_ms,
                    mode_label=mode_str,
                    device=detector.device,
                )

                heatmap_payload = build_heatmap_payload(
                    tracks=tracked_people,
                    zones=zones,
                    zone_evals=zone_eval_map,
                    frame_w=frame_w,
                    frame_h=frame_h,
                )

                # 6. Construct Telemetry State Payload
                latest_state_payload = {
                    "status": (
                        "LIVE"
                        if camera_mgr.is_running and not camera_mgr.is_paused
                        else ("PAUSED" if camera_mgr.is_paused else "STOPPED")
                    ),
                    "mode": mode_str,
                    "source": camera_mgr.source_target,
                    "session_id": session_id,
                    "total_people": total_people,
                    "current_people": total_people,
                    "peak_people": active_session.peak_people if active_session else total_people,
                    "average_people": active_session.avg_people if active_session else float(total_people),
                    "unique_people": active_session.unique_people if active_session else total_people,
                    "min_people": (
                        active_session.min_people
                        if (active_session and active_session.min_people is not None)
                        else total_people
                    ),
                    "active_zones": len(zones),
                    "high_risk_zones": facility_risk.get("high_count", 0),
                    "critical_zones": facility_risk.get("critical_count", 0),
                    "active_alerts_count": active_alerts_cnt,
                    "overall_risk": facility_risk["overall_risk"],
                    "risk_level": facility_risk["risk_level"],
                    "zones": zone_eval_results,
                    "alerts": live_alerts,
                    "recommendations": recommendations,
                    "stable_action": stable_action,
                    "categorized_actions": categorized_actions,
                    "action_change_history": action_change_history,
                    "guard_allocation": guard_alloc_data,
                    "fps": {
                        "camera": camera_mgr.camera_fps,
                        "processing": current_processing_fps,
                        "latency_ms": round(total_latency_ms, 1),
                    },
                    "audio": audio_metrics,
                    "heatmap": heatmap_payload,
                    "device": detector.device,
                    "timestamp": datetime_now_iso(),
                }
            except Exception as frame_err:
                logger.error(f"AI pipeline frame processing error: {frame_err}", exc_info=True)
                time.sleep(0.05)
    finally:
        pipeline_running = False
        logger.info("AI Processing Worker Thread terminated.")


def _stop_and_cleanse_active_run() -> Optional[Dict[str, Any]]:
    """Stops active pipeline/camera/audio/demo, clears stale frame, ends & records session."""
    global pipeline_running, pipeline_thread, demo_engine

    with pipeline_lock:
        pipeline_running = False
        old_thread = pipeline_thread
        pipeline_thread = None
        demo_engine = None

        camera_mgr.stop()
        audio_analyzer.stop()
        stream_mgr.stop_recording()
        stream_mgr.clear_frame()

        prev_summary = session_mgr.end_current_session()
        if prev_summary:
            try:
                db.record_session(prev_summary)
            except Exception as e:
                logger.warning(f"Failed recording session in DB: {e}")

    if old_thread and old_thread.is_alive() and old_thread is not threading.current_thread():
        old_thread.join(timeout=2.0)

    with pipeline_lock:
        tracker.reset()
        alert_mgr.reset()
        rec_engine.live_tracker.reset()
        zone_count_histories.clear()
        guard_allocator.reset_dispatches(total_guards=total_facility_guards)

    return prev_summary


def _ensure_pipeline_worker_started():
    global pipeline_running, pipeline_thread
    if not pipeline_running or pipeline_thread is None or not pipeline_thread.is_alive():
        pipeline_running = True
        pipeline_thread = threading.Thread(
            target=background_ai_pipeline,
            name="AIProcessingWorker",
            daemon=True,
        )
        pipeline_thread.start()


# -------------------------------------------------------------
# REST API ENDPOINTS
# -------------------------------------------------------------

class CameraStartRequest(BaseModel):
    source: str = "0"
    source_type: str = "LIVE"  # "LIVE", "VIDEO", "DEMO"
    total_guards: Optional[int] = None


class VideoAnalyzeRequest(BaseModel):
    source: str = "0"
    source_type: str = "VIDEO"  # "LIVE" or "VIDEO"
    sample_count: int = 6


class SessionStartConfiguredRequest(BaseModel):
    source: str = "0"
    source_type: str = "LIVE"  # "LIVE", "VIDEO", "DEMO"
    total_guards: int = 12
    zones: Optional[List[Dict[str, Any]]] = None


class VideoMetadataRequest(BaseModel):
    source: str


class CompleteVideoAnalyzeRequest(BaseModel):
    source: str
    total_guards: int = 12
    approved_guards: Optional[int] = None
    session_id: Optional[str] = None
    sample_fps: float = 3.0


class VideoAllocateGuardsRequest(BaseModel):
    total_guards: int


class SettingsRequest(BaseModel):
    confidence: Optional[float] = None
    total_guards: Optional[int] = None
    weights: Optional[Dict[str, float]] = None
    thresholds: Optional[Dict[str, float]] = None


class GuardDispatchRequest(BaseModel):
    zone_id: str
    guard_id: Optional[str] = None
    reason: Optional[str] = "Dispatched to affected zone"


class GuardAcknowledgeRequest(BaseModel):
    assignment_id: Optional[str] = None
    guard_id: Optional[str] = None


class GuardStatusUpdateRequest(BaseModel):
    assignment_id: Optional[str] = None
    guard_id: Optional[str] = None
    status: str


class HeatmapOverlayRequest(BaseModel):
    enabled: bool


class GuardRegisterRequest(BaseModel):
    name: str
    guard_id: Optional[str] = None
    status: str = "AVAILABLE"
    admin_id: str = "admin"


class GuardManualAssignRequest(BaseModel):
    zone_id: str
    guard_ids: List[str]
    reason: str = "Manual admin reinforcement"
    admin_id: str = "admin"


class GuardTransferRequest(BaseModel):
    guard_id: str
    to_zone_id: str
    reason: str = "Tactical zone transfer"
    admin_id: str = "admin"


class GuardReleaseRequest(BaseModel):
    guard_id: str
    reason: str = "Released by admin"
    admin_id: str = "admin"
    force: bool = False


class GuardUnitStatusRequest(BaseModel):
    guard_id: str
    status: str
    reason: str = "Admin status update"
    admin_id: str = "admin"


class EmergencyReviewRequest(BaseModel):
    request_id: str
    approve: bool
    admin_id: str = "admin"
    reassign_guard_ids: Optional[List[str]] = None


class DeploymentConfigRequest(BaseModel):
    approved_guards: int
    video_source: str = ""
    session_id: Optional[str] = None
    admin_id: str = "admin"


class ApproveAdditionalDeploymentRequest(BaseModel):
    additional_count: Optional[int] = None
    new_approved_guards: Optional[int] = None
    admin_id: str = "admin"
    reason: str = "Admin confirmed additional guard deployment"


class AlertNotificationDeployRecommendedRequest(BaseModel):
    notification_id: str
    admin_id: str = "admin"


class AlertNotificationDeployManualRequest(BaseModel):
    notification_id: str
    guard_ids: List[str]
    reason: str = ""
    admin_id: str = "admin"


class AlertNotificationDismissRequest(BaseModel):
    notification_id: str
    admin_id: str = "admin"


def _refresh_guard_allocation_in_state():
    """Synchronizes latest_state_payload guard_allocation snapshot with GuardAllocator state."""
    snap = guard_allocator.get_dispatch_snapshot(total_guards=total_facility_guards)
    ga = dict(latest_state_payload.get("guard_allocation") or {})
    alloc_rows = list(ga.get("allocations") or [])

    # Sync per-zone assigned counts & dispatch lists if zones exist
    active_by_zone: Dict[str, List[Dict[str, Any]]] = {}
    for asg in snap["active_assignments"]:
        active_by_zone.setdefault(asg["zone_id"], []).append(
            {
                "guard_id": asg["guard_id"],
                "guard_name": asg.get("guard_name", asg["guard_id"]),
                "assignment_id": asg["assignment_id"],
                "status": asg["status"],
                "allocation_type": asg.get("allocation_type", "Automatic"),
                "assigned_at": asg.get("assigned_at"),
            }
        )

    for row in alloc_rows:
        zid = row.get("zone_id")
        if zid:
            zd = active_by_zone.get(zid, [])
            row["assigned_guard_ids"] = [d["guard_id"] for d in zd]
            row["dispatches"] = zd
            row["recommended_guards"] = len(zd)
            row["allocated_guards"] = len(zd)
            row["guards"] = len(zd)

    allocated_cnt = len(snap["active_assignments"])
    ga.update({
        "total_available_guards": total_facility_guards,
        "total_guards": total_facility_guards,
        "allocated_guards": allocated_cnt,
        "assigned_guards": allocated_cnt,
        "unallocated_guards": snap["available_count"],
        "unassigned_guards": snap["available_count"],
        "available_guard_count": snap["available_count"],
        "allocations": alloc_rows,
        **snap,
    })
    ga["deployment_board"] = _build_live_deployment_board(ga)
    latest_state_payload["guard_allocation"] = ga
    ws_mgr.last_state = latest_state_payload
    return ga


@app.post("/api/video/analyze")
def analyze_video(req: VideoAnalyzeRequest):
    """Pre-monitoring dynamic zone discovery."""
    logger.info(f"Received video analysis request for: {req.source} ({req.source_type})")
    try:
        return zone_discoverer.analyze_source(
            source=req.source,
            source_type=req.source_type.upper(),
            sample_count=req.sample_count,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Video analysis exception: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/video/upload")
async def upload_video(file: Optional[UploadFile] = File(None)):
    """
    Securely uploads a video file to core.paths.UPLOADS_DIR.
    Rejects missing filenames, strips path traversal, sanitizes characters, and validates extension.
    """
    if file is None or file.filename is None or not str(file.filename).strip():
        raise HTTPException(status_code=400, detail="Missing video filename.")

    normalized_raw = str(file.filename).replace("\\", "/").strip()
    base_name = os.path.basename(normalized_raw).strip()
    if not base_name or base_name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", base_name).lstrip(".")
    stem, ext = os.path.splitext(sanitized)
    ext_lower = ext.lower()
    if not stem or ext_lower not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video extension '{ext}'. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}",
        )

    safe_filename = f"{stem}{ext_lower}"
    uploads_root = os.path.abspath(UPLOADS_DIR)
    os.makedirs(uploads_root, exist_ok=True)
    dest_path = os.path.abspath(os.path.join(uploads_root, safe_filename))

    if os.path.commonpath([uploads_root, dest_path]) != uploads_root:
        raise HTTPException(status_code=400, detail="Invalid upload destination.")

    try:
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        logger.info(f"Video uploaded successfully to {dest_path}")
        return {
            "status": "SUCCESS",
            "file_path": dest_path,
            "file_name": safe_filename,
            "message": "Video uploaded successfully.",
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to upload video: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {e}")


@app.post("/api/video/metadata")
def get_video_metadata_endpoint(req: VideoMetadataRequest):
    """Returns video duration, resolution, fps, file size, and total frames."""
    try:
        return video_analyzer.get_video_metadata(req.source)
    except Exception as e:
        logger.error(f"Error fetching video metadata: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/video/analyze_complete")
def start_complete_video_analysis(req: CompleteVideoAnalyzeRequest):
    """Executes end-to-end multi-stage video analysis asynchronously in a background thread."""
    global video_analysis_thread

    if not req.source or not str(req.source).strip():
        raise HTTPException(status_code=400, detail="Video source path is required.")

    guards_budget = max(0, int(req.approved_guards if req.approved_guards is not None else req.total_guards))
    if guards_budget < 1:
        raise HTTPException(status_code=400, detail="Number of guards to deploy must be at least 1.")

    try:
        dep_cfg = guard_allocator.configure_deployment(
            approved_guards=guards_budget,
            video_source=req.source,
            session_id=req.session_id,
            admin_id="admin",
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    session_id_out = dep_cfg.get("session_id")

    with video_analysis_lock:
        if video_analysis_job["status"] == "PROCESSING":
            return {
                "status": "ALREADY_RUNNING",
                "message": "A complete video analysis is already in progress.",
                "progress_pct": video_analysis_job.get("progress_pct", 0),
            }

        video_analysis_job.update(
            {
                "status": "PROCESSING",
                "progress_pct": 0,
                "frames_analyzed": 0,
                "total_frames": 0,
                "current_stage": "PERSON DETECTION",
                "stage_detail": "Starting end-to-end video analysis...",
                "result": None,
                "error": None,
            }
        )

    def run_complete_analysis():
        global total_facility_guards
        def on_progress(p_dict):
            with video_analysis_lock:
                video_analysis_job.update(p_dict)

        try:
            res = video_analyzer.analyze_complete_video(
                video_path=req.source,
                total_guards=guards_budget,
                sample_fps=req.sample_fps,
                progress_callback=on_progress,
            )
            with video_analysis_lock:
                total_facility_guards = guards_budget
                video_analysis_job["status"] = "COMPLETED"
                video_analysis_job["progress_pct"] = 100
                video_analysis_job["current_stage"] = "FINALIZED"
                video_analysis_job["stage_detail"] = "100% Complete. Final decisions frozen."
                video_analysis_job["result"] = res
                if isinstance(res, dict) and res.get("guard_allocation"):
                    latest_state_payload["guard_allocation"] = res["guard_allocation"]
                    if res.get("zone_telemetry"):
                        latest_state_payload["zones"] = res["zone_telemetry"]
                    ws_mgr.last_state = latest_state_payload
        except Exception as ex:
            logger.error(f"Complete video analysis failed: {ex}")
            with video_analysis_lock:
                video_analysis_job["status"] = "ERROR"
                video_analysis_job["error"] = str(ex)
                video_analysis_job["stage_detail"] = f"Failed: {ex}"

    video_analysis_thread = threading.Thread(
        target=run_complete_analysis, name="CompleteVideoWorker", daemon=True
    )
    video_analysis_thread.start()

    return {
        "status": "STARTED",
        "session_id": session_id_out,
        "approved_guards": guards_budget,
        "deployment_config": dep_cfg,
        "message": "Complete video analysis initialized. Polling available on /api/video/analysis_status.",
    }


@app.get("/api/video/analysis_status")
def get_video_analysis_status():
    with video_analysis_lock:
        return dict(video_analysis_job)


@app.post("/api/video/allocate_guards")
def reallocate_video_guards(req: VideoAllocateGuardsRequest):
    global total_facility_guards
    if req.total_guards < 1:
        raise HTTPException(status_code=422, detail="total_guards must be >= 1")

    with video_analysis_lock:
        total_facility_guards = int(req.total_guards)
        res = video_analysis_job.get("result")
        if not res:
            raise HTTPException(
                status_code=400,
                detail="No completed video analysis available to reallocate guards for.",
            )

        telemetry_list = res.get("zone_telemetry") or []
        raw_zones = res.get("zones") or []
        source_entries = telemetry_list if telemetry_list else raw_zones

        raw_zone_meta = {
            (z.get("id") or z.get("zone_id")): z
            for z in raw_zones
            if isinstance(z, dict) and (z.get("id") or z.get("zone_id"))
        }

        zones_for_alloc: List[Dict[str, Any]] = []
        zone_risks: Dict[str, Dict[str, Any]] = {}

        for entry in source_entries:
            zid = entry.get("zone_id") or entry.get("id")
            if not zid:
                continue
            meta = raw_zone_meta.get(zid, {})
            zname = entry.get("zone_name") or entry.get("name") or meta.get("name") or zid
            min_guards = int(entry.get("minimum_guards", meta.get("minimum_guards", 1)))
            prio = int(entry.get("priority", meta.get("priority", 2)))
            cap = int(entry.get("capacity", meta.get("capacity", 100)))

            zones_for_alloc.append(
                {
                    "id": zid,
                    "zone_id": zid,
                    "name": zname,
                    "capacity": cap,
                    "minimum_guards": min_guards,
                    "priority": prio,
                }
            )

            people_cnt = entry.get("people_count")
            if people_cnt is None:
                people_cnt = entry.get("peak_people", entry.get("current_people", 0))
            util_val = entry.get("utilization")
            if util_val is None:
                util_val = entry.get("peak_utilization", 0.0)
            abn_val = entry.get("abnormal_movement_score")
            if abn_val is None:
                abn_val = entry.get("abnormal_score", 0.0)
            cf_ratio = entry.get("counterflow_ratio")
            if cf_ratio is None:
                cf_ratio = float(entry.get("counterflow_score", 0.0)) / 100.0

            zone_risks[zid] = {
                "zone_id": zid,
                "zone_name": zname,
                "people_count": int(people_cnt or 0),
                "utilization": float(util_val or 0.0),
                "counterflow_ratio": float(cf_ratio or 0.0),
                "abnormal_movement_score": float(abn_val or 0.0),
                "risk_score": float(entry.get("risk_score", 0.0) or 0.0),
                "risk_level": entry.get("risk_level", "SAFE") or "SAFE",
            }

        new_alloc = guard_allocator.allocate(
            zones_for_alloc, zone_risks, total_guards=req.total_guards
        )
        res["guard_allocation"] = new_alloc

        alloc_by_zone = {
            a["zone_id"]: a["recommended_guards"]
            for a in new_alloc.get("allocations", [])
        }
        for zs in telemetry_list:
            zid = zs.get("zone_id") or zs.get("id")
            if zid in alloc_by_zone:
                zs["recommended_guards"] = alloc_by_zone[zid]
                zs["assigned_guards"] = alloc_by_zone[zid]

        latest_state_payload["guard_allocation"] = new_alloc
        if telemetry_list:
            latest_state_payload["zones"] = telemetry_list
        ws_mgr.last_state = latest_state_payload

        return {"status": "SUCCESS", "guard_allocation": new_alloc}


@app.get("/api/live/action_history")
def get_action_history():
    return {
        "action_change_history": rec_engine.get_action_change_history(),
        "stable_action": rec_engine.live_tracker.get_stable_action(),
    }


@app.get("/api/live/alerts_filtered")
def get_filtered_alerts(severity: Optional[str] = None):
    summary = alert_mgr.get_final_alert_summary()
    events_list = summary.get("incidents", summary.get("events", []))
    if severity and severity.upper() != "ALL":
        events_list = [
            inc
            for inc in events_list
            if inc.get("severity", "").upper() == severity.upper()
        ]
    summary["incidents"] = events_list
    summary["events"] = events_list
    return summary


@app.post("/api/session/start_configured")
def start_configured_session(req: SessionStartConfiguredRequest):
    """Starts a new monitoring session with Admin-confirmed zones and guard budget."""
    global current_mode, total_facility_guards, demo_engine

    if req.total_guards < 1:
        raise HTTPException(status_code=422, detail="total_guards must be >= 1")

    mode_upper = req.source_type.upper()
    if mode_upper not in ("LIVE", "VIDEO", "DEMO"):
        raise HTTPException(status_code=400, detail=f"Invalid source_type: {req.source_type}")

    _stop_and_cleanse_active_run()

    with pipeline_lock:
        if req.zones is not None and len(req.zones) > 0:
            try:
                zone_mgr.set_zones(req.zones)
            except ValueError as ve:
                raise HTTPException(status_code=400, detail=str(ve))

        current_mode = mode_upper
        total_facility_guards = max(1, int(req.total_guards))

        if current_mode == "DEMO":
            demo_engine = DemoSimulationEngine(zone_mgr.get_all_zones())
            sess = session_mgr.create_session("DEMO_SYNTHETIC", "DEMO")
            _step_demo_simulation_once()
            return {
                "status": "SUCCESS",
                "mode": "DEMO",
                "session_id": sess.session_id,
                "total_guards": total_facility_guards,
                "zones": [z.to_dict() for z in zone_mgr.get_all_zones()],
                "message": "Configured demo session started.",
            }

        success, message = camera_mgr.start(source=req.source, source_type=current_mode)
        if not success:
            raise HTTPException(status_code=400, detail=message)

        audio_analyzer.start()
        sess = session_mgr.create_session(source=req.source, source_type=current_mode)

        # Immediately compute initial baseline guard allocation for active zones so UI shows Total/Assigned/Remaining right away
        init_zones = zone_mgr.get_all_zones()
        init_alloc = guard_allocator.allocate(
            zones=[z.to_dict() for z in init_zones],
            zone_risks={z.id: {"risk_score": 0.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0} for z in init_zones},
            total_guards=total_facility_guards,
        )
        latest_state_payload["guard_allocation"] = init_alloc
        ws_mgr.last_state = latest_state_payload

        _ensure_pipeline_worker_started()

        active_zones = [z.to_dict() for z in init_zones]
        return {
            "status": "SUCCESS",
            "mode": current_mode,
            "source": req.source,
            "session_id": sess.session_id,
            "total_guards": total_facility_guards,
            "guard_allocation": init_alloc,
            "zones": active_zones,
            "active_zones": active_zones,
            "message": f"Real-time monitoring active. Guard pool: {total_facility_guards}. Active sectors: {len(active_zones)}.",
        }


@app.post("/api/camera/start")
def start_camera(req: CameraStartRequest):
    global current_mode, total_facility_guards, demo_engine

    if req.total_guards is not None and req.total_guards < 1:
        raise HTTPException(status_code=422, detail="total_guards must be >= 1")

    mode_upper = req.source_type.upper()
    if mode_upper not in ("LIVE", "VIDEO", "DEMO"):
        raise HTTPException(status_code=400, detail=f"Invalid source_type: {req.source_type}")

    _stop_and_cleanse_active_run()

    with pipeline_lock:
        current_mode = mode_upper
        if req.total_guards is not None:
            total_facility_guards = max(1, int(req.total_guards))

        if current_mode == "DEMO":
            demo_engine = DemoSimulationEngine(zone_mgr.get_all_zones())
            sess = session_mgr.create_session("DEMO_SYNTHETIC", "DEMO")
            _step_demo_simulation_once()
            return {
                "status": "SUCCESS",
                "mode": "DEMO",
                "session_id": sess.session_id,
                "total_guards": total_facility_guards,
                "message": "Demo simulation activated.",
            }

        success, message = camera_mgr.start(source=req.source, source_type=current_mode)
        if not success:
            raise HTTPException(status_code=400, detail=message)

        audio_analyzer.start()
        sess = session_mgr.create_session(source=req.source, source_type=current_mode)

        init_zones = zone_mgr.get_all_zones()
        init_alloc = guard_allocator.allocate(
            zones=[z.to_dict() for z in init_zones],
            zone_risks={z.id: {"risk_score": 0.0, "risk_level": "SAFE", "people_count": 0, "utilization": 0.0} for z in init_zones},
            total_guards=total_facility_guards,
        )
        latest_state_payload["guard_allocation"] = init_alloc
        ws_mgr.last_state = latest_state_payload

        _ensure_pipeline_worker_started()

        return {
            "status": "SUCCESS",
            "mode": current_mode,
            "source": req.source,
            "session_id": sess.session_id,
            "total_guards": total_facility_guards,
            "guard_allocation": init_alloc,
            "message": f"Camera started successfully: {message}",
        }


@app.post("/api/camera/stop")
def stop_camera():
    global pipeline_running, pipeline_thread, demo_engine

    with pipeline_lock:
        pipeline_running = False
        old_thread = pipeline_thread
        pipeline_thread = None
        demo_engine = None

        camera_mgr.stop()
        audio_analyzer.stop()
        stream_mgr.stop_recording()
        stream_mgr.clear_frame()
        tracker.reset()

        summary = session_mgr.end_current_session()
        if summary:
            try:
                db.record_session(summary)
            except Exception as e:
                logger.warning(f"Failed recording session in DB: {e}")

        latest_state_payload["status"] = "STOPPED"

    if old_thread and old_thread.is_alive() and old_thread is not threading.current_thread():
        old_thread.join(timeout=2.0)

    return {
        "status": "SUCCESS",
        "message": "Monitoring stopped successfully.",
        "session_summary": summary,
    }


@app.post("/api/camera/pause")
def pause_camera():
    camera_mgr.pause()
    latest_state_payload["status"] = "PAUSED"
    return {"status": "SUCCESS", "message": "Stream paused"}


@app.post("/api/camera/resume")
def resume_camera():
    camera_mgr.resume()
    latest_state_payload["status"] = "LIVE"
    return {"status": "SUCCESS", "message": "Stream resumed"}


@app.get("/api/camera/status")
def get_camera_status():
    status = camera_mgr.get_status()
    status["ai_device"] = detector.device
    status["yolo_loaded"] = detector.is_loaded
    return status


@app.get("/api/camera/devices")
def get_camera_devices():
    devices = CameraManager.list_available_cameras(max_tested=4)
    return {"devices": devices}


@app.get("/api/live/metrics")
def get_live_metrics():
    return latest_state_payload


@app.get("/api/live/zones")
def get_live_zones():
    return [z.to_dict() for z in zone_mgr.get_all_zones()]


@app.post("/api/zones")
def save_zone(zone_dict: Dict[str, Any]):
    try:
        z = zone_mgr.upsert_zone(zone_dict)
        return {"status": "SUCCESS", "zone": z.to_dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/zones/{zone_id}")
def delete_zone(zone_id: str):
    res = zone_mgr.delete_zone(zone_id)
    if res:
        alert_mgr.resolve_zone(zone_id)
    return {"status": "SUCCESS" if res else "NOT_FOUND"}


@app.get("/api/live/alerts")
def get_live_alerts():
    return alert_mgr.get_live_alerts(limit=25)


@app.get("/api/live/risk")
def get_live_risk():
    return {
        "overall_risk": latest_state_payload.get("overall_risk", 0.0),
        "risk_level": latest_state_payload.get("risk_level", "SAFE"),
        "zones": latest_state_payload.get("zones", []),
    }


@app.get("/api/live/heatmap")
def get_live_heatmap():
    hm = latest_state_payload.get("heatmap")
    if not hm:
        hm = build_heatmap_payload([], zone_mgr.get_all_zones(), {})
    return {
        **hm,
        "overlay_enabled": bool(stream_mgr.show_heatmap),
    }


@app.post("/api/live/heatmap/overlay")
def toggle_heatmap_overlay(req: HeatmapOverlayRequest):
    stream_mgr.show_heatmap = bool(req.enabled)
    return {
        "status": "SUCCESS",
        "overlay_enabled": stream_mgr.show_heatmap,
    }


@app.get("/api/guards/status")
def get_guards_status():
    ga = _refresh_guard_allocation_in_state()
    return {
        "status": "SUCCESS",
        "guard_allocation": ga,
        "available_guards": ga.get("available_guards", []),
        "active_assignments": ga.get("active_assignments", []),
        "completed_assignments": ga.get("completed_assignments", []),
        "assignments": ga.get("assignments", []),
        "status_counts": ga.get("status_counts", {}),
    }


@app.post("/api/guards/dispatch")
def dispatch_guard_to_zone(req: GuardDispatchRequest):
    zone_obj = zone_mgr.get_zone(req.zone_id)
    zone_name = zone_obj.name if zone_obj else req.zone_id
    zone_state = next(
        (z for z in latest_state_payload.get("zones", []) if z.get("zone_id") == req.zone_id),
        {},
    )
    risk_level = zone_state.get("risk_level", "WARNING")
    risk_score = float(zone_state.get("risk_score", 0.0) or 0.0)
    reason = req.reason or zone_state.get("primary_reason") or f"Dispatched to {zone_name}"

    try:
        asg = guard_allocator.dispatch_guard(
            zone_id=req.zone_id,
            zone_name=zone_name,
            guard_id=req.guard_id,
            risk_level=risk_level,
            risk_score=risk_score,
            reason=reason,
            total_guards=total_facility_guards,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    try:
        db.save_guard_assignment(asg)
    except Exception as e:
        logger.debug(f"Could not persist guard dispatch: {e}")

    ga = _refresh_guard_allocation_in_state()
    return {"status": "SUCCESS", "assignment": asg, "guard_allocation": ga}


@app.post("/api/guards/acknowledge")
def acknowledge_guard_assignment(req: GuardAcknowledgeRequest):
    target = req.assignment_id or req.guard_id or ""
    if not target:
        raise HTTPException(status_code=422, detail="assignment_id or guard_id is required")
    try:
        asg = guard_allocator.acknowledge_assignment(target)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    try:
        db.save_guard_assignment(asg)
    except Exception as e:
        logger.debug(f"Could not persist guard acknowledgement: {e}")

    ga = _refresh_guard_allocation_in_state()
    return {"status": "SUCCESS", "assignment": asg, "guard_allocation": ga}


@app.post("/api/guards/status")
def update_guard_assignment_status(req: GuardStatusUpdateRequest):
    target = req.assignment_id or req.guard_id or ""
    if not target:
        raise HTTPException(status_code=422, detail="assignment_id or guard_id is required")
    try:
        asg = guard_allocator.update_assignment_status(target, req.status)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    try:
        db.save_guard_assignment(asg)
    except Exception as e:
        logger.debug(f"Could not persist guard status update: {e}")

    ga = _refresh_guard_allocation_in_state()
    return {"status": "SUCCESS", "assignment": asg, "guard_allocation": ga}


@app.post("/api/guards/register")
def register_guard_endpoint(req: GuardRegisterRequest):
    try:
        guard = guard_allocator.register_guard(
            name=req.name, guard_id=req.guard_id, status=req.status, admin_id=req.admin_id
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    ga = _refresh_guard_allocation_in_state()
    return {"status": "SUCCESS", "guard": guard, "guard_allocation": ga}


@app.get("/api/guards/list")
def list_guards_endpoint(
    q: Optional[str] = None,
    status: Optional[str] = None,
    zone_id: Optional[str] = None,
):
    ga = _refresh_guard_allocation_in_state()
    roster = list(ga.get("roster", []))
    if q:
        ql = q.strip().lower()
        roster = [
            g for g in roster
            if ql in g.get("guard_id", "").lower() or ql in g.get("guard_name", "").lower()
        ]
    if status and status.upper() != "ALL":
        st_u = status.strip().upper().replace("_", " ")
        roster = [g for g in roster if g.get("status", "").upper() == st_u]
    if zone_id and zone_id.upper() != "ALL":
        roster = [g for g in roster if g.get("assigned_zone") == zone_id]
    return {
        "status": "SUCCESS",
        "guards": roster,
        "guard_status_counts": ga.get("guard_status_counts", {}),
    }


@app.get("/api/guards/available")
def list_available_guards_endpoint():
    ga = _refresh_guard_allocation_in_state()
    return {
        "status": "SUCCESS",
        "available_guards": ga.get("available_guards", []),
        "available_count": ga.get("available_count", 0),
    }


@app.get("/api/guards/allocations")
def get_zone_allocations_endpoint():
    ga = _refresh_guard_allocation_in_state()
    return {
        "status": "SUCCESS",
        "allocations": ga.get("allocations", []),
        "zone_breakdown": ga.get("zone_breakdown", []),
        "deployment_board": ga.get("deployment_board") or _build_live_deployment_board(ga),
        "total_guards": ga.get("total_guards", total_facility_guards),
        "allocated_guards": ga.get("allocated_guards", 0),
        "remaining_guards": ga.get("remaining_guards", ga.get("unallocated_guards", 0)),
    }


def _build_live_deployment_board(ga: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    z_dicts = [z.to_dict() for z in zone_mgr.get_all_zones()]
    z_tel: Dict[str, Any] = {}
    for zp in (latest_state_payload.get("zones") or []):
        zid = zp.get("zone_id") or zp.get("id")
        if zid:
            z_tel[zid] = zp
    if ga:
        for row in (ga.get("allocations") or []):
            zid = row.get("zone_id")
            if zid:
                cur = z_tel.setdefault(zid, {})
                cur.update({k: v for k, v in row.items() if k in ("ideal_required_guards", "required_guards", "risk_level", "risk_score", "people_count", "zone_name")})
    return guard_allocator.get_deployment_board(
        zones=z_dicts, zone_telemetry=z_tel, total_guards=total_facility_guards
    )


@app.get("/api/guards/board")
def get_guard_deployment_board_endpoint():
    ga = _refresh_guard_allocation_in_state()
    board = _build_live_deployment_board(ga)
    return {
        "status": "SUCCESS",
        **board,
        "allocation_history": ga.get("allocation_history", []),
        "guard_alerts": ga.get("guard_alerts", []),
    }


@app.get("/api/guards/alert_notifications")
def get_alert_notifications_endpoint():
    return {
        "status": "SUCCESS",
        "notifications": guard_allocator.get_pending_alert_confirmations(),
    }


@app.post("/api/guards/alert_notifications/deploy_recommended")
def deploy_recommended_alert_endpoint(req: AlertNotificationDeployRecommendedRequest):
    try:
        res = guard_allocator.deploy_recommended_for_alert(req.notification_id, admin_id=req.admin_id)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    ga = _refresh_guard_allocation_in_state()
    return {"status": "SUCCESS", **res, "guard_allocation": ga}


@app.post("/api/guards/alert_notifications/deploy_manual")
def deploy_manual_alert_endpoint(req: AlertNotificationDeployManualRequest):
    try:
        res = guard_allocator.deploy_manual_for_alert(
            notification_id=req.notification_id,
            guard_ids=req.guard_ids,
            admin_id=req.admin_id,
            reason=req.reason,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    ga = _refresh_guard_allocation_in_state()
    return {"status": "SUCCESS", **res, "guard_allocation": ga}


@app.post("/api/guards/alert_notifications/dismiss")
def dismiss_alert_notification_endpoint(req: AlertNotificationDismissRequest):
    try:
        notif = guard_allocator.dismiss_alert_notification(req.notification_id, admin_id=req.admin_id)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    ga = _refresh_guard_allocation_in_state()
    return {"status": "SUCCESS", "notification": notif, "guard_allocation": ga}


@app.get("/api/guards/history")
def get_guard_history_endpoint(limit: int = 150):
    ga = _refresh_guard_allocation_in_state()
    hist = list(ga.get("allocation_history", []))[-max(1, int(limit or 150)):]
    return {"status": "SUCCESS", "history": hist}


@app.get("/api/guards/pending")
def get_pending_reallocations_endpoint():
    ga = _refresh_guard_allocation_in_state()
    return {
        "status": "SUCCESS",
        "pending_reallocations": ga.get("pending_reallocations", []),
        "emergency_requests": ga.get("emergency_requests", []),
        "stability_config": ga.get("stability_config", {}),
    }


@app.get("/api/guards/alerts")
def get_guard_alerts_endpoint():
    ga = _refresh_guard_allocation_in_state()
    return {"status": "SUCCESS", "alerts": ga.get("guard_alerts", [])}


@app.get("/api/guards/deployment_config")
def get_deployment_config_endpoint():
    cfg = guard_allocator.get_deployment_config()
    return {"status": "SUCCESS", **cfg}


@app.post("/api/guards/deployment_config")
def set_deployment_config_endpoint(req: DeploymentConfigRequest):
    global total_facility_guards
    try:
        cfg = guard_allocator.configure_deployment(
            approved_guards=req.approved_guards,
            video_source=req.video_source,
            session_id=req.session_id,
            admin_id=req.admin_id,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    total_facility_guards = int(cfg["approved_guards"])
    ga = _refresh_guard_allocation_in_state()
    return {"status": "SUCCESS", **cfg, "guard_allocation": ga}


@app.post("/api/guards/approve_additional")
def approve_additional_deployment_endpoint(req: ApproveAdditionalDeploymentRequest):
    global total_facility_guards
    try:
        cfg = guard_allocator.approve_additional_deployment(
            additional_count=req.additional_count,
            new_approved_guards=req.new_approved_guards,
            admin_id=req.admin_id,
            reason=req.reason,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    new_budget = int(cfg["approved_guards"])
    total_facility_guards = new_budget

    # Immediately re-allocate if a video analysis result or zone state exists
    with video_analysis_lock:
        res = video_analysis_job.get("result")
        if res and (res.get("zone_telemetry") or res.get("zones")):
            z_list = res.get("zones") or zone_mgr.get_all_zones()
            z_dicts = [z if isinstance(z, dict) else z.to_dict() for z in z_list]
            tel_list = res.get("zone_telemetry") or []
            z_risks = {
                (t.get("zone_id") or t.get("id")): t
                for t in tel_list
                if isinstance(t, dict) and (t.get("zone_id") or t.get("id"))
            }
            ga = guard_allocator.allocate(zones=z_dicts, zone_risks=z_risks, total_guards=new_budget, is_initial=True)
            res["guard_allocation"] = ga
            latest_state_payload["guard_allocation"] = ga
            ws_mgr.last_state = latest_state_payload
        else:
            ga = _refresh_guard_allocation_in_state()

    return {"status": "SUCCESS", **cfg, "guard_allocation": ga}


@app.post("/api/guards/manual_assign")
def manual_assign_guards_endpoint(req: GuardManualAssignRequest):
    zone_obj = zone_mgr.get_zone(req.zone_id)
    zone_name = zone_obj.name if zone_obj else req.zone_id
    zone_state = next(
        (z for z in latest_state_payload.get("zones", []) if z.get("zone_id") == req.zone_id),
        {},
    )
    try:
        res = guard_allocator.manual_assign_guards(
            zone_id=req.zone_id,
            guard_ids=req.guard_ids,
            reason=req.reason,
            admin_id=req.admin_id,
            zone_name=zone_name,
            risk_level=zone_state.get("risk_level", "WARNING"),
            risk_score=float(zone_state.get("risk_score", 0.0) or 0.0),
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    ga = _refresh_guard_allocation_in_state()
    return {**res, "guard_allocation": ga}


@app.post("/api/guards/transfer")
def transfer_guard_endpoint(req: GuardTransferRequest):
    zone_obj = zone_mgr.get_zone(req.to_zone_id)
    to_zone_name = zone_obj.name if zone_obj else req.to_zone_id
    zone_state = next(
        (z for z in latest_state_payload.get("zones", []) if z.get("zone_id") == req.to_zone_id),
        {},
    )
    try:
        asg = guard_allocator.transfer_guard(
            guard_id=req.guard_id,
            to_zone_id=req.to_zone_id,
            reason=req.reason,
            admin_id=req.admin_id,
            to_zone_name=to_zone_name,
            to_risk_level=zone_state.get("risk_level", "SAFE"),
            to_risk_score=float(zone_state.get("risk_score", 0.0) or 0.0),
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    ga = _refresh_guard_allocation_in_state()
    return {"status": "SUCCESS", "assignment": asg, "guard_allocation": ga}


@app.post("/api/guards/release")
def release_guard_endpoint(req: GuardReleaseRequest):
    try:
        asg = guard_allocator.release_guard(
            guard_id=req.guard_id,
            reason=req.reason,
            admin_id=req.admin_id,
            force=req.force,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    ga = _refresh_guard_allocation_in_state()
    return {"status": "SUCCESS", "assignment": asg, "guard_allocation": ga}


@app.post("/api/guards/unit_status")
def set_guard_unit_status_endpoint(req: GuardUnitStatusRequest):
    try:
        guard = guard_allocator.set_guard_status(
            guard_id=req.guard_id,
            new_status=req.status,
            reason=req.reason,
            admin_id=req.admin_id,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    ga = _refresh_guard_allocation_in_state()
    return {"status": "SUCCESS", "guard": guard, "guard_allocation": ga}


@app.post("/api/guards/emergency_review")
def emergency_review_endpoint(req: EmergencyReviewRequest):
    try:
        res = guard_allocator.resolve_emergency_escalation(
            request_id=req.request_id,
            approve=req.approve,
            admin_id=req.admin_id,
            reassign_guard_ids=req.reassign_guard_ids,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    ga = _refresh_guard_allocation_in_state()
    return {"status": "SUCCESS", "request": res, "guard_allocation": ga}


@app.get("/api/guards/{guard_id}")
def get_guard_details_endpoint(guard_id: str):
    details = guard_allocator.get_guard_details(guard_id)
    if details is None:
        raise HTTPException(status_code=404, detail=f"Guard '{guard_id}' not found")
    return {"status": "SUCCESS", "guard": details}


@app.get("/api/live/timeline")
def get_live_timeline():
    sess = session_mgr.get_current_session()
    records = sess.timeline_records if sess else []
    return {"timeline": records}


@app.get("/api/session/report")
def get_session_report():
    sess = session_mgr.get_current_session()
    if sess:
        return sess.get_summary()
    return {"message": "No active session."}


@app.get("/api/export/csv")
def export_csv():
    csv_data = session_mgr.export_csv()
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=crowdnex_session_data.csv"},
    )


@app.get("/api/export/json")
def export_json():
    sess = session_mgr.get_current_session()
    data = sess.get_summary() if sess else {}
    return JSONResponse(content=data)


@app.post("/api/settings")
def update_settings(req: SettingsRequest):
    global total_facility_guards
    updates: Dict[str, Any] = {}

    if req.total_guards is not None:
        if int(req.total_guards) < 1:
            raise HTTPException(status_code=422, detail="total_guards must be >= 1")
        total_facility_guards = int(req.total_guards)
        guard_allocator._budget = total_facility_guards
        if guard_allocator._approved_limit is not None:
            guard_allocator._approved_limit = total_facility_guards
        updates.setdefault("facility", {})["total_guards"] = total_facility_guards
        _refresh_guard_allocation_in_state()

    if req.confidence is not None:
        conf_val = float(req.confidence)
        if math.isnan(conf_val) or math.isinf(conf_val) or not (0.05 <= conf_val <= 0.95):
            raise HTTPException(status_code=422, detail="confidence must be between 0.05 and 0.95")
        detector.set_confidence(conf_val)
        updates.setdefault("video", {})["confidence_threshold"] = detector.confidence

    if req.weights is not None:
        if not isinstance(req.weights, dict) or not req.weights:
            raise HTTPException(status_code=422, detail="weights must be a non-empty mapping")
        for k, v in req.weights.items():
            fv = float(v)
            if math.isnan(fv) or math.isinf(fv) or fv < 0.0:
                raise HTTPException(status_code=422, detail=f"Invalid weight for '{k}': {v}")
        if sum(float(v) for v in req.weights.values()) <= 0.0:
            raise HTTPException(status_code=422, detail="Sum of weights must be > 0")
        risk_engine.update_weights(req.weights)
        video_analyzer.risk_engine.update_weights(req.weights)
        updates["weights"] = normalize_weights(dict(risk_engine.weights))

    if req.thresholds is not None:
        if not isinstance(req.thresholds, dict) or not req.thresholds:
            raise HTTPException(status_code=422, detail="thresholds must be a non-empty mapping")
        clean_thresh: Dict[str, float] = {}
        for k, v in req.thresholds.items():
            fv = float(v)
            if math.isnan(fv) or math.isinf(fv) or fv <= 0.0 or fv > 100.0:
                raise HTTPException(status_code=422, detail=f"Invalid threshold '{k}': {v}")
            clean_thresh[k] = fv
        risk_engine.update_thresholds(clean_thresh)
        video_analyzer.risk_engine.update_thresholds(clean_thresh)
        updates["risk"] = {
            "safe_threshold": risk_engine.thresholds["safe"],
            "warning_threshold": risk_engine.thresholds["warning"],
            "high_risk_threshold": risk_engine.thresholds["high_risk"],
            "critical_threshold": 100,
        }

    if updates:
        save_settings(updates)

    return {
        "status": "SUCCESS",
        "message": "Settings updated successfully.",
        "confidence": detector.confidence,
        "total_guards": total_facility_guards,
        "weights": risk_engine.weights,
        "thresholds": risk_engine.thresholds,
    }


@app.get("/api/settings")
def get_settings():
    return {
        "confidence": detector.confidence,
        "total_guards": total_facility_guards,
        "weights": risk_engine.weights,
        "thresholds": risk_engine.thresholds,
        "device": detector.device,
    }


# -------------------------------------------------------------
# REAL-TIME VIDEO STREAM (ASYNC MJPEG)
# -------------------------------------------------------------

def _get_standby_jpeg() -> bytes:
    global _standby_jpeg_cache
    if _standby_jpeg_cache is None:
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            placeholder,
            "CROWDNEX STANDBY - CAMERA OFFLINE",
            (60, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (100, 116, 139),
            2,
        )
        ret, buf = cv2.imencode(".jpg", placeholder)
        _standby_jpeg_cache = buf.tobytes() if ret else b""
    return _standby_jpeg_cache


async def generate_mjpeg_stream(request: Request):
    """Async generator yielding boundary-separated JPEG frames without leaking worker threads."""
    try:
        while not _shutdown_flag.is_set():
            if await request.is_disconnected():
                break

            frame_bytes = stream_mgr.get_latest_jpeg()
            is_standby = frame_bytes is None
            if is_standby:
                frame_bytes = _get_standby_jpeg()

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
            await asyncio.sleep(0.15 if is_standby else 0.033)
    except asyncio.CancelledError:
        pass


@app.get("/api/video/feed")
async def video_feed(request: Request):
    return StreamingResponse(
        generate_mjpeg_stream(request),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# -------------------------------------------------------------
# WEBSOCKET REAL-TIME STREAM (/ws/live)
# -------------------------------------------------------------

@app.websocket("/ws/live")
async def websocket_live_endpoint(websocket: WebSocket):
    """
    Registers client with LiveSocketManager and awaits disconnect.
    Requires a valid authenticated session cookie.
    """
    sid = websocket.cookies.get(SESSION_COOKIE_NAME)
    if not auth_service.validate_session(sid):
        await websocket.close(code=1008)
        return
    _ensure_broadcaster_task()
    ws_mgr.last_state = latest_state_payload
    await ws_mgr.connect(websocket)
    try:
        while not _shutdown_flag.is_set():
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.debug(f"WebSocket session ended: {e}")
    finally:
        ws_mgr.disconnect(websocket)


# -------------------------------------------------------------
# STATIC FRONTEND SERVING
# -------------------------------------------------------------

frontend_dir = project_path("frontend")
os.makedirs(frontend_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


class LoginRequest(BaseModel):
    identifier: str
    password: str
    remember_me: bool = False


@app.get("/login")
def serve_login_page(request: Request):
    sid = request.cookies.get(SESSION_COOKIE_NAME)
    if auth_service.validate_session(sid):
        return RedirectResponse(url="/", status_code=302)
    login_file = os.path.join(frontend_dir, "login.html")
    if os.path.exists(login_file):
        return FileResponse(login_file)
    return JSONResponse(status_code=404, content={"detail": "Login page not found."})


@app.post("/api/auth/login")
def auth_login(req: LoginRequest, request: Request):
    client_ip = request.client.host if request.client else "unknown"
    ua = request.headers.get("user-agent", "")
    try:
        sess = auth_service.authenticate_and_create_session(
            identifier=req.identifier,
            password=req.password,
            remember_me=req.remember_me,
            ip_address=client_ip,
            user_agent=ua,
        )
    except RateLimitError as rle:
        return JSONResponse(
            status_code=429,
            content={"detail": str(rle), "retry_after": rle.retry_after},
            headers={"Retry-After": str(rle.retry_after)},
        )
    except AuthError as ae:
        raise HTTPException(status_code=401, detail=str(ae))

    is_https = request.url.scheme == "https"
    cookie_max_age = int(sess["ttl"]) if sess["remember_me"] else None
    resp = JSONResponse(
        content={
            "status": "SUCCESS",
            "user": sess["user"],
            "remember_me": sess["remember_me"],
            "redirect": "/",
        }
    )
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=sess["session_id"],
        httponly=True,
        samesite="lax",
        secure=is_https,
        max_age=cookie_max_age,
        path="/",
    )
    resp.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=sess["csrf_token"],
        httponly=False,
        samesite="lax",
        secure=is_https,
        max_age=cookie_max_age,
        path="/",
    )
    return resp


@app.post("/api/auth/logout")
def auth_logout(request: Request):
    sid = request.cookies.get(SESSION_COOKIE_NAME)
    if sid:
        auth_service.revoke_session(sid)
    resp = JSONResponse(content={"status": "SUCCESS", "redirect": "/login"})
    resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    resp.delete_cookie(key=CSRF_COOKIE_NAME, path="/")
    return resp


@app.get("/api/auth/me")
def auth_me(request: Request):
    sid = request.cookies.get(SESSION_COOKIE_NAME)
    sess = auth_service.validate_session(sid)
    if not sess:
        return {"authenticated": False, "user": None}
    return {"authenticated": True, "user": sess["user"], "remember_me": sess["remember_me"]}


@app.get("/")
def serve_index():
    index_file = os.path.join(frontend_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "CrowdNex Real-Time API Online. Frontend index.html not yet generated."}


if __name__ == "__main__":
    import uvicorn
    logger.info("Starting CrowdNex Control Center on http://127.0.0.1:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
