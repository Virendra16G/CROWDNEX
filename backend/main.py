import os
import sys
import time
import asyncio
import threading
import shutil
from typing import Dict, Any, Optional, List
import cv2
import numpy as np

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request, UploadFile, File
from fastapi.responses import StreamingResponse, Response, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.camera.camera_manager import CameraManager
from backend.detection.yolo_detector import YOLOPersonDetector
from backend.tracking.tracker import RealtimeTracker
from backend.zones.zone_manager import ZoneManager
from backend.zones.zone_discoverer import ZoneDiscoverer
from backend.analytics.density import compute_zone_density_metrics, compute_density_rate_of_change
from backend.analytics.movement import compute_movement_vectors
from backend.analytics.counterflow import compute_zone_counterflow
from backend.analytics.abnormal import detect_realtime_abnormal_movement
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

# Initialize Core Services
app = FastAPI(title="CrowdNex Real-Time Core API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = LiveDatabase()
camera_mgr = CameraManager(max_queue_size=2)
detector = YOLOPersonDetector(model_name="yolov8n.pt", confidence=0.40)
tracker = RealtimeTracker()
zone_mgr = ZoneManager()
zone_discoverer = ZoneDiscoverer(detector=detector)
audio_analyzer = RealtimeAudioAnalyzer()
risk_engine = RealtimeRiskEngine()
alert_mgr = RealtimeAlertManager()
rec_engine = RealtimeRecommendationEngine()
guard_allocator = RealtimeGuardAllocator()
session_mgr = SessionManager()
stream_mgr = StreamManager()
ws_mgr = LiveSocketManager()
video_analyzer = VideoAnalyzer(detector=detector)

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
video_analysis_lock = threading.Lock()
video_analysis_thread: Optional[threading.Thread] = None

# Pipeline execution controls
pipeline_running = False
pipeline_thread: Optional[threading.Thread] = None
pipeline_lock = threading.Lock()
current_mode = "LIVE"  # "LIVE", "VIDEO", "DEMO"
total_facility_guards = 20

# Rolling density histories for rate-of-change calculation: {zone_id: [(timestamp, count)]}
zone_count_histories: Dict[str, List] = {}

# Demo Simulation Engine instance for DEMO mode
demo_engine: Optional[DemoSimulationEngine] = None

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
        "total_available_guards": 20,
        "total_guards": 20,
        "allocated_guards": 0,
        "assigned_guards": 0,
        "unallocated_guards": 20,
        "unassigned_guards": 20,
        "reallocation_reason": "Monitoring standby. Set available guards to begin.",
        "allocations": []
    },
    "fps": {"camera": 0.0, "processing": 0.0, "latency_ms": 0.0},
    "audio": {"available": False, "status": "AUDIO: UNAVAILABLE", "audio_level": 0.0, "decibels": 0.0, "score": 0.0},
    "device": detector.device
}


def background_ai_pipeline():
    """
    Dedicated AI Processing Worker Thread.
    Decoupled from camera capture thread.
    Processes frames -> runs YOLO -> updates tracker -> computes zones & risk -> encodes video -> broadcasts WebSocket.
    """
    global pipeline_running, latest_state_payload

    logger.info("AI Processing Worker Thread started.")
    last_process_time = time.time()
    proc_fps_counter = 0
    proc_fps_timer = time.time()
    current_processing_fps = 0.0

    while pipeline_running:
        start_loop = time.time()

        if current_mode == "DEMO":
            # DEMO SIMULATION MODE: isolated synthetic state
            time.sleep(0.5)
            continue

        # LIVE CAMERA or VIDEO FILE MODE
        frame_item = camera_mgr.get_latest_frame()
        if frame_item is None:
            time.sleep(0.01)
            continue

        raw_frame, capture_timestamp = frame_item
        ai_start_time = time.time()

        # 1. Real-time YOLOv8 Person Detection
        detections = detector.detect(raw_frame)

        # 2. Real-time ByteTrack / Multi-Object Tracking
        tracked_people = tracker.update(detections, timestamp=ai_start_time)

        # 3. Spatial Zone Assignment
        zones = zone_mgr.get_all_zones()
        zone_tracks_map: Dict[str, List] = {z.id: [] for z in zones}

        for person in tracked_people:
            zid = zone_mgr.assign_point_to_zone(person.current_position[0], person.current_position[1])
            person.zone_id = zid
            if zid and zid in zone_tracks_map:
                zone_tracks_map[zid].append(person)

        # 4. Multimodal Real-Time Analytics & Risk Calculation per Zone
        zone_eval_results = []
        zone_eval_map = {}
        now = time.time()
        audio_metrics = audio_analyzer.get_metrics()
        aud_score = audio_metrics.get("score", 0.0)

        for z in zones:
            z_tracks = zone_tracks_map[z.id]
            p_cnt = len(z_tracks)

            # Update count history for rate of change
            if z.id not in zone_count_histories:
                zone_count_histories[z.id] = []
            hist = zone_count_histories[z.id]
            hist.append((now, p_cnt))
            # Keep history within last 10 seconds
            zone_count_histories[z.id] = [h for h in hist if now - h[0] <= 10.0]

            # Analytics
            den_metrics = compute_zone_density_metrics(p_cnt, z.capacity, z.area)
            den_rate = compute_density_rate_of_change(zone_count_histories[z.id])
            mov_metrics = compute_movement_vectors(z_tracks)
            cf_metrics = compute_zone_counterflow(z_tracks, z.expected_direction)
            ab_metrics = detect_realtime_abnormal_movement(z_tracks)

            # Risk Evaluation
            r_eval = risk_engine.evaluate_zone_risk(
                zone_id=z.id,
                density_score=den_metrics["density_score"],
                density_rate=den_rate,
                movement_score=min(100.0, mov_metrics["average_speed"]),
                counterflow_score=cf_metrics["score"],
                abnormal_score=ab_metrics["abnormal_score"],
                audio_score=aud_score
            )

            # Alert evaluation with debouncing
            alert_mgr.evaluate_telemetry(
                zone_id=z.id,
                risk_level=r_eval["risk_level"],
                risk_score=r_eval["risk_score"],
                utilization=den_metrics["utilization_pct"],
                counterflow_data=cf_metrics,
                abnormal_data=ab_metrics,
                primary_reason=r_eval["primary_reason"]
            )

            zone_payload = {
                "zone_id": z.id,
                "zone_name": z.name,
                "capacity": z.capacity,
                "people_count": p_cnt,
                "utilization": den_metrics["utilization_pct"],
                "density_ppm2": den_metrics["density_ppm2"],
                "density_score": den_metrics["density_score"],
                "movement_score": round(min(100.0, mov_metrics["average_speed"]), 1),
                "counterflow_score": cf_metrics["score"],
                "counterflow_ratio": cf_metrics["counterflow_ratio"],
                "counterflow_detected": cf_metrics["counterflow_detected"],
                "abnormal_movement_score": ab_metrics["abnormal_score"],
                "abnormal_detected": ab_metrics["is_abnormal"],
                "audio_score": aud_score,
                "risk_score": r_eval["risk_score"],
                "risk_level": r_eval["risk_level"],
                "primary_reason": r_eval["primary_reason"],
                "expected_direction": z.expected_direction,
                "polygon": z.polygon
            }
            zone_eval_results.append(zone_payload)
            zone_eval_map[z.id] = zone_payload

        # Facility Aggregate Risk
        facility_risk = risk_engine.evaluate_overall_facility_risk(zone_eval_results)
        total_people = len(tracked_people)

        # Dynamic Recommendations & Stable Action Tracking (Live Camera debouncing)
        recommendations = rec_engine.generate_recommendations(zone_eval_results)
        stable_action = rec_engine.live_tracker.update(zone_eval_results, facility_risk)
        categorized_actions = rec_engine.generate_categorized_recommendations(zone_eval_results, facility_risk)
        action_change_history = rec_engine.get_action_change_history()

        # Guard Allocations
        guard_alloc_data = guard_allocator.allocate(
            zones=[z.to_dict() for z in zones],
            zone_risks=zone_eval_map,
            total_guards=total_facility_guards
        )

        # Live Alerts Queue
        live_alerts = alert_mgr.get_live_alerts()

        # Update Session Metrics (with persistent track IDs for unique count)
        active_session = session_mgr.get_current_session()
        session_id = active_session.session_id if active_session else "STANDBY"
        track_ids = [p.track_id for p in tracked_people]
        if active_session:
            active_session.update_metrics(
                current_people=total_people,
                overall_risk=facility_risk["overall_risk"],
                zone_data=zone_eval_results,
                alerts=live_alerts,
                tracked_ids=track_ids
            )

        # AI Processing Latency & FPS
        ai_elapsed = time.time() - ai_start_time
        total_latency_ms = (time.time() - capture_timestamp) * 1000.0

        proc_fps_counter += 1
        if time.time() - proc_fps_timer >= 1.0:
            current_processing_fps = round(proc_fps_counter / (time.time() - proc_fps_timer), 1)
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
            device=detector.device
        )

        # 6. Construct Telemetry State Payload
        latest_state_payload = {
            "status": "LIVE" if camera_mgr.is_running and not camera_mgr.is_paused else ("PAUSED" if camera_mgr.is_paused else "STOPPED"),
            "mode": mode_str,
            "source": camera_mgr.source_target,
            "session_id": session_id,
            "total_people": total_people,
            "current_people": total_people,
            "peak_people": active_session.peak_people if active_session else total_people,
            "average_people": active_session.avg_people if active_session else float(total_people),
            "unique_people": active_session.unique_people if active_session else total_people,
            "min_people": active_session.min_people if (active_session and active_session.min_people is not None) else total_people,
            "active_zones": len(zones),
            "high_risk_zones": facility_risk.get("high_count", 0),
            "critical_zones": facility_risk.get("critical_count", 0),
            "active_alerts_count": len(live_alerts),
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
                "latency_ms": round(total_latency_ms, 1)
            },
            "audio": audio_metrics,
            "device": detector.device,
            "timestamp": datetime_now_iso()
        }

    logger.info("AI Processing Worker Thread terminated.")


def datetime_now_iso():
    import datetime
    return datetime.datetime.now().isoformat()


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

@app.post("/api/video/analyze")
def analyze_video(req: VideoAnalyzeRequest):
    """
    Pre-monitoring dynamic zone discovery:
    1. Reads sample frames from video file or camera
    2. Counts total visible people using YOLOv8
    3. Identifies natural crowd clusters using spatial clustering
    4. Automatically generates dynamic zones with scene-contextual semantic names
    5. Calculates realistic zone capacities
    6. Returns suggested zones and snapshot with zone boundary overlays
    """
    logger.info(f"Received video analysis request for: {req.source} ({req.source_type})")
    try:
        result = zone_discoverer.analyze_source(
            source=req.source,
            source_type=req.source_type.upper(),
            sample_count=req.sample_count
        )
        return result
    except Exception as e:
        logger.error(f"Video analysis exception: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/video/upload")
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a video file to data/uploads/ for dynamic analysis and monitoring.
    """
    try:
        upload_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "uploads"))
        os.makedirs(upload_dir, exist_ok=True)
        safe_filename = file.filename.replace(" ", "_")
        dest_path = os.path.join(upload_dir, safe_filename)

        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logger.info(f"Video uploaded successfully to {dest_path}")
        return {
            "status": "SUCCESS",
            "file_path": dest_path,
            "file_name": safe_filename,
            "message": "Video uploaded successfully."
        }
    except Exception as e:
        logger.error(f"Failed to upload video: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {e}")


class VideoMetadataRequest(BaseModel):
    source: str

class CompleteVideoAnalyzeRequest(BaseModel):
    source: str
    total_guards: int = 12
    sample_fps: float = 3.0

class VideoAllocateGuardsRequest(BaseModel):
    total_guards: int

@app.post("/api/video/metadata")
def get_video_metadata_endpoint(req: VideoMetadataRequest):
    """Returns video duration, resolution, fps, file size, and total frames."""
    try:
        meta = video_analyzer.get_video_metadata(req.source)
        return meta
    except Exception as e:
        logger.error(f"Error fetching video metadata: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/video/analyze_complete")
def start_complete_video_analysis(req: CompleteVideoAnalyzeRequest):
    """
    Executes end-to-end multi-stage video analysis from 0% to 100%.
    Runs asynchronously in a background worker thread. Progress can be polled via /api/video/analysis_status.
    """
    global video_analysis_thread

    with video_analysis_lock:
        if video_analysis_job["status"] == "PROCESSING":
            return {
                "status": "ALREADY_RUNNING",
                "message": "A complete video analysis is already in progress.",
                "progress_pct": video_analysis_job.get("progress_pct", 0)
            }

        video_analysis_job.update({
            "status": "PROCESSING",
            "progress_pct": 0,
            "frames_analyzed": 0,
            "total_frames": 0,
            "current_stage": "PERSON DETECTION",
            "stage_detail": "Starting end-to-end video analysis...",
            "result": None,
            "error": None
        })

    def run_complete_analysis():
        def on_progress(p_dict):
            with video_analysis_lock:
                video_analysis_job.update(p_dict)

        try:
            res = video_analyzer.analyze_complete_video(
                video_path=req.source,
                total_guards=req.total_guards,
                sample_fps=req.sample_fps,
                progress_callback=on_progress
            )
            with video_analysis_lock:
                video_analysis_job["status"] = "COMPLETED"
                video_analysis_job["progress_pct"] = 100
                video_analysis_job["current_stage"] = "FINALIZED"
                video_analysis_job["stage_detail"] = "100% Complete. Final decisions frozen."
                video_analysis_job["result"] = res
        except Exception as ex:
            logger.error(f"Complete video analysis failed: {ex}")
            with video_analysis_lock:
                video_analysis_job["status"] = "ERROR"
                video_analysis_job["error"] = str(ex)
                video_analysis_job["stage_detail"] = f"Failed: {ex}"

    video_analysis_thread = threading.Thread(target=run_complete_analysis, name="CompleteVideoWorker", daemon=True)
    video_analysis_thread.start()

    return {
        "status": "STARTED",
        "message": "Complete video analysis initialized. Polling available on /api/video/analysis_status."
    }

@app.get("/api/video/analysis_status")
def get_video_analysis_status():
    with video_analysis_lock:
        return dict(video_analysis_job)

@app.post("/api/video/allocate_guards")
def reallocate_video_guards(req: VideoAllocateGuardsRequest):
    with video_analysis_lock:
        if not video_analysis_job.get("result"):
            raise HTTPException(status_code=400, detail="No completed video analysis available to reallocate guards for.")
        res = video_analysis_job["result"]
        zones = res.get("zones", [])
        for z in zones:
            if "id" not in z and "zone_id" in z:
                z["id"] = z["zone_id"]
            if "zone_id" not in z and "id" in z:
                z["zone_id"] = z["id"]
        zone_risks = {z.get("id", z.get("zone_id")): z for z in zones}
        new_alloc = guard_allocator.allocate(zones, zone_risks, total_guards=max(1, req.total_guards))
        res["guard_allocation"] = new_alloc
        return {"status": "SUCCESS", "guard_allocation": new_alloc}

@app.get("/api/live/action_history")
def get_action_history():
    return {
        "action_change_history": rec_engine.get_action_change_history(),
        "stable_action": rec_engine.live_tracker.get_stable_action()
    }

@app.get("/api/live/alerts_filtered")
def get_filtered_alerts(severity: Optional[str] = None):
    summary = alert_mgr.get_final_alert_summary()
    events_list = summary.get("incidents", summary.get("events", []))
    if severity and severity.upper() != "ALL":
        events_list = [
            inc for inc in events_list
            if inc.get("severity", "").upper() == severity.upper()
        ]
    summary["incidents"] = events_list
    summary["events"] = events_list
    return summary


@app.post("/api/session/start_configured")
def start_configured_session(req: SessionStartConfiguredRequest):
    """
    Starts a new monitoring session with Admin-confirmed parameters:
    1. Complete cleanse of any previous session, tracking, alerts, and rolling histories
    2. Sets confirmed dynamic zones in ZoneManager
    3. Sets Admin's available guard budget (strictly locked)
    4. Starts camera capture & AI processing worker
    """
    global pipeline_running, pipeline_thread, current_mode, total_facility_guards, zone_count_histories

    with pipeline_lock:
        current_mode = req.source_type.upper()

        # 1. Total Session Reset (no data leakage from prior video/session)
        camera_mgr.stop()
        audio_analyzer.stop()
        stream_mgr.stop_recording()
        tracker.reset()
        alert_mgr.reset()
        zone_count_histories.clear()
        guard_allocator.previous_allocations.clear()
        guard_allocator.reallocation_reason = "Initial guard deployment active."

        prev_summary = session_mgr.end_current_session()
        if prev_summary:
            db.record_session(prev_summary)

        # 2. Set Admin's Guard Budget
        total_facility_guards = max(1, req.total_guards)

        # 3. Set Confirmed Dynamic Zones
        if req.zones and len(req.zones) > 0:
            zone_mgr.set_zones(req.zones)

        # 4. Handle DEMO mode
        if current_mode == "DEMO":
            global demo_engine
            demo_engine = DemoSimulationEngine(zone_mgr.get_all_zones())
            sess = session_mgr.create_session("DEMO_SYNTHETIC", "DEMO")
            return {
                "status": "SUCCESS",
                "mode": "DEMO",
                "session_id": sess.session_id,
                "total_guards": total_facility_guards,
                "zones": [z.to_dict() for z in zone_mgr.get_all_zones()],
                "message": "Configured demo session started."
            }

        # 5. Start Real Video/Camera Source
        success, message = camera_mgr.start(source=req.source, source_type=current_mode)
        if not success:
            raise HTTPException(status_code=400, detail=message)

        # 6. Start Audio & New Session
        audio_analyzer.start()
        sess = session_mgr.create_session(source=req.source, source_type=current_mode)

        # 7. Launch AI Processing Thread
        if not pipeline_running:
            pipeline_running = True
            pipeline_thread = threading.Thread(target=background_ai_pipeline, name="AIProcessingWorker", daemon=True)
            pipeline_thread.start()

        return {
            "status": "SUCCESS",
            "mode": current_mode,
            "source": req.source,
            "session_id": sess.session_id,
            "total_guards": total_facility_guards,
            "active_zones": [z.to_dict() for z in zone_mgr.get_all_zones()],
            "message": f"Real-time monitoring active. Guard pool: {total_facility_guards}. Active sectors: {len(zone_mgr.get_all_zones())}."
        }

@app.post("/api/camera/start")
def start_camera(req: CameraStartRequest):
    global pipeline_running, pipeline_thread, current_mode, total_facility_guards

    with pipeline_lock:
        current_mode = req.source_type.upper()
        if req.total_guards is not None:
            total_facility_guards = max(1, req.total_guards)

        if current_mode == "DEMO":
            # Initialize Demo engine
            global demo_engine
            demo_engine = DemoSimulationEngine(zone_mgr.get_all_zones())
            camera_mgr.stop()
            sess = session_mgr.create_session("DEMO_SYNTHETIC", "DEMO")
            return {"status": "SUCCESS", "mode": "DEMO", "message": "Demo simulation activated."}

        # Cleanse previous session alerts & tracker
        tracker.reset()
        alert_mgr.reset()
        zone_count_histories.clear()

        # LIVE or VIDEO FILE MODE
        success, message = camera_mgr.start(source=req.source, source_type=current_mode)
        if not success:
            raise HTTPException(status_code=400, detail=message)

        # Start audio & session
        audio_analyzer.start()
        sess = session_mgr.create_session(source=req.source, source_type=current_mode)

        # Launch AI processing thread if not active
        if not pipeline_running:
            pipeline_running = True
            pipeline_thread = threading.Thread(target=background_ai_pipeline, name="AIProcessingWorker", daemon=True)
            pipeline_thread.start()

        return {
            "status": "SUCCESS",
            "mode": current_mode,
            "source": req.source,
            "session_id": sess.session_id,
            "total_guards": total_facility_guards,
            "message": f"Camera started successfully: {message}"
        }

@app.post("/api/camera/stop")
def stop_camera():
    global pipeline_running

    with pipeline_lock:
        camera_mgr.stop()
        audio_analyzer.stop()
        stream_mgr.stop_recording()
        tracker.reset()
        
        # End session
        summary = session_mgr.end_current_session()
        if summary:
            db.record_session(summary)

        # Update status
        latest_state_payload["status"] = "STOPPED"

    return {"status": "SUCCESS", "message": "Monitoring stopped successfully.", "session_summary": summary}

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
    z = zone_mgr.upsert_zone(zone_dict)
    return {"status": "SUCCESS", "zone": z.to_dict()}

@app.delete("/api/zones/{zone_id}")
def delete_zone(zone_id: str):
    res = zone_mgr.delete_zone(zone_id)
    return {"status": "SUCCESS" if res else "NOT_FOUND"}

@app.get("/api/live/alerts")
def get_live_alerts():
    return alert_mgr.get_live_alerts(limit=25)

@app.get("/api/live/risk")
def get_live_risk():
    return {
        "overall_risk": latest_state_payload.get("overall_risk", 0.0),
        "risk_level": latest_state_payload.get("risk_level", "SAFE"),
        "zones": latest_state_payload.get("zones", [])
    }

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
        headers={"Content-Disposition": "attachment; filename=crowdnex_session_data.csv"}
    )

@app.get("/api/export/json")
def export_json():
    sess = session_mgr.get_current_session()
    data = sess.get_summary() if sess else {}
    return JSONResponse(content=data)

class SettingsRequest(BaseModel):
    confidence: Optional[float] = None
    total_guards: Optional[int] = None
    weights: Optional[Dict[str, float]] = None
    thresholds: Optional[Dict[str, float]] = None

@app.post("/api/settings")
def update_settings(req: SettingsRequest):
    global total_facility_guards
    if req.confidence is not None:
        detector.set_confidence(req.confidence)
    if req.total_guards is not None:
        total_facility_guards = req.total_guards
    if req.weights is not None:
        risk_engine.update_weights(req.weights)
    if req.thresholds is not None:
        risk_engine.update_thresholds(req.thresholds)
    return {"status": "SUCCESS", "message": "Settings updated successfully."}

@app.get("/api/settings")
def get_settings():
    return {
        "confidence": detector.confidence,
        "total_guards": total_facility_guards,
        "weights": risk_engine.weights,
        "thresholds": risk_engine.thresholds,
        "device": detector.device
    }


# -------------------------------------------------------------
# REAL-TIME VIDEO STREAM (MJPEG)
# -------------------------------------------------------------

def generate_mjpeg_stream():
    """Generator yielding boundary-separated JPEG frames."""
    while True:
        frame_bytes = stream_mgr.get_latest_jpeg()
        if frame_bytes is None:
            # Send placeholder standby canvas if stream not yet active
            placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(placeholder, "CROWDNEX STANDBY - CAMERA OFFLINE", (60, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 116, 139), 2)
            ret, buf = cv2.imencode('.jpg', placeholder)
            frame_bytes = buf.tobytes() if ret else b""
            time.sleep(0.1)

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.033)  # ~30 FPS max stream cap

@app.get("/api/video/feed")
def video_feed():
    return StreamingResponse(
        generate_mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# -------------------------------------------------------------
# WEBSOCKET REAL-TIME STREAM (/ws/live)
# -------------------------------------------------------------

@app.websocket("/ws/live")
async def websocket_live_endpoint(websocket: WebSocket):
    await ws_mgr.connect(websocket)
    try:
        while True:
            # If in DEMO mode, step the demo engine to continuously update state
            if current_mode == "DEMO" and demo_engine is not None:
                telemetries = demo_engine.step()
                # Build demo state
                demo_zones = []
                total_p = 0
                for z in zone_mgr.get_all_zones():
                    t = telemetries.get(z.id, {"people_count": 50, "rate_of_change": 0.0, "abnormal_score": 10.0, "counterflow_ratio": 0.05, "audio_level": 0.2, "is_audio_spike": False})
                    p = t["people_count"]
                    total_p += p
                    r_eval = risk_engine.evaluate_zone_risk(
                        zone_id=z.id,
                        density_score=(p / z.capacity) * 100.0,
                        density_rate=t["rate_of_change"],
                        movement_score=t["abnormal_score"],
                        counterflow_score=t["counterflow_ratio"] * 100.0,
                        abnormal_score=t["abnormal_score"],
                        audio_score=t["audio_level"] * 100.0
                    )
                    demo_zones.append({
                        "zone_id": z.id,
                        "zone_name": z.name,
                        "capacity": z.capacity,
                        "people_count": p,
                        "utilization": round((p / z.capacity) * 100.0, 1),
                        "density_ppm2": round(p / z.area, 2),
                        "density_score": round((p / z.capacity) * 100.0, 1),
                        "movement_score": round(t["abnormal_score"], 1),
                        "counterflow_score": round(t["counterflow_ratio"] * 100.0, 1),
                        "counterflow_ratio": round(t["counterflow_ratio"], 2),
                        "counterflow_detected": t["counterflow_ratio"] > 0.20,
                        "abnormal_movement_score": round(t["abnormal_score"], 1),
                        "abnormal_detected": t["abnormal_score"] > 50.0,
                        "audio_score": round(t["audio_level"] * 100.0, 1),
                        "risk_score": r_eval["risk_score"],
                        "risk_level": r_eval["risk_level"],
                        "primary_reason": r_eval["primary_reason"],
                        "expected_direction": z.expected_direction,
                        "polygon": z.polygon
                    })

                fac_risk = risk_engine.evaluate_overall_facility_risk(demo_zones)
                recs = rec_engine.generate_recommendations(demo_zones)
                cat_recs = rec_engine.generate_categorized_recommendations(demo_zones, fac_risk)
                stable_act = rec_engine.live_tracker.update(demo_zones, fac_risk)
                g_alloc = guard_allocator.allocate([z.to_dict() for z in zone_mgr.get_all_zones()], {dz["zone_id"]: dz for dz in demo_zones}, total_guards=total_facility_guards)

                latest_state_payload.update({
                    "status": "LIVE",
                    "mode": "DEMO SIMULATION",
                    "source": "DEMO",
                    "total_people": total_p,
                    "current_people": total_p,
                    "peak_people": max(latest_state_payload.get("peak_people", total_p), total_p),
                    "average_people": float(total_p),
                    "unique_people": max(latest_state_payload.get("peak_people", total_p), total_p),
                    "min_people": min(latest_state_payload.get("min_people", total_p) or total_p, total_p),
                    "active_zones": len(demo_zones),
                    "high_risk_zones": fac_risk.get("high_count", 0),
                    "critical_zones": fac_risk.get("critical_count", 0),
                    "overall_risk": fac_risk["overall_risk"],
                    "risk_level": fac_risk["risk_level"],
                    "zones": demo_zones,
                    "recommendations": recs,
                    "stable_action": stable_act,
                    "categorized_actions": cat_recs,
                    "action_change_history": rec_engine.get_action_change_history(),
                    "guard_allocation": g_alloc,
                    "fps": {"camera": 30.0, "processing": 25.0, "latency_ms": 12.0},
                    "timestamp": datetime_now_iso()
                })

            await ws_mgr.broadcast(latest_state_payload)
            await asyncio.sleep(0.1)  # Broadcast update every 100ms (10 Hz)
    except WebSocketDisconnect:
        ws_mgr.disconnect(websocket)
    except Exception as e:
        logger.debug(f"WebSocket session ended: {e}")
        ws_mgr.disconnect(websocket)


# -------------------------------------------------------------
# STATIC FRONTEND SERVING
# -------------------------------------------------------------

frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
os.makedirs(frontend_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

@app.get("/")
def serve_index():
    index_file = os.path.join(frontend_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "CrowdNex Real-Time API Online. Frontend index.html not yet generated."}

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting CrowdNex Control Center on http://127.0.0.1:8000")
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=False)
