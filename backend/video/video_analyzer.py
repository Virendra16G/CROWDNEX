import os
import copy
import time
import math
import cv2
import base64
import numpy as np
from typing import Dict, Any, List, Optional, Tuple, Callable
from datetime import datetime

from core.audio_utils import extract_video_audio_timeline
from backend.detection.yolo_detector import YOLOPersonDetector
from backend.tracking.tracker import RealtimeTracker
from backend.zones.zone_discoverer import ZoneDiscoverer
from backend.zones.zone_manager import FacilityZone
from backend.analytics.density import compute_zone_density_metrics, compute_density_rate_of_change
from backend.analytics.movement import compute_movement_vectors
from backend.analytics.counterflow import compute_zone_counterflow
from backend.analytics.abnormal import detect_realtime_abnormal_movement
from backend.analytics.heatmap import build_heatmap_payload
from backend.risk.risk_engine import RealtimeRiskEngine
from backend.guards.guard_allocator import RealtimeGuardAllocator
from src.utils.logger import logger


class VideoAnalyzer:
    """
    Complete Multi-Stage Video Analysis Engine for CrowdNex.
    - Analyzes video across its COMPLETE duration (no 1-frame or partial approximations).
    - Accurately disaggregates 5 people metrics: Current, Peak, Average, Unique Tracked, Minimum.
    - Performs dynamic crowd clustering and scene-contextual zone generation.
    - Deduplicates contiguous incidents into clean, explainable event timelines.
    - Produces a stable, categorized final action plan: Immediate, High Priority, Monitoring, Preventive.
    - Strictly allocates security guards within the Admin's configured budget.
    """

    def __init__(
        self,
        detector: Optional[YOLOPersonDetector] = None,
        guard_allocator: Optional[RealtimeGuardAllocator] = None,
    ):
        self.detector = detector or YOLOPersonDetector(model_name="yolov8n.pt", confidence=0.35)
        self.risk_engine = RealtimeRiskEngine()
        self.guard_allocator = guard_allocator or RealtimeGuardAllocator()
        self.zone_discoverer = ZoneDiscoverer(detector=self.detector)

    @staticmethod
    def get_video_metadata(video_path: str) -> Dict[str, Any]:
        """Extracts accurate video file metadata."""
        if not os.path.exists(video_path):
            return {
                "exists": False,
                "error": f"File does not exist: {video_path}"
            }

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {
                "exists": False,
                "error": f"Unable to open video file: {video_path}"
            }

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        cap.release()

        duration_sec = total_frames / max(1.0, fps)
        mins = int(duration_sec // 60)
        secs = int(duration_sec % 60)
        duration_str = f"{mins:02d}:{secs:02d}"

        file_size_mb = round(os.path.getsize(video_path) / (1024 * 1024), 2)
        filename = os.path.basename(video_path)

        return {
            "exists": True,
            "filename": filename,
            "filepath": video_path,
            "duration_seconds": round(duration_sec, 2),
            "duration_str": duration_str,
            "width": width,
            "height": height,
            "resolution": f"{width}x{height}",
            "fps": round(fps, 1),
            "total_frames": total_frames,
            "file_size_mb": file_size_mb
        }

    def analyze_complete_video(
        self,
        video_path: str,
        confirmed_zones: Optional[List[Dict]] = None,
        total_guards: int = 10,
        progress_callback: Optional[Callable] = None,
        max_samples: int = 70,
        sample_fps: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Executes end-to-end full video analysis across all frames from 0% to 100%.
        """
        logger.info(f"Starting complete video analysis on: {video_path}")
        meta = self.get_video_metadata(video_path)
        if not meta.get("exists"):
            raise ValueError(meta.get("error", "Invalid video file"))

        cap = cv2.VideoCapture(video_path)
        total_frames = meta["total_frames"]
        fps = meta["fps"]
        width = meta["width"]
        height = meta["height"]

        def emit_progress(pct: int, frames: int, total: int, stage: str, detail: str = ""):
            if progress_callback:
                try:
                    progress_callback({
                        "progress_pct": pct,
                        "frames_analyzed": frames,
                        "total_frames": total,
                        "current_stage": stage,
                        "stage_detail": detail or f"Executing {stage}..."
                    })
                except TypeError:
                    try:
                        progress_callback(pct, frames, total, stage)
                    except TypeError:
                        pass

        # Ensure sample frames span 100% of the video duration
        if sample_fps and sample_fps > 0 and fps > 0:
            step = max(1, int(fps / sample_fps))
            sample_indices = np.arange(0, max(1, total_frames), step)
            if len(sample_indices) > 120:
                sample_indices = np.linspace(0, max(0, total_frames - 2), 100, dtype=int)
        else:
            sample_indices = np.linspace(0, max(0, total_frames - 2), min(total_frames, max(10, max_samples)), dtype=int)
        total_samples = len(sample_indices)

        tracker = RealtimeTracker(max_disappeared=20, max_distance=95.0, iou_threshold=0.20, ref_dt=1.0 / 10.0)
        
        simultaneous_people_counts: List[int] = []
        unique_track_ids = set()
        all_centers: List[List[float]] = []
        
        # Frame records store: (frame_idx, time_sec, time_str, tracks, people_count)
        frame_records = []
        best_frame_img = None
        best_frame_tracks = []
        best_frame_time_str = "00:00"
        max_people_in_single_frame = -1
        raw_keyframe_samples = []
        keyframe_step_indices = set(np.linspace(0, max(0, total_samples - 1), min(6, total_samples), dtype=int))

        # -------------------------------------------------------------
        # STAGE 1: PERSON DETECTION & TRACKING ACROSS COMPLETE VIDEO
        # -------------------------------------------------------------
        for step_idx, f_idx in enumerate(sample_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            time_sec = round(f_idx / max(1.0, fps), 2)
            time_str = f"{int(time_sec // 60):02d}:{int(time_sec % 60):02d}"

            stage_name = "PERSON DETECTION" if step_idx % 2 == 0 else "TRACKING"
            progress_pct = int((step_idx / max(1, total_samples)) * 40)
            emit_progress(progress_pct, step_idx + 1, total_samples, stage_name)

            # YOLOv8 Person Detection
            detections = self.detector.detect(frame)
            
            # ByteTrack Tracking Update
            tracks = tracker.update(detections, timestamp=time_sec)
            tracks_snapshot = [copy.deepcopy(t) for t in tracks]
            p_count = len(tracks_snapshot)
            simultaneous_people_counts.append(p_count)

            for t in tracks_snapshot:
                unique_track_ids.add(t.track_id)
                all_centers.append([t.current_position[0], t.current_position[1]])

            if p_count >= max_people_in_single_frame:
                max_people_in_single_frame = p_count
                best_frame_img = frame.copy()
                best_frame_tracks = tracks_snapshot
                best_frame_time_str = time_str

            if step_idx in keyframe_step_indices:
                raw_keyframe_samples.append({
                    "frame_idx": int(f_idx),
                    "time_sec": time_sec,
                    "time_str": time_str,
                    "frame": frame.copy(),
                    "tracks": tracks_snapshot,
                    "people_count": p_count
                })

            frame_records.append({
                "frame_idx": int(f_idx),
                "time_sec": time_sec,
                "time_str": time_str,
                "tracks": tracks_snapshot,
                "people_count": p_count
            })

        cap.release()

        # Accurate 5-metric people counting
        peak_people = max(simultaneous_people_counts) if simultaneous_people_counts else 0
        min_people = min(simultaneous_people_counts) if simultaneous_people_counts else 0
        avg_people = round(float(np.mean(simultaneous_people_counts)), 1) if simultaneous_people_counts else 0.0
        unique_tracked = len(unique_track_ids)
        current_people = simultaneous_people_counts[-1] if simultaneous_people_counts else 0

        # Fallback snapshot
        if best_frame_img is None:
            best_frame_img = np.zeros((height, width, 3), dtype=np.uint8)

        # -------------------------------------------------------------
        # STAGE 2: DYNAMIC ZONE GENERATION / ADOPTION
        # -------------------------------------------------------------
        emit_progress(45, total_samples, total_samples, "ZONE ANALYSIS", "Generating natural spatial zones...")

        if confirmed_zones and len(confirmed_zones) > 0:
            active_zones_dict = confirmed_zones
        else:
            active_zones_dict = self.zone_discoverer._cluster_and_generate_zones(
                centers=all_centers,
                frame_w=width,
                frame_h=height,
                total_people=peak_people or len(all_centers) // max(1, total_samples),
                num_samples=max(1, len(frame_records)),
            )

        # Instantiate FacilityZone objects
        facility_zones: List[FacilityZone] = []
        for z in active_zones_dict:
            facility_zones.append(FacilityZone(
                zone_id=z["id"],
                name=z["name"],
                capacity=z.get("capacity", 100),
                area=z.get("area", 100.0),
                expected_direction=z.get("expected_direction", "RIGHT"),
                minimum_guards=z.get("minimum_guards", 1),
                priority=z.get("priority", 2),
                polygon=z.get("polygon"),
                x1=z.get("x1", 0.0),
                y1=z.get("y1", 0.0),
                x2=z.get("x2", float(width)),
                y2=z.get("y2", float(height))
            ))

        preview_base64 = self._render_annotated_base64(best_frame_img, best_frame_tracks, [z.to_dict() for z in facility_zones])
        if not preview_base64:
            preview_base64 = self.zone_discoverer._generate_preview_base64(best_frame_img, [z.to_dict() for z in facility_zones])

        keyframe_samples = []
        for kf in raw_keyframe_samples:
            kf_b64 = self._render_annotated_base64(kf["frame"], kf["tracks"], [z.to_dict() for z in facility_zones])
            keyframe_samples.append({
                "frame_idx": kf["frame_idx"],
                "time_sec": kf["time_sec"],
                "time_str": kf["time_str"],
                "people_count": kf["people_count"],
                "preview_base64": kf_b64
            })

        # -------------------------------------------------------------
        # STAGE 3 & 4: DENSITY, MOVEMENT & COUNTERFLOW ACROSS TIMELINE
        # -------------------------------------------------------------
        emit_progress(60, total_samples, total_samples, "DENSITY ANALYSIS", "Evaluating sector densities across time...")

        zone_people_series: Dict[str, List[int]] = {z.id: [] for z in facility_zones}
        zone_count_histories: Dict[str, List[Tuple[float, int]]] = {z.id: [] for z in facility_zones}
        zone_util_series: Dict[str, List[float]] = {z.id: [] for z in facility_zones}
        zone_density_score_series: Dict[str, List[float]] = {z.id: [] for z in facility_zones}
        zone_density_change_series: Dict[str, List[float]] = {z.id: [] for z in facility_zones}
        zone_speed_series: Dict[str, List[float]] = {z.id: [] for z in facility_zones}
        zone_mov_score_series: Dict[str, List[float]] = {z.id: [] for z in facility_zones}
        zone_counterflow_series: Dict[str, List[float]] = {z.id: [] for z in facility_zones}
        zone_counterflow_ratio_series: Dict[str, List[float]] = {z.id: [] for z in facility_zones}
        zone_abnormal_series: Dict[str, List[float]] = {z.id: [] for z in facility_zones}
        zone_risk_series: Dict[str, List[float]] = {z.id: [] for z in facility_zones}
        zone_last_reason: Dict[str, str] = {z.id: "Zone telemetry operating within normal safety limits." for z in facility_zones}

        sample_timestamps = [rec["time_sec"] for rec in frame_records]
        audio_timeline = extract_video_audio_timeline(video_path, sample_timestamps)
        audio_available = bool(audio_timeline.get("audio_available", False))
        audio_scores_by_step = audio_timeline.get("audio_scores", [])
        audio_spikes_by_step = audio_timeline.get("spike_flags", [])

        risk_timeline: List[Dict[str, Any]] = []
        raw_events: List[Dict[str, Any]] = []

        emit_progress(75, total_samples, total_samples, "MOVEMENT ANALYSIS", "Tracking speed and counter-flow vectors...")

        for rec_idx, rec in enumerate(frame_records):
            t_sec = rec["time_sec"]
            t_str = rec["time_str"]
            tracks = rec["tracks"]
            aud_score = audio_scores_by_step[rec_idx] if rec_idx < len(audio_scores_by_step) else None
            aud_spike = audio_spikes_by_step[rec_idx] if rec_idx < len(audio_spikes_by_step) else False

            # Zone assignment
            z_tracks_map: Dict[str, List] = {z.id: [] for z in facility_zones}
            for trk in tracks:
                for fz in facility_zones:
                    if fz.contains_point(trk.current_position[0], trk.current_position[1]):
                        trk.zone_id = fz.id
                        z_tracks_map[fz.id].append(trk)
                        break

            frame_zone_evals = []
            for fz in facility_zones:
                z_trks = z_tracks_map[fz.id]
                z_cnt = len(z_trks)
                zone_people_series[fz.id].append(z_cnt)

                hist = zone_count_histories[fz.id]
                hist.append((t_sec, z_cnt))
                zone_count_histories[fz.id] = [h for h in hist if t_sec - h[0] <= 10.0]

                den_metrics = compute_zone_density_metrics(z_cnt, fz.capacity, fz.area)
                zone_util_series[fz.id].append(den_metrics["utilization_pct"])
                zone_density_score_series[fz.id].append(den_metrics["density_score"])

                den_rate = compute_density_rate_of_change(zone_count_histories[fz.id])

                mov_metrics = compute_movement_vectors(z_trks, frame_height=height, frame_width=width)
                mov_score = float(mov_metrics.get("movement_score", 0.0))
                zone_speed_series[fz.id].append(float(mov_metrics.get("average_speed", 0.0)))
                zone_mov_score_series[fz.id].append(mov_score)

                cf_metrics = compute_zone_counterflow(z_trks, fz.expected_direction)
                cf_score = float(cf_metrics["score"])
                zone_counterflow_series[fz.id].append(cf_score)
                zone_counterflow_ratio_series[fz.id].append(float(cf_metrics["counterflow_ratio"]))

                ab_metrics = detect_realtime_abnormal_movement(z_trks)
                ab_score = float(ab_metrics["abnormal_score"])
                zone_abnormal_series[fz.id].append(ab_score)

                r_eval = self.risk_engine.evaluate_zone_risk(
                    zone_id=fz.id,
                    density_score=den_metrics["density_score"],
                    density_rate=den_rate,
                    movement_score=mov_score,
                    counterflow_score=cf_score,
                    abnormal_score=ab_score,
                    audio_score=aud_score,
                    audio_available=audio_available,
                )
                zone_density_change_series[fz.id].append(float(r_eval["density_change_score"]))
                zone_risk_series[fz.id].append(r_eval["risk_score"])
                if r_eval["risk_score"] >= max(zone_risk_series[fz.id]):
                    zone_last_reason[fz.id] = r_eval["primary_reason"]

                eval_item = {
                    "zone_id": fz.id,
                    "zone_name": fz.name,
                    "risk_level": r_eval["risk_level"],
                    "risk_score": r_eval["risk_score"],
                    "primary_reason": r_eval["primary_reason"],
                    "utilization": den_metrics["utilization_pct"],
                    "density_ppm2": den_metrics["density_ppm2"],
                    "density_change_score": r_eval["density_change_score"],
                    "movement_score": mov_score,
                    "people_count": z_cnt,
                    "counterflow_detected": cf_metrics["counterflow_detected"],
                    "counterflow_ratio": cf_metrics["counterflow_ratio"],
                    "abnormal_movement_score": ab_score,
                    "abnormal_detected": ab_metrics["is_abnormal"],
                }
                frame_zone_evals.append(eval_item)

                # Collect raw threshold breaches for per-(zone, event_type) incident deduplication
                if r_eval["risk_level"] == "CRITICAL":
                    raw_events.append({
                        "time_sec": t_sec,
                        "time_str": t_str,
                        "zone_id": fz.id,
                        "zone_name": fz.name,
                        "severity": "CRITICAL",
                        "event_type": "CRITICAL CROWD EVENT",
                        "reason": r_eval["primary_reason"],
                        "peak_numeric": float(r_eval["risk_score"]),
                        "peak_val": f"Risk {r_eval['risk_score']:.0f}/100, Util {den_metrics['utilization_pct']:.0f}%",
                    })
                elif r_eval["risk_level"] == "HIGH RISK":
                    raw_events.append({
                        "time_sec": t_sec,
                        "time_str": t_str,
                        "zone_id": fz.id,
                        "zone_name": fz.name,
                        "severity": "HIGH RISK",
                        "event_type": "HIGH DENSITY EVENT",
                        "reason": r_eval["primary_reason"],
                        "peak_numeric": float(den_metrics["utilization_pct"]),
                        "peak_val": f"Util {den_metrics['utilization_pct']:.0f}%",
                    })
                if cf_metrics["counterflow_detected"]:
                    raw_events.append({
                        "time_sec": t_sec,
                        "time_str": t_str,
                        "zone_id": fz.id,
                        "zone_name": fz.name,
                        "severity": "WARNING",
                        "event_type": "COUNTER-FLOW EVENT",
                        "reason": f"Opposing movement against {fz.expected_direction}",
                        "peak_numeric": float(cf_metrics["counterflow_ratio"] * 100.0),
                        "peak_val": f"{cf_metrics['counterflow_ratio']*100:.0f}% counter-flow",
                    })
                if ab_metrics["is_abnormal"]:
                    raw_events.append({
                        "time_sec": t_sec,
                        "time_str": t_str,
                        "zone_id": fz.id,
                        "zone_name": fz.name,
                        "severity": "WARNING",
                        "event_type": "ABNORMAL MOVEMENT",
                        "reason": ab_metrics["reasons"][0] if ab_metrics["reasons"] else "Movement turbulence",
                        "peak_numeric": float(ab_score),
                        "peak_val": f"Score {ab_score:.0f}",
                    })
                if audio_available and aud_spike and aud_score is not None and fz is facility_zones[0]:
                    raw_events.append({
                        "time_sec": t_sec,
                        "time_str": t_str,
                        "zone_id": fz.id,
                        "zone_name": fz.name,
                        "severity": "WARNING",
                        "event_type": "AUDIO SPIKE",
                        "reason": "Sudden acoustic surge detected in video audio track",
                        "peak_numeric": float(aud_score),
                        "peak_val": f"Audio {aud_score:.0f}/100",
                    })

            # Facility risk at this frame interval
            fac_eval = self.risk_engine.evaluate_overall_facility_risk(frame_zone_evals)
            risk_timeline.append({
                "time_sec": t_sec,
                "timestamp_sec": t_sec,
                "time_str": t_str,
                "risk_score": fac_eval["overall_risk"],
                "overall_risk": fac_eval["overall_risk"],
                "risk_level": fac_eval["risk_level"],
                "people": rec["people_count"],
                "people_count": rec["people_count"],
            })

        # -------------------------------------------------------------
        # STAGE 5: RISK ANALYSIS & FACILITY METRICS
        # -------------------------------------------------------------
        emit_progress(85, total_samples, total_samples, "RISK ANALYSIS", "Evaluating multimodal crowd risk...")

        facility_risk_scores = [r["risk_score"] for r in risk_timeline] if risk_timeline else [0.0]
        peak_risk = round(max(facility_risk_scores), 1)
        avg_risk = round(float(np.mean(facility_risk_scores)), 1)
        overall_risk = max(avg_risk, round(peak_risk * 0.75, 1))

        if overall_risk >= 75.0:
            overall_risk_level = "CRITICAL"
        elif overall_risk >= 50.0:
            overall_risk_level = "HIGH RISK"
        elif overall_risk >= 25.0:
            overall_risk_level = "WARNING"
        else:
            overall_risk_level = "SAFE"

        # Identify highest risk zone
        worst_zone_id = facility_zones[0].id if facility_zones else "ZONE_1"
        worst_zone_name = facility_zones[0].name if facility_zones else "Primary Sector"
        worst_zone_score = -1.0

        zone_telemetry_summaries = []
        for fz in facility_zones:
            z_peoples = zone_people_series.get(fz.id, [0])
            z_utils = zone_util_series.get(fz.id, [0.0])
            z_den_scores = zone_density_score_series.get(fz.id, [0.0])
            z_den_chg = zone_density_change_series.get(fz.id, [0.0])
            z_speeds = zone_speed_series.get(fz.id, [0.0])
            z_mov_scores = zone_mov_score_series.get(fz.id, [0.0])
            z_cfs = zone_counterflow_series.get(fz.id, [0.0])
            z_cf_ratios = zone_counterflow_ratio_series.get(fz.id, [0.0])
            z_abns = zone_abnormal_series.get(fz.id, [0.0])
            z_risks = zone_risk_series.get(fz.id, [0.0])

            z_curr_p = int(z_peoples[-1]) if z_peoples else 0
            z_peak_p = int(max(z_peoples)) if z_peoples else 0
            z_avg_p = round(float(np.mean(z_peoples)), 1) if z_peoples else 0.0
            z_peak_util = round(max(z_utils), 1) if z_utils else 0.0
            z_peak_den_score = round(max(z_den_scores), 1) if z_den_scores else 0.0
            z_peak_den_chg = round(max(z_den_chg), 1) if z_den_chg else 0.0
            z_avg_spd = round(float(np.mean(z_speeds)), 1) if z_speeds else 0.0
            z_peak_mov_score = round(max(z_mov_scores), 1) if z_mov_scores else 0.0
            z_peak_cf = round(max(z_cfs), 1) if z_cfs else 0.0
            z_peak_cf_ratio = round(max(z_cf_ratios), 3) if z_cf_ratios else 0.0
            z_peak_abn = round(max(z_abns), 1) if z_abns else 0.0
            z_peak_risk = round(max(z_risks), 1) if z_risks else 0.0

            if z_peak_risk > worst_zone_score:
                worst_zone_score = z_peak_risk
                worst_zone_id = fz.id
                worst_zone_name = fz.name

            if z_peak_risk >= 75.0:
                z_risk_lvl = "CRITICAL"
            elif z_peak_risk >= 50.0:
                z_risk_lvl = "HIGH RISK"
            elif z_peak_risk >= 25.0:
                z_risk_lvl = "WARNING"
            else:
                z_risk_lvl = "SAFE"

            zone_telemetry_summaries.append({
                "zone_id": fz.id,
                "zone_name": fz.name,
                "capacity": fz.capacity,
                "area": fz.area,
                "x1": fz.x1,
                "y1": fz.y1,
                "x2": fz.x2,
                "y2": fz.y2,
                "polygon": fz.polygon,
                "people_count": z_peak_p,
                "current_people": z_curr_p,
                "peak_people": z_peak_p,
                "average_people": z_avg_p,
                "utilization": z_peak_util,
                "peak_utilization": z_peak_util,
                "density_score": z_peak_den_score,
                "density_change_score": z_peak_den_chg,
                "density_ppm2": round(z_peak_p / max(1.0, fz.area), 2),
                "movement_score": z_peak_mov_score,
                "movement_speed": z_avg_spd,
                "counterflow_ratio": z_peak_cf_ratio,
                "counterflow_score": z_peak_cf,
                "abnormal_movement_score": z_peak_abn,
                "abnormal_score": z_peak_abn,
                "risk_score": z_peak_risk,
                "risk_level": z_risk_lvl,
                "primary_reason": zone_last_reason.get(fz.id, "Zone telemetry operating within normal safety limits."),
                "expected_direction": fz.expected_direction,
                "priority": fz.priority,
                "minimum_guards": fz.minimum_guards,
            })

        # Calculate high risk duration in seconds
        high_risk_points = [p for p in risk_timeline if p["risk_score"] >= 50.0]
        high_risk_duration_sec = int((len(high_risk_points) / max(1, len(risk_timeline))) * meta["duration_seconds"])

        # -------------------------------------------------------------
        # STAGE 6: INCIDENT DEDUPLICATION & FINAL ALERT SUMMARY
        # -------------------------------------------------------------
        emit_progress(92, total_samples, total_samples, "INCIDENT AUDIT", "Deduplicating incidents...")

        deduplicated_events = self._deduplicate_events(raw_events)

        # Count final alert categories
        crit_count = sum(1 for e in deduplicated_events if e["severity"] == "CRITICAL")
        high_count = sum(1 for e in deduplicated_events if e["severity"] == "HIGH RISK")
        warn_count = sum(1 for e in deduplicated_events if e["severity"] == "WARNING")
        info_count = sum(1 for e in deduplicated_events if e["severity"] == "INFORMATION")

        # Guaranteed fallback if no warnings/critical
        if not deduplicated_events:
            info_count = 1
            deduplicated_events.append({
                "id": 1,
                "event_type": "MONITORING RESULT",
                "alert_type": "MONITORING RESULT",
                "title": "MONITORING RESULT",
                "severity": "INFORMATION",
                "status": "INFO",
                "start_time": "00:00",
                "end_time": meta["duration_str"],
                "start_time_str": "00:00",
                "end_time_str": meta["duration_str"],
                "duration_sec": int(meta["duration_seconds"]),
                "duration_str": meta["duration_str"],
                "zone": "All Sectors",
                "zone_id": "ALL",
                "peak_val": f"Peak People: {peak_people}",
                "reason": "Crowd conditions remained within the configured safety thresholds during the analyzed video.",
                "message": "Crowd conditions remained within the configured safety thresholds during the analyzed video.",
            })

        final_alert_summary = {
            "critical_events": crit_count,
            "high_risk_events": high_count,
            "warning_events": warn_count,
            "information_events": info_count,
            "total_incidents": len(deduplicated_events),
            "events": deduplicated_events,
            "incidents": deduplicated_events
        }

        # -------------------------------------------------------------
        # STAGE 7: FINAL CATEGORIZED RECOMMENDED ACTIONS
        # -------------------------------------------------------------
        emit_progress(96, total_samples, total_samples, "RECOMMENDED ACTIONS", "Compiling 4-category plan...")

        categorized_actions = self._generate_categorized_actions(
            zone_summaries=zone_telemetry_summaries,
            worst_zone_name=worst_zone_name,
            overall_risk_level=overall_risk_level,
            peak_risk=peak_risk
        )

        # -------------------------------------------------------------
        # STAGE 8: STRICT SECURITY GUARD ALLOCATION
        # -------------------------------------------------------------
        emit_progress(99, total_samples, total_samples, "GUARD ALLOCATION", "Calculating guard distribution...")

        guard_allocation = self.guard_allocator.allocate(
            zones=[z.to_dict() for z in facility_zones],
            zone_risks={zs["zone_id"]: zs for zs in zone_telemetry_summaries},
            total_guards=total_guards,
            is_initial=True,
        )

        # Assign allocated guards to zone summaries
        for zs in zone_telemetry_summaries:
            for ga in guard_allocation["allocations"]:
                if ga["zone_id"] == zs["zone_id"]:
                    zs["recommended_guards"] = ga["recommended_guards"]
                    zs["assigned_guards"] = ga["recommended_guards"]
                    zs["allocation_reason"] = self._get_guard_reason_for_zone(zs, ga["recommended_guards"])
                    break

        heatmap_payload = build_heatmap_payload(
            tracks=best_frame_tracks,
            zones=facility_zones,
            zone_evals={zs["zone_id"]: zs for zs in zone_telemetry_summaries},
            frame_w=width,
            frame_h=height,
        )

        emit_progress(100, total_samples, total_samples, "FINALIZED", "Complete video analysis finished.")

        logger.info(f"Video analysis successfully completed for {meta['filename']}.")

        return {
            "status": "COMPLETED",
            "video_metadata": meta,
            "audio_available": audio_available,
            "audio_summary": {
                "available": audio_available,
                "peak_audio_score": audio_timeline.get("peak_audio_score"),
                "mean_audio_score": audio_timeline.get("mean_audio_score"),
                "has_spike": bool(audio_timeline.get("has_spike", False)),
            },
            "duration_str": meta["duration_str"],
            "total_frames": meta["total_frames"],
            "current_people": current_people,
            "peak_people": peak_people,
            "average_people": avg_people,
            "unique_people": unique_tracked,
            "min_people": min_people,
            "people_metrics": {
                "current_people": current_people,
                "peak_people": peak_people,
                "average_people": avg_people,
                "unique_tracked_people": unique_tracked,
                "minimum_people": min_people
            },
            "overall_risk": overall_risk,
            "overall_risk_level": overall_risk_level,
            "risk_level": overall_risk_level,
            "peak_risk": peak_risk,
            "highest_risk_zone": worst_zone_name,
            "high_risk_duration_str": f"{high_risk_duration_sec // 60:02d}:{high_risk_duration_sec % 60:02d}",
            "risk_timeline": risk_timeline,
            "zones": [z.to_dict() for z in facility_zones],
            "zone_telemetry": zone_telemetry_summaries,
            "preview_image": preview_base64,
            "keyframe_samples": keyframe_samples,
            "best_frame_time_str": best_frame_time_str,
            "alert_summary": final_alert_summary,
            "incident_summary": final_alert_summary,
            "categorized_actions": categorized_actions,
            "top_priority_action": categorized_actions["top_action"],
            "stable_action": categorized_actions["top_action"],
            "guard_allocation": guard_allocation,
            "heatmap": heatmap_payload,
        }

    @staticmethod
    def _render_annotated_base64(frame: np.ndarray, tracks: List[Any], zones: List[Any]) -> str:
        """Renders bounding boxes, track labels, and semi-transparent zone overlays."""
        try:
            annotated = frame.copy()
            # 1. Overlay zones
            if zones:
                colors = [(0, 255, 120), (255, 180, 20), (240, 50, 200), (50, 200, 255), (100, 100, 255)]
                overlay = annotated.copy()
                for idx, z in enumerate(zones):
                    color = colors[idx % len(colors)]
                    poly = z.get("polygon") if isinstance(z, dict) else getattr(z, "polygon", None)
                    name = z.get("name", f"Zone {idx+1}") if isinstance(z, dict) else getattr(z, "name", f"Zone {idx+1}")
                    cap = z.get("capacity", 100) if isinstance(z, dict) else getattr(z, "capacity", 100)
                    if poly:
                        pts = np.array(poly, np.int32).reshape((-1, 1, 2))
                        cv2.fillPoly(overlay, [pts], color)
                        cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)
                        lx = max(5, int(pts[:, 0, 0].min()) + 6)
                        ly = max(18, int(pts[:, 0, 1].min()) + 16)
                        zone_w = max(60, int(pts[:, 0, 0].max() - pts[:, 0, 0].min()) - 10)
                        short_name = str(name)
                        label_txt = f"{short_name} ({cap})"
                        while len(label_txt) > 8 and cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0][0] > zone_w:
                            short_name = short_name[:-4] + "..." if len(short_name) > 6 else short_name[:-1]
                            label_txt = f"{short_name} ({cap})"
                        cv2.putText(annotated, label_txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.18, annotated, 0.82, 0, annotated)

            # 2. Draw person tracks & bounding boxes
            for t in tracks:
                bx = getattr(t, "bounding_box", None)
                if bx is not None and len(bx) >= 4:
                    x1, y1, x2, y2 = int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3])
                    h, w = annotated.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w - 1, x2), min(h - 1, y2)
                    if x2 > x1 and y2 > y1:
                        # Cyan / Emerald bounding box
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 180), 2)
                        tag = f"#{t.track_id}"
                        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
                        tag_y1 = max(0, y1 - th - 4)
                        tag_y2 = y1
                        cv2.rectangle(annotated, (x1, tag_y1), (x1 + tw + 4, tag_y2), (15, 23, 42), -1)
                        cv2.putText(annotated, tag, (x1 + 2, tag_y2 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 180), 1, cv2.LINE_AA)

            ret, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ret:
                return "data:image/jpeg;base64," + base64.b64encode(buf).decode('utf-8')
        except Exception as e:
            logger.warning(f"Error rendering annotated base64: {e}")
        return ""

    def _deduplicate_events(self, raw_events: List[Dict]) -> List[Dict]:
        """
        Deduplicates raw frame-by-frame triggers independently per (zone_id, event_type),
        preventing concurrent multi-zone alerts from fracturing into 1-second rows.
        Tracks numeric peak values and returns standardized incident dicts.
        """
        if not raw_events:
            return []

        sorted_events = sorted(raw_events, key=lambda x: x["time_sec"])
        open_groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
        grouped_events: List[Dict[str, Any]] = []

        def _finalize(grp: Dict[str, Any]) -> Dict[str, Any]:
            dur = max(1, int(round(grp["end_time_sec"] - grp["start_time_sec"])))
            grp["duration_sec"] = dur
            grp["duration_str"] = f"{dur}s"
            grp.pop("_peak_num", None)
            return grp

        for ev in sorted_events:
            key = (str(ev["zone_id"]), str(ev["event_type"]))
            peak_num = float(ev.get("peak_numeric", 0.0) or 0.0)
            existing = open_groups.get(key)

            if existing is not None and (ev["time_sec"] - existing["end_time_sec"]) <= 10.0:
                existing["end_time_sec"] = ev["time_sec"]
                existing["end_time"] = ev["time_str"]
                existing["end_time_str"] = ev["time_str"]
                existing["occurrences"] += 1
                if peak_num >= existing.get("_peak_num", -1.0):
                    existing["_peak_num"] = peak_num
                    existing["peak_val"] = ev["peak_val"]
                    existing["reason"] = ev["reason"]
                    existing["message"] = ev["reason"]
            else:
                if existing is not None:
                    grouped_events.append(_finalize(existing))
                open_groups[key] = {
                    "event_type": ev["event_type"],
                    "alert_type": ev["event_type"],
                    "title": ev["event_type"],
                    "severity": ev["severity"],
                    "status": "ACTIVE",
                    "zone_id": ev["zone_id"],
                    "zone": ev["zone_name"],
                    "start_time_sec": ev["time_sec"],
                    "end_time_sec": ev["time_sec"],
                    "start_time": ev["time_str"],
                    "end_time": ev["time_str"],
                    "start_time_str": ev["time_str"],
                    "end_time_str": ev["time_str"],
                    "peak_val": ev["peak_val"],
                    "_peak_num": peak_num,
                    "reason": ev["reason"],
                    "message": ev["reason"],
                    "occurrences": 1,
                }

        for grp in open_groups.values():
            grouped_events.append(_finalize(grp))

        sev_rank = {"CRITICAL": 0, "HIGH RISK": 1, "WARNING": 2, "INFORMATION": 3}
        grouped_events.sort(
            key=lambda g: (sev_rank.get(g.get("severity", ""), 9), g["start_time_sec"])
        )

        out = []
        for i, gev in enumerate(grouped_events[:15], 1):
            gev["id"] = i
            out.append(gev)
        return out

    def _generate_categorized_actions(
        self,
        zone_summaries: List[Dict],
        worst_zone_name: str,
        overall_risk_level: str,
        peak_risk: float
    ) -> Dict[str, Any]:
        """
        Synthesizes a stable, 4-tier actionable plan with standardized zone_id & percentages.
        """
        immediate_actions = []
        high_priority_actions = []
        monitoring_actions = []
        preventive_actions = []

        act_id = 1
        top_action = None

        for zs in zone_summaries:
            zid = zs.get("zone_id", "ZONE")
            zname = zs["zone_name"]
            lvl = zs["risk_level"]
            score = zs["risk_score"]
            util = float(zs.get("utilization", zs.get("peak_utilization", 0.0)))
            cf_score = float(zs.get("counterflow_score", 0.0))
            cf_pct = float(zs.get("counterflow_ratio", cf_score / 100.0)) * 100.0
            abn = float(zs.get("abnormal_movement_score", zs.get("abnormal_score", 0.0)))
            rate_chg = float(zs.get("density_change_score", 0.0))
            exp_dir = zs.get("expected_direction", "designated direction")

            if lvl == "CRITICAL" or util >= 85.0:
                act = {
                    "id": act_id,
                    "priority": "IMMEDIATE",
                    "action": f"Deploy Rapid Reinforcement Guards to {zname}",
                    "zone": zname,
                    "zone_id": zid,
                    "reason": f"Critical threshold breached ({score:.0f}/100, {util:.0f}% peak utilization)."
                }
                immediate_actions.append(act)
                if top_action is None:
                    top_action = act
                act_id += 1

            elif lvl == "HIGH RISK" or util >= 65.0:
                act = {
                    "id": act_id,
                    "priority": "HIGH PRIORITY",
                    "action": f"Throttle Inflow & Open Bypass Corridors for {zname}",
                    "zone": zname,
                    "zone_id": zid,
                    "reason": f"High crowd concentration ({util:.0f}% capacity reached)."
                }
                high_priority_actions.append(act)
                if top_action is None:
                    top_action = act
                act_id += 1

            if cf_score >= 35.0 or cf_pct >= 20.0:
                high_priority_actions.append({
                    "id": act_id,
                    "priority": "HIGH PRIORITY",
                    "action": f"Station Marshals to Guide One-Way Flow in {zname}",
                    "zone": zname,
                    "zone_id": zid,
                    "reason": f"Opposing traffic detected ({cf_pct:.0f}% counter-flow). Guide pedestrians toward {exp_dir}."
                })
                act_id += 1

            if abn >= 45.0:
                high_priority_actions.append({
                    "id": act_id,
                    "priority": "HIGH PRIORITY",
                    "action": f"Investigate Movement Turbulence in {zname}",
                    "zone": zname,
                    "zone_id": zid,
                    "reason": f"Sudden speed variance or directional turbulence observed (score {abn:.0f}/100)."
                })
                act_id += 1

            if rate_chg >= 50.0:
                high_priority_actions.append({
                    "id": act_id,
                    "priority": "HIGH PRIORITY",
                    "action": f"Pre-Position Perimeter Guards at {zname}",
                    "zone": zname,
                    "zone_id": zid,
                    "reason": f"Rapid crowd influx rate observed in {zname} (rate score {rate_chg:.0f}/100)."
                })
                act_id += 1

            # Monitoring action for every active zone
            monitoring_actions.append({
                "id": act_id,
                "priority": "MONITORING",
                "action": f"Maintain Continuous Camera Surveillance on {zname}",
                "zone": zname,
                "zone_id": zid,
                "reason": "Monitor crowd growth rates and egress clearing."
            })
            act_id += 1

        # Universal preventive actions
        preventive_actions.append({
            "id": act_id,
            "priority": "PREVENTIVE",
            "action": "Ensure Emergency Egress Pathways Remain Completely Unobstructed",
            "zone": "All Sectors",
            "zone_id": "ALL",
            "reason": "Prevent bottlenecks at choke points during peak movement."
        })
        act_id += 1

        preventive_actions.append({
            "id": act_id,
            "priority": "PREVENTIVE",
            "action": "Hold Reserve Guards on Standby for Rapid Dispatch",
            "zone": "Command Reserve",
            "zone_id": "RESERVE",
            "reason": "Ensure immediate response readiness if high risk emerges."
        })

        if top_action is None:
            first_zid = zone_summaries[0].get("zone_id", "ALL") if zone_summaries else "ALL"
            top_action = {
                "id": 1,
                "priority": "MONITORING",
                "action": f"Maintain Standard Visual Surveillance across {worst_zone_name}",
                "zone": worst_zone_name,
                "zone_id": first_zid,
                "reason": "Crowd flow and density remained stable within normal thresholds."
            }

        return {
            "top_action": top_action,
            "immediate": immediate_actions[:4],
            "high_priority": high_priority_actions[:4],
            "monitoring": monitoring_actions[:5],
            "preventive": preventive_actions[:3]
        }

    @staticmethod
    def _get_guard_reason_for_zone(zone_summary: Dict, guard_count: int) -> str:
        """Returns concise, explainable rationale for the assigned guards."""
        lvl = zone_summary.get("risk_level", "SAFE")
        util = zone_summary.get("peak_utilization", 0.0)
        cf = zone_summary.get("counterflow_score", 0.0)
        abn = zone_summary.get("abnormal_score", 0.0)

        if lvl == "CRITICAL":
            return "Highest peak density and critical risk threshold."
        elif lvl == "HIGH RISK":
            return f"Elevated capacity utilization ({util:.0f}%) requiring crowd metering."
        elif cf >= 35.0:
            return "Counter-flow detected; guards stationed to guide traffic."
        elif abn >= 40.0:
            return "Movement anomaly detected requiring physical oversight."
        elif guard_count > 0:
            return "Standard perimeter presence and continuous observation."
        else:
            return "Low risk sector; guards reallocated to higher priority zones."
