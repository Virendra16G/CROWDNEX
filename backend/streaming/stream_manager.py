import cv2
import time
import math
import threading
from typing import List, Dict, Optional, Tuple
import numpy as np
from backend.tracking.tracker import TrackedPerson
from backend.zones.zone_manager import FacilityZone
from backend.analytics.heatmap import render_heatmap_frame_overlay
from src.utils.logger import logger

class StreamManager:
    """
    Renders rich command-center computer vision overlays on live frames:
    - Zone polygons with translucent shading and capacity/risk headers
    - Person bounding boxes with persistent track IDs
    - Real-time directional movement velocity arrows
    - Real-time FPS, Latency, and Status telemetry watermark
    - Thread-safe JPEG encoding for MJPEG browser video streaming
    - Optional MP4 session recording
    """

    def __init__(self):
        self.latest_jpeg: Optional[bytes] = None
        self.lock = threading.RLock()
        self.show_heatmap: bool = False

        # Recording state
        self.is_recording: bool = False
        self.video_writer: Optional[cv2.VideoWriter] = None
        self.recording_path: Optional[str] = None
        self.record_width: int = 640
        self.record_height: int = 480
        self.record_size: Tuple[int, int] = (640, 480)

    def clear_frame(self):
        """Drops the cached JPEG so the MJPEG feed shows the 'CAMERA OFFLINE' standby frame."""
        with self.lock:
            self.latest_jpeg = None

    def clear_latest(self):
        """Alias for clear_frame()."""
        self.clear_frame()

    def start_recording(self, output_path: str, width: int = 640, height: int = 480, fps: float = 20.0):
        with self.lock:
            if self.is_recording:
                return
            try:
                self.record_width = int(width)
                self.record_height = int(height)
                self.record_size = (self.record_width, self.record_height)
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                self.video_writer = cv2.VideoWriter(output_path, fourcc, fps, (self.record_width, self.record_height))
                self.recording_path = output_path
                self.is_recording = True
                logger.info(f"Started video recording to {output_path}")
            except Exception as e:
                logger.error(f"Failed to initialize video writer: {e}")

    def stop_recording(self):
        with self.lock:
            if not self.is_recording:
                return
            self.is_recording = False
            if self.video_writer is not None:
                try:
                    self.video_writer.release()
                except Exception as e:
                    logger.warning(f"Error closing video writer: {e}")
                self.video_writer = None
            logger.info("Video recording stopped.")

    def render_and_encode(
        self,
        frame: np.ndarray,
        tracks: List[TrackedPerson],
        zones: List[FacilityZone],
        zone_evals: Dict[str, Dict],
        camera_fps: float,
        inference_fps: float,
        latency_ms: float,
        mode_label: str = "LIVE CAMERA",
        device: str = "CPU",
        show_heatmap: Optional[bool] = None,
    ) -> bytes:
        """Draws all annotations and updates the latest JPEG buffer."""
        h, w = frame.shape[:2]
        annotated = frame.copy()

        # Optional spatial crowd heatmap overlay (off by default to preserve baseline visual behavior)
        use_heatmap = self.show_heatmap if show_heatmap is None else bool(show_heatmap)
        if use_heatmap:
            annotated = render_heatmap_frame_overlay(
                annotated, tracks=tracks, zones=zones, zone_evals=zone_evals
            )

        # 1. Draw Zones (semi-transparent filled overlay & boundary)
        overlay = annotated.copy()
        for z in zones:
            pts = np.array(z.polygon, np.int32).reshape((-1, 1, 2))
            # Get zone risk level
            z_eval = zone_evals.get(z.id, {})
            risk_lvl = z_eval.get("risk_level", "SAFE")
            p_cnt = z_eval.get("people_count", 0)

            # Color scheme: BGR
            if risk_lvl == "CRITICAL":
                poly_color = (40, 40, 230)      # Red
            elif risk_lvl == "HIGH RISK":
                poly_color = (20, 120, 245)     # Orange
            elif risk_lvl == "WARNING":
                poly_color = (15, 180, 240)     # Amber
            else:
                poly_color = (60, 180, 50)      # Green

            # Fill translucent
            cv2.fillPoly(overlay, [pts], poly_color)

        # Blend overlay for 20% opacity tint
        cv2.addWeighted(overlay, 0.20, annotated, 0.80, 0, annotated)

        # Draw crisp zone polygon borders and telemetry labels
        for z in zones:
            pts = np.array(z.polygon, np.int32).reshape((-1, 1, 2))
            z_eval = zone_evals.get(z.id, {})
            risk_lvl = z_eval.get("risk_level", "SAFE")
            p_cnt = z_eval.get("people_count", 0)
            cap = z.capacity

            if risk_lvl == "CRITICAL":
                border_color = (40, 40, 240)
            elif risk_lvl == "HIGH RISK":
                border_color = (20, 130, 255)
            elif risk_lvl == "WARNING":
                border_color = (20, 200, 255)
            else:
                border_color = (80, 220, 80)

            cv2.polylines(annotated, [pts], isClosed=True, color=border_color, thickness=2)

            # Zone header label tag
            lx = int(z.x1) + 8
            ly = int(z.y1) + 20
            label_str = f"{z.name} | {p_cnt}/{cap} ({risk_lvl})"
            (tw, th), _ = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(annotated, (lx - 4, ly - th - 4), (lx + tw + 6, ly + 6), (15, 23, 42), -1)
            cv2.rectangle(annotated, (lx - 4, ly - th - 4), (lx + tw + 6, ly + 6), border_color, 1)
            cv2.putText(annotated, label_str, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 245, 255), 1, cv2.LINE_AA)

        # 2. Draw Person Bounding Boxes, Track IDs, and Movement Arrows
        for t in tracks:
            bx1, by1, bx2, by2 = map(int, t.bounding_box)
            # Clip to frame
            bx1, by1 = max(0, bx1), max(0, by1)
            bx2, by2 = min(w, bx2), min(h, by2)

            # Track color based on zone risk or default cyan
            z_eval = zone_evals.get(t.zone_id, {}) if t.zone_id else {}
            z_risk = z_eval.get("risk_level", "SAFE")
            box_color = (245, 180, 50) if z_risk == "SAFE" else (40, 220, 240)
            if z_risk in ["HIGH RISK", "CRITICAL"]:
                box_color = (50, 80, 245)

            # Bounding box
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), box_color, 2)

            # ID & Direction Badge
            t_dir = getattr(t, "direction", "STATIONARY")
            dir_arrow = ""
            if t_dir == "RIGHT": dir_arrow = " ->"
            elif t_dir == "LEFT": dir_arrow = " <-"
            elif t_dir == "UP": dir_arrow = " ^"
            elif t_dir == "DOWN": dir_arrow = " v"

            id_tag = f"Person #{t.track_id}{dir_arrow}"
            (itw, ith), _ = cv2.getTextSize(id_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(annotated, (bx1, max(0, by1 - ith - 6)), (bx1 + itw + 4, max(ith + 6, by1)), box_color, -1)
            cv2.putText(annotated, id_tag, (bx1 + 2, max(ith, by1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 23, 42), 1, cv2.LINE_AA)

            # Center point
            cx, cy = int(t.current_position[0]), int(t.current_position[1])
            cv2.circle(annotated, (cx, cy), 3, (0, 255, 255), -1)

            # Movement arrow (works for both backend TrackedPerson with .history and demo TrackedPerson without .history)
            t_hist = getattr(t, "history", None)
            has_prev = (t_hist is not None and len(t_hist) >= 2) or (t_hist is None and getattr(t, "previous_position", None) is not None)
            if getattr(t, "speed", 0.0) > 10.0 and has_prev:
                px, py = int(t.previous_position[0]), int(t.previous_position[1])
                dx = cx - px
                dy = cy - py
                mag = math.sqrt(dx*dx + dy*dy)
                if mag > 1.0:
                    arrow_len = min(40.0, max(18.0, mag * 3.0))
                    ax = int(cx + (dx / mag) * arrow_len)
                    ay = int(cy + (dy / mag) * arrow_len)
                    cv2.arrowedLine(annotated, (cx, cy), (ax, ay), (0, 255, 255), 2, tipLength=0.35)

        # 3. Top Command Watermark Bar
        cv2.rectangle(annotated, (0, 0), (w, 36), (15, 23, 42), -1)
        cv2.line(annotated, (0, 36), (w, 36), (59, 130, 246), 2)

        status_tag = f"● {mode_label.upper()} | Cam: {camera_fps:.1f} FPS | AI: {inference_fps:.1f} FPS | Latency: {latency_ms:.0f}ms | Dev: {device}"
        cv2.putText(annotated, status_tag, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (241, 245, 249), 1, cv2.LINE_AA)

        # Recording indicator if active
        if self.is_recording:
            cv2.circle(annotated, (w - 30, 18), 7, (0, 0, 255), -1)
            cv2.putText(annotated, "REC", (w - 70, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

            # Write to video file (resize to the writer's fixed size or frames are dropped silently)
            with self.lock:
                if self.video_writer is not None:
                    try:
                        rec_w, rec_h = int(self.record_width), int(self.record_height)
                        out_frame = annotated
                        if (w, h) != (rec_w, rec_h):
                            out_frame = cv2.resize(annotated, (rec_w, rec_h))
                        self.video_writer.write(out_frame)
                    except Exception as e:
                        logger.debug(f"Recording write failed: {e}")

        # Encode to JPEG
        ret, jpeg = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret:
            jpeg_bytes = jpeg.tobytes()
            with self.lock:
                self.latest_jpeg = jpeg_bytes
            return jpeg_bytes

        return b""

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self.lock:
            return self.latest_jpeg
