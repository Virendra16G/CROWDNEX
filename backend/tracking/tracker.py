import math
import time
from typing import List, Tuple, Dict, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment
from backend.detection.yolo_detector import DetectionBox

class TrackedPerson:
    def __init__(self, track_id: int, center_x: float, center_y: float, bbox: Tuple[float, float, float, float], timestamp: float):
        self.track_id: int = track_id
        self.current_position: Tuple[float, float] = (center_x, center_y)
        self.previous_position: Tuple[float, float] = (center_x, center_y)
        self.bounding_box: Tuple[float, float, float, float] = bbox  # (x1, y1, x2, y2)
        
        self.velocity: Tuple[float, float] = (0.0, 0.0)  # (dx, dy) in pixels/sec
        self.speed: float = 0.0  # magnitude in pixels/sec
        self.direction: str = "STATIONARY"
        self.zone_id: Optional[str] = None
        
        self.created_at: float = timestamp
        self.last_updated: float = timestamp
        # History format: [(timestamp, x, y)]
        self.history: List[Tuple[float, float, float]] = [(timestamp, center_x, center_y)]
        self.disappeared_count: int = 0

    def update(self, center_x: float, center_y: float, bbox: Tuple[float, float, float, float], timestamp: float, max_history: int = 20):
        self.previous_position = self.current_position
        self.current_position = (center_x, center_y)
        self.bounding_box = bbox

        dt = max(0.01, timestamp - self.last_updated)
        self.last_updated = timestamp
        self.disappeared_count = 0

        # Calculate velocity and smoothed speed
        dx = (center_x - self.previous_position[0]) / dt
        dy = (center_y - self.previous_position[1]) / dt
        
        # Velocity calculation with smoothing
        if self.velocity == (0.0, 0.0):
            self.velocity = (dx, dy)
        else:
            alpha = 0.7
            self.velocity = (
                alpha * dx + (1 - alpha) * self.velocity[0],
                alpha * dy + (1 - alpha) * self.velocity[1]
            )
        self.speed = math.sqrt(self.velocity[0] ** 2 + self.velocity[1] ** 2)

        # Classify direction
        self.direction = self._classify_direction(self.velocity[0], self.velocity[1], min_speed=5.0)

        self.history.append((timestamp, center_x, center_y))
        if len(self.history) > max_history:
            self.history.pop(0)

    @staticmethod
    def _classify_direction(vx: float, vy: float, min_speed: float = 5.0) -> str:
        speed = math.sqrt(vx * vx + vy * vy)
        if speed < min_speed:
            return "STATIONARY"

        # In image coordinates: +x is RIGHT, -x is LEFT, +y is DOWN, -y is UP
        # Angle in degrees (-180 to 180): 0 = RIGHT, 90 = DOWN, -90 = UP, +-180 = LEFT
        angle = math.degrees(math.atan2(vy, vx))
        
        if -22.5 <= angle < 22.5:
            return "RIGHT"
        elif 22.5 <= angle < 67.5:
            return "DOWN-RIGHT"
        elif 67.5 <= angle < 112.5:
            return "DOWN"
        elif 112.5 <= angle < 157.5:
            return "DOWN-LEFT"
        elif angle >= 157.5 or angle < -157.5:
            return "LEFT"
        elif -157.5 <= angle < -112.5:
            return "UP-LEFT"
        elif -112.5 <= angle < -67.5:
            return "UP"
        elif -67.5 <= angle < -22.5:
            return "UP-RIGHT"
        return "STATIONARY"

    def to_dict(self) -> Dict:
        return {
            "track_id": self.track_id,
            "x": round(self.current_position[0], 1),
            "y": round(self.current_position[1], 1),
            "prev_x": round(self.previous_position[0], 1),
            "prev_y": round(self.previous_position[1], 1),
            "bbox": [round(v, 1) for v in self.bounding_box],
            "velocity": [round(self.velocity[0], 1), round(self.velocity[1], 1)],
            "speed": round(self.speed, 1),
            "direction": self.direction,
            "zone_id": self.zone_id
        }


class RealtimeTracker:
    """
    Persistent ByteTrack / IoU & Euclidean Centroid Multi-Object Tracker.
    Maintains persistent track IDs, position history, velocity vectors, and directions.
    """

    # Largest factor by which the association gate may grow for sparse sampling.
    MAX_DISTANCE_SCALE: float = 6.0

    def __init__(self, max_disappeared: int = 15, max_distance: float = 90.0, iou_threshold: float = 0.25,
                 ref_dt: float = 0.1):
        self.next_id: int = 1
        self.tracks: Dict[int, TrackedPerson] = {}
        self.max_disappeared: int = max_disappeared
        self.max_distance: float = max_distance
        self.iou_threshold: float = iou_threshold
        # Frame interval for which `max_distance` is calibrated.
        self.ref_dt: float = max(1e-3, ref_dt)
        self._last_timestamp: Optional[float] = None

    def reset(self):
        """Cleanly releases all tracks."""
        self.tracks.clear()
        self.next_id = 1
        self._last_timestamp = None

    @staticmethod
    def _compute_iou(boxA: Tuple[float, float, float, float], boxB: Tuple[float, float, float, float]) -> float:
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
        boxAArea = max(1e-5, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
        boxBArea = max(1e-5, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

        iou = interArea / float(boxAArea + boxBArea - interArea)
        return float(iou)

    def gate_for(self, dt: float) -> float:
        """Max association distance for a time gap `dt` (seconds)."""
        scale = min(self.MAX_DISTANCE_SCALE, max(1.0, dt / self.ref_dt))
        return self.max_distance * scale

    def _new_track(self, det: DetectionBox, timestamp: float) -> int:
        self.tracks[self.next_id] = TrackedPerson(
            track_id=self.next_id, center_x=det.center_x, center_y=det.center_y,
            bbox=det.bounding_box, timestamp=timestamp)
        self.next_id += 1
        return self.next_id - 1

    def _visible(self) -> List[TrackedPerson]:
        return [t for t in self.tracks.values() if t.disappeared_count == 0]

    def update(self, detections: List[DetectionBox], timestamp: Optional[float] = None,
               dt: Optional[float] = None) -> List[TrackedPerson]:
        """Associate detections with tracks (Hungarian, gated).

        timestamp: frame time in seconds (video: frame_idx / fps). dt: explicit
        gap since previous update; used if timestamp is None. Only tracks seen in
        THIS update (disappeared_count == 0) are returned; lost tracks are kept
        internally so they can be re-associated.
        """
        if timestamp is None:
            if dt is not None:
                timestamp = (self._last_timestamp if self._last_timestamp is not None else 0.0) + dt
            else:
                timestamp = time.time()
        self._last_timestamp = timestamp
        detections = list(detections or [])

        matched_tracks = set()
        matched_dets = set()

        if detections and self.tracks:
            track_ids = list(self.tracks.keys())
            BIG = 1e6
            cost = np.full((len(track_ids), len(detections)), BIG, dtype=np.float64)
            for i, tid in enumerate(track_ids):
                tr = self.tracks[tid]
                gap = max(0.0, timestamp - tr.last_updated)
                gate = self.gate_for(gap)
                for j, det in enumerate(detections):
                    dist = math.hypot(tr.current_position[0] - det.center_x, tr.current_position[1] - det.center_y)
                    iou = self._compute_iou(tr.bounding_box, det.bounding_box)
                    if dist > gate and iou < 0.1:
                        continue
                    cost[i, j] = (1.0 - iou) * 0.6 + min(1.0, dist / gate) * 0.4
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] >= BIG:
                    continue
                det = detections[c]
                self.tracks[track_ids[r]].update(det.center_x, det.center_y, det.bounding_box, timestamp)
                matched_tracks.add(track_ids[r])
                matched_dets.add(c)

        for j, det in enumerate(detections):
            if j not in matched_dets:
                matched_tracks.add(self._new_track(det, timestamp))

        to_remove = []
        for tid, tr in self.tracks.items():
            if tid in matched_tracks:
                continue
            tr.disappeared_count += 1
            if tr.disappeared_count > self.max_disappeared:
                to_remove.append(tid)
        for tid in to_remove:
            del self.tracks[tid]

        return self._visible()
