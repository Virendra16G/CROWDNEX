import math
import time
from typing import List, Tuple, Dict, Optional
import numpy as np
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

    def __init__(self, max_disappeared: int = 15, max_distance: float = 90.0, iou_threshold: float = 0.25):
        self.next_id: int = 1
        self.tracks: Dict[int, TrackedPerson] = {}
        self.max_disappeared: int = max_disappeared
        self.max_distance: float = max_distance
        self.iou_threshold: float = iou_threshold

    def reset(self):
        """Cleanly releases all tracks."""
        self.tracks.clear()
        self.next_id = 1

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

    def update(self, detections: List[DetectionBox], timestamp: Optional[float] = None) -> List[TrackedPerson]:
        if timestamp is None:
            timestamp = time.time()

        # Handle empty detections
        if not detections:
            to_remove = []
            for tid, track in self.tracks.items():
                track.disappeared_count += 1
                if track.disappeared_count > self.max_disappeared:
                    to_remove.append(tid)
            for tid in to_remove:
                del self.tracks[tid]
            return list(self.tracks.values())

        # Handle no active tracks
        if not self.tracks:
            for det in detections:
                new_track = TrackedPerson(
                    track_id=self.next_id,
                    center_x=det.center_x,
                    center_y=det.center_y,
                    bbox=det.bounding_box,
                    timestamp=timestamp
                )
                self.tracks[self.next_id] = new_track
                self.next_id += 1
            return list(self.tracks.values())

        track_ids = list(self.tracks.keys())
        track_list = [self.tracks[tid] for tid in track_ids]

        # Calculate cost matrix: combination of IoU and centroid Euclidean distance
        num_tracks = len(track_ids)
        num_dets = len(detections)
        cost_matrix = np.zeros((num_tracks, num_dets), dtype=np.float32)

        for i, track in enumerate(track_list):
            for j, det in enumerate(detections):
                iou = self._compute_iou(track.bounding_box, det.bounding_box)
                dist = math.sqrt((track.current_position[0] - det.center_x) ** 2 +
                                 (track.current_position[1] - det.center_y) ** 2)
                # Cost is low when IoU is high or dist is low
                cost = (1.0 - iou) * 0.6 + min(1.0, dist / self.max_distance) * 0.4
                cost_matrix[i, j] = cost

        # Greedy matching
        matched_tracks = set()
        matched_dets = set()

        rows = cost_matrix.min(axis=1).argsort()
        cols = cost_matrix.argmin(axis=1)[rows]

        for r, c in zip(rows, cols):
            if r in matched_tracks or c in matched_dets:
                continue

            tid = track_ids[r]
            det = detections[c]
            dist = math.sqrt((track_list[r].current_position[0] - det.center_x) ** 2 +
                             (track_list[r].current_position[1] - det.center_y) ** 2)

            if dist > self.max_distance and self._compute_iou(track_list[r].bounding_box, det.bounding_box) < 0.1:
                continue

            self.tracks[tid].update(det.center_x, det.center_y, det.bounding_box, timestamp)
            matched_tracks.add(r)
            matched_dets.add(c)

        # Register unmatched detections
        for j, det in enumerate(detections):
            if j not in matched_dets:
                new_track = TrackedPerson(
                    track_id=self.next_id,
                    center_x=det.center_x,
                    center_y=det.center_y,
                    bbox=det.bounding_box,
                    timestamp=timestamp
                )
                self.tracks[self.next_id] = new_track
                self.next_id += 1

        # Increment disappeared for unmatched tracks
        to_remove = []
        for i, tid in enumerate(track_ids):
            if i not in matched_tracks:
                self.tracks[tid].disappeared_count += 1
                if self.tracks[tid].disappeared_count > self.max_disappeared:
                    to_remove.append(tid)

        for tid in to_remove:
            del self.tracks[tid]

        return list(self.tracks.values())
