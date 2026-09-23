import math
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import numpy as np
from src.detection.person_detector import PersonDetection
from src.utils.calculations import calculate_velocity, classify_direction, point_in_rectangle

@dataclass
class TrackedPerson:
    track_id: int
    current_position: Tuple[float, float]  # (center_x, center_y)
    previous_position: Tuple[float, float]
    velocity: Tuple[float, float] = (0.0, 0.0)  # (dx, dy)
    speed: float = 0.0
    direction: str = "STATIONARY"
    zone_id: Optional[str] = None
    last_updated: float = field(default_factory=time.time)
    history: List[Tuple[float, float, float]] = field(default_factory=list)  # [(timestamp, x, y)]
    bounding_box: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # (x1, y1, x2, y2)

    def add_history(self, timestamp: float, x: float, y: float, max_history: int = 15):
        self.history.append((timestamp, x, y))
        if len(self.history) > max_history:
            self.history.pop(0)


class ByteTrackTracker:
    """
    ByteTrack / IoU Centroid multi-object tracker.
    Maintains persistent track IDs, position history, velocity, direction, and zone assignment.
    """

    def __init__(self, max_disappeared: int = 15, max_distance: float = 80.0):
        self.next_id = 1
        self.tracks: Dict[int, TrackedPerson] = {}
        self.disappeared: Dict[int, int] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def update(self, detections: List[PersonDetection], zones: List[Dict] = None) -> List[TrackedPerson]:
        """
        Updates tracked objects with new frame detections.
        Matches detections to existing tracks via Euclidean distance.
        """
        current_time = time.time()
        
        # If no tracks exist, register all detections
        if not self.tracks:
            for det in detections:
                self._register(det, current_time, zones)
            return list(self.tracks.values())

        # If no detections in current frame, increment disappeared count
        if not detections:
            for track_id in list(self.tracks.keys()):
                self.disappeared[track_id] += 1
                if self.disappeared[track_id] > self.max_disappeared:
                    self._deregister(track_id)
            return list(self.tracks.values())

        # Match existing tracks with detections
        track_ids = list(self.tracks.keys())
        track_centers = [self.tracks[tid].current_position for tid in track_ids]
        det_centers = [(det.center_x, det.center_y) for det in detections]

        # Calculate distance matrix
        D = np.zeros((len(track_ids), len(detections)), dtype=np.float32)
        for i, (tx, ty) in enumerate(track_centers):
            for j, (dx, dy) in enumerate(det_centers):
                D[i, j] = math.sqrt((tx - dx) ** 2 + (ty - dy) ** 2)

        # Match using greedy nearest-neighbor
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue

            if D[row, col] > self.max_distance:
                continue

            track_id = track_ids[row]
            det = detections[col]

            # Update existing track
            track = self.tracks[track_id]
            prev_pos = track.current_position
            curr_pos = (det.center_x, det.center_y)
            dt = current_time - track.last_updated

            dx, dy, speed = calculate_velocity(prev_pos, curr_pos, dt if dt > 0 else 0.1)
            direction = classify_direction(dx, dy)

            track.previous_position = prev_pos
            track.current_position = curr_pos
            track.velocity = (dx, dy)
            track.speed = speed
            track.direction = direction
            track.last_updated = current_time
            track.bounding_box = det.bounding_box
            track.add_history(current_time, curr_pos[0], curr_pos[1])
            
            # Zone assignment
            if zones:
                track.zone_id = self._assign_zone(curr_pos[0], curr_pos[1], zones)

            self.disappeared[track_id] = 0

            used_rows.add(row)
            used_cols.add(col)

        # Register unassigned detections
        for j in range(len(detections)):
            if j not in used_cols:
                self._register(detections[j], current_time, zones)

        # Deregister disappeared tracks
        for i in range(len(track_ids)):
            if i not in used_rows:
                tid = track_ids[i]
                self.disappeared[tid] += 1
                if self.disappeared[tid] > self.max_disappeared:
                    self._deregister(tid)

        return list(self.tracks.values())

    def _register(self, det: PersonDetection, timestamp: float, zones: List[Dict] = None):
        pos = (det.center_x, det.center_y)
        zone_id = self._assign_zone(pos[0], pos[1], zones) if zones else None
        
        person = TrackedPerson(
            track_id=self.next_id,
            current_position=pos,
            previous_position=pos,
            velocity=(0.0, 0.0),
            speed=0.0,
            direction="STATIONARY",
            zone_id=zone_id,
            last_updated=timestamp,
            bounding_box=det.bounding_box
        )
        person.add_history(timestamp, pos[0], pos[1])
        
        self.tracks[self.next_id] = person
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def _deregister(self, track_id: int):
        if track_id in self.tracks:
            del self.tracks[track_id]
        if track_id in self.disappeared:
            del self.disappeared[track_id]

    def _assign_zone(self, cx: float, cy: float, zones: List[Dict]) -> Optional[str]:
        for z in zones:
            if point_in_rectangle(cx, cy, z["x1"], z["y1"], z["x2"], z["y2"]):
                return z["id"]
        return None
