import math
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment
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
    disappeared_count: int = 0

    def add_history(self, timestamp: float, x: float, y: float, max_history: int = 15):
        self.history.append((timestamp, x, y))
        if len(self.history) > max_history:
            self.history.pop(0)


class ByteTrackTracker:
    """
    IoU/centroid multi-object tracker with Hungarian assignment.
    Maintains persistent track IDs, history, velocity, direction and zone.
    update() returns ONLY tracks matched/created in the current update;
    lost tracks are kept internally (self.tracks, disappeared_count>0) for
    re-association until `max_disappeared` updates have passed.
    """

    MAX_DISTANCE_SCALE = 6.0

    def __init__(self, max_disappeared: int = 15, max_distance: float = 80.0, ref_dt: float = 0.1):
        self.next_id = 1
        self.tracks: Dict[int, TrackedPerson] = {}
        self.disappeared: Dict[int, int] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.ref_dt = max(1e-3, ref_dt)
        self._last_timestamp: Optional[float] = None

    def gate_for(self, dt: float) -> float:
        return self.max_distance * min(self.MAX_DISTANCE_SCALE, max(1.0, dt / self.ref_dt))

    def update(self, detections: List[PersonDetection], zones: List = None,
               timestamp: Optional[float] = None, dt: Optional[float] = None) -> List[TrackedPerson]:
        if timestamp is None:
            if dt is not None:
                timestamp = (self._last_timestamp if self._last_timestamp is not None else 0.0) + dt
            else:
                timestamp = time.time()
        self._last_timestamp = timestamp
        detections = list(detections or [])

        handled = set()
        used_cols = set()
        if detections and self.tracks:
            track_ids = list(self.tracks.keys())
            BIG = 1e6
            D = np.full((len(track_ids), len(detections)), BIG, dtype=np.float64)
            for i, tid in enumerate(track_ids):
                tr = self.tracks[tid]
                gate = self.gate_for(max(0.0, timestamp - tr.last_updated))
                tx, ty = tr.current_position
                for j, det in enumerate(detections):
                    d = math.hypot(tx - det.center_x, ty - det.center_y)
                    if d <= gate:
                        D[i, j] = d / gate
            rows, cols = linear_sum_assignment(D)
            for r, c in zip(rows, cols):
                if D[r, c] >= BIG:
                    continue
                tid = track_ids[r]
                track = self.tracks[tid]
                det = detections[c]
                curr = (det.center_x, det.center_y)
                span = timestamp - track.last_updated
                vx, vy, speed = calculate_velocity(track.current_position, curr, span if span > 1e-6 else 0.1)
                track.previous_position = track.current_position
                track.current_position = curr
                track.velocity = (vx, vy)
                track.speed = speed
                track.direction = classify_direction(vx, vy)
                track.last_updated = timestamp
                track.bounding_box = det.bounding_box
                track.add_history(timestamp, curr[0], curr[1])
                if zones:
                    track.zone_id = self._assign_zone(curr[0], curr[1], zones)
                track.disappeared_count = 0
                self.disappeared[tid] = 0
                handled.add(tid)
                used_cols.add(c)

        for j in range(len(detections)):
            if j not in used_cols:
                handled.add(self._register(detections[j], timestamp, zones))

        for tid in list(self.tracks.keys()):
            if tid in handled:
                continue
            self.tracks[tid].disappeared_count += 1
            self.disappeared[tid] = self.tracks[tid].disappeared_count
            if self.tracks[tid].disappeared_count > self.max_disappeared:
                self._deregister(tid)

        return [t for t in self.tracks.values() if t.disappeared_count == 0]

    def _register(self, det: PersonDetection, timestamp: float, zones: List = None) -> int:
        pos = (det.center_x, det.center_y)
        zone_id = self._assign_zone(pos[0], pos[1], zones) if zones else None
        person = TrackedPerson(
            track_id=self.next_id, current_position=pos, previous_position=pos,
            zone_id=zone_id, last_updated=timestamp, bounding_box=det.bounding_box)
        person.add_history(timestamp, pos[0], pos[1])
        self.tracks[self.next_id] = person
        self.disappeared[self.next_id] = 0
        self.next_id += 1
        return self.next_id - 1

    def _deregister(self, track_id: int):
        self.tracks.pop(track_id, None)
        self.disappeared.pop(track_id, None)

    @staticmethod
    def _field(z, name, default=None):
        if isinstance(z, dict):
            return z.get(name, default)
        return getattr(z, name, default)

    def _assign_zone(self, cx: float, cy: float, zones: List) -> Optional[str]:
        """Zones may be Zone dataclasses or dicts (keys id/x1/y1/x2/y2)."""
        for z in zones or []:
            x1, y1, x2, y2 = (self._field(z, k) for k in ("x1", "y1", "x2", "y2"))
            if None in (x1, y1, x2, y2):
                continue
            if point_in_rectangle(cx, cy, x1, y1, x2, y2):
                return self._field(z, "id")
        return None
