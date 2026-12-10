"""Shared tracking, Hungarian assignment, direction vector, and movement normalization utilities."""
import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

INV_SQRT2: float = 1.0 / math.sqrt(2.0)

COMPASS_ORDER: Tuple[str, ...] = (
    "RIGHT",
    "DOWN-RIGHT",
    "DOWN",
    "DOWN-LEFT",
    "LEFT",
    "UP-LEFT",
    "UP",
    "UP-RIGHT",
)

COMPASS_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(COMPASS_ORDER)}

DIRECTION_ANGLES: Dict[str, float] = {
    "RIGHT": 0.0,
    "DOWN-RIGHT": 45.0,
    "DOWN": 90.0,
    "DOWN-LEFT": 135.0,
    "LEFT": 180.0,
    "UP-LEFT": -135.0,
    "UP": -90.0,
    "UP-RIGHT": -45.0,
}

DIRECTION_UNIT_VECTORS: Dict[str, Tuple[float, float]] = {
    "RIGHT": (1.0, 0.0),
    "DOWN-RIGHT": (INV_SQRT2, INV_SQRT2),
    "DOWN": (0.0, 1.0),
    "DOWN-LEFT": (-INV_SQRT2, INV_SQRT2),
    "LEFT": (-1.0, 0.0),
    "UP-LEFT": (-INV_SQRT2, -INV_SQRT2),
    "UP": (0.0, -1.0),
    "UP-RIGHT": (INV_SQRT2, -INV_SQRT2),
    "STATIONARY": (0.0, 0.0),
}

OPPOSITE_DIRECTIONS: Dict[str, str] = {
    "RIGHT": "LEFT",
    "LEFT": "RIGHT",
    "UP": "DOWN",
    "DOWN": "UP",
    "UP-RIGHT": "DOWN-LEFT",
    "DOWN-LEFT": "UP-RIGHT",
    "UP-LEFT": "DOWN-RIGHT",
    "DOWN-RIGHT": "UP-LEFT",
    "STATIONARY": "STATIONARY",
}


def get_opposite_direction(direction: str) -> str:
    """Returns the exact 180-degree opposite compass direction."""
    return OPPOSITE_DIRECTIONS.get((direction or "").upper(), "LEFT")


def direction_unit_vector(direction: str) -> Tuple[float, float]:
    """Returns the 2D unit vector (dx, dy) in image coordinates (+x right, +y down)."""
    return DIRECTION_UNIT_VECTORS.get((direction or "").upper(), (0.0, 0.0))


def classify_compass_direction(vx: float, vy: float, min_speed: float = 1.0) -> str:
    """Classifies (vx, vy) in image coordinates into 8 compass directions or STATIONARY."""
    speed = math.hypot(vx, vy)
    if speed < min_speed:
        return "STATIONARY"
    angle = math.degrees(math.atan2(vy, vx))
    if -22.5 <= angle < 22.5:
        return "RIGHT"
    if 22.5 <= angle < 67.5:
        return "DOWN-RIGHT"
    if 67.5 <= angle < 112.5:
        return "DOWN"
    if 112.5 <= angle < 157.5:
        return "DOWN-LEFT"
    if angle >= 157.5 or angle < -157.5:
        return "LEFT"
    if -157.5 <= angle < -112.5:
        return "UP-LEFT"
    if -112.5 <= angle < -67.5:
        return "UP"
    if -67.5 <= angle < -22.5:
        return "UP-RIGHT"
    return "STATIONARY"


def compute_iou(
    box_a: Optional[Sequence[float]],
    box_b: Optional[Sequence[float]],
) -> float:
    """Computes Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    if not box_a or not box_b or len(box_a) < 4 or len(box_b) < 4:
        return 0.0
    aw = float(box_a[2]) - float(box_a[0])
    ah = float(box_a[3]) - float(box_a[1])
    bw = float(box_b[2]) - float(box_b[0])
    bh = float(box_b[3]) - float(box_b[1])
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0

    xa = max(float(box_a[0]), float(box_b[0]))
    ya = max(float(box_a[1]), float(box_b[1]))
    xb = min(float(box_a[2]), float(box_b[2]))
    yb = min(float(box_a[3]), float(box_b[3]))

    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / max(1e-6, union))


def dynamic_distance_gate(
    base_max_distance: float,
    dt: Optional[float],
    ref_dt: float = 1.0 / 15.0,
    max_scale: float = 6.0,
) -> float:
    """Scales max association distance dynamically by frame time delta `dt`."""
    base = float(base_max_distance)
    if dt is None or dt <= 0.0:
        return base
    scale = max(1.0, min(float(max_scale), float(dt) / max(1e-4, float(ref_dt))))
    return base * scale


def hungarian_assign(
    track_positions: Sequence[Tuple[float, float]],
    det_positions: Sequence[Tuple[float, float]],
    track_gates: Sequence[float],
    track_bboxes: Optional[Sequence[Optional[Sequence[float]]]] = None,
    det_bboxes: Optional[Sequence[Optional[Sequence[float]]]] = None,
    min_iou_override: float = 0.15,
) -> Tuple[List[Tuple[int, int]], Set[int], Set[int]]:
    """Globally optimal 1-to-1 Hungarian track-to-detection matching gated by distance/IoU."""
    n_tracks = len(track_positions)
    n_dets = len(det_positions)
    if n_tracks == 0 or n_dets == 0:
        return [], set(range(n_tracks)), set(range(n_dets))

    BIG = 1e6
    cost = np.full((n_tracks, n_dets), BIG, dtype=np.float64)

    for i, (tx, ty) in enumerate(track_positions):
        gate = max(1e-3, float(track_gates[i]))
        tb = track_bboxes[i] if track_bboxes is not None and i < len(track_bboxes) else None
        tb_valid = bool(tb and len(tb) >= 4 and (tb[2] - tb[0]) > 0 and (tb[3] - tb[1]) > 0)

        for j, (dx, dy) in enumerate(det_positions):
            dist = math.hypot(float(tx) - float(dx), float(ty) - float(dy))
            db = det_bboxes[j] if det_bboxes is not None and j < len(det_bboxes) else None
            db_valid = bool(db and len(db) >= 4 and (db[2] - db[0]) > 0 and (db[3] - db[1]) > 0)

            iou = compute_iou(tb, db) if (tb_valid and db_valid) else 0.0
            if dist > gate and iou < min_iou_override:
                continue

            norm_dist = min(1.0, dist / gate)
            if tb_valid and db_valid:
                cost[i, j] = 0.55 * (1.0 - iou) + 0.45 * norm_dist
            else:
                cost[i, j] = norm_dist

    rows, cols = linear_sum_assignment(cost)
    matches: List[Tuple[int, int]] = []
    matched_tracks: Set[int] = set()
    matched_dets: Set[int] = set()

    for r, c in zip(rows, cols):
        if cost[r, c] >= BIG:
            continue
        matches.append((int(r), int(c)))
        matched_tracks.add(int(r))
        matched_dets.add(int(c))

    unmatched_tracks = set(range(n_tracks)) - matched_tracks
    unmatched_dets = set(range(n_dets)) - matched_dets
    return matches, unmatched_tracks, unmatched_dets


def median_person_height(
    tracks: Optional[Iterable] = None,
    frame_height: Optional[int] = None,
    default_height: float = 100.0,
) -> float:
    """Estimates representative person bbox height in pixels for scale-invariant speed scoring."""
    heights: List[float] = []
    if tracks is not None:
        for t in tracks:
            bbox = t.get("bbox") if isinstance(t, dict) else getattr(t, "bounding_box", None)
            if bbox is not None and len(bbox) >= 4:
                h = float(bbox[3]) - float(bbox[1])
                if h > 8.0:
                    heights.append(h)
    if heights:
        return float(np.median(heights))
    if frame_height is not None and frame_height > 0:
        return max(30.0, float(frame_height) * 0.18)
    return float(default_height)


def normalize_movement_score(
    avg_speed_px_s: float,
    tracks: Optional[Iterable] = None,
    frame_height: Optional[int] = None,
    frame_width: Optional[int] = None,
    median_bbox_height: Optional[float] = None,
) -> float:
    """
    Normalizes pixel speed (px/s) into a resolution-invariant 0-100 movement score
    using median person bounding-box height (or frame dimensions fallback):
    - ~0.8 body-heights/sec (normal walking) -> ~28 (within 25-35)
    - >=2.5 body-heights/sec (running / stampede) -> 88-100 (within 85-100)
    """
    speed = max(0.0, float(avg_speed_px_s))
    if speed <= 0.0:
        return 0.0

    if median_bbox_height is not None and median_bbox_height > 8.0:
        ref_h = float(median_bbox_height)
    else:
        fh = frame_height
        if (fh is None or fh <= 0) and frame_width is not None and frame_width > 0:
            fh = int(round(float(frame_width) * 9.0 / 16.0))
        ref_h = median_person_height(tracks=tracks, frame_height=fh, default_height=100.0)

    body_heights_per_sec = speed / max(10.0, ref_h)

    if body_heights_per_sec <= 1.0:
        score = body_heights_per_sec * 35.0
    elif body_heights_per_sec <= 2.5:
        score = 35.0 + ((body_heights_per_sec - 1.0) / 1.5) * 53.0
    else:
        score = 88.0 + ((body_heights_per_sec - 2.5) / 1.0) * 12.0

    return round(max(0.0, min(100.0, float(score))), 1)


def max_non_adjacent_compass_sectors(directions: Iterable[str]) -> int:
    """
    Returns the maximum count of pairwise non-adjacent occupied sectors on the 8-wind compass.
    For example:
    - {'RIGHT', 'UP-RIGHT', 'DOWN-RIGHT', 'DOWN'} -> 2 (adjacent fan)
    - {'UP', 'DOWN', 'LEFT', 'RIGHT'} -> 4 (orthogonal chaos)
    """
    occupied = sorted({COMPASS_INDEX[d] for d in directions if d in COMPASS_INDEX})
    if not occupied:
        return 0
    occ_mask = 0
    for idx in occupied:
        occ_mask |= (1 << idx)

    best = 0
    for subset in range(1, 256):
        if (subset & occ_mask) != subset:
            continue
        # Check circular adjacency on 8-cycle: bit i and bit (i+1)%8 cannot both be set
        adjacent = False
        for i in range(8):
            if (subset & (1 << i)) and (subset & (1 << ((i + 1) % 8))):
                adjacent = True
                break
        if not adjacent:
            cnt = bin(subset).count("1")
            if cnt > best:
                best = cnt
    return best


def directional_circular_variance(tracks_or_dirs: Iterable) -> float:
    """
    Computes circular variance V = 1 - R_bar in [0.0, 1.0] across moving individuals.
    V = 0.0 means completely aligned flow; V -> 1.0 means multi-directional dispersion/chaos.
    """
    ux_sum = 0.0
    uy_sum = 0.0
    count = 0

    for item in tracks_or_dirs:
        if isinstance(item, str):
            d = item
            ux, uy = direction_unit_vector(d)
            if ux == 0.0 and uy == 0.0:
                continue
        else:
            d = item.get("direction", "STATIONARY") if isinstance(item, dict) else getattr(item, "direction", "STATIONARY")
            if d == "STATIONARY":
                continue
            vel = item.get("velocity") if isinstance(item, dict) else getattr(item, "velocity", None)
            if vel is not None and len(vel) >= 2 and math.hypot(vel[0], vel[1]) > 1e-3:
                mag = math.hypot(float(vel[0]), float(vel[1]))
                ux, uy = float(vel[0]) / mag, float(vel[1]) / mag
            else:
                ux, uy = direction_unit_vector(d)
                if ux == 0.0 and uy == 0.0:
                    continue
        ux_sum += ux
        uy_sum += uy
        count += 1

    if count <= 1:
        return 0.0
    r_bar = math.hypot(ux_sum, uy_sum) / float(count)
    return max(0.0, min(1.0, 1.0 - r_bar))


def aggregate_abnormal_components(score_components: Sequence[float], bonus_weight: float = 0.25) -> float:
    """
    Monotonic aggregation of triggered abnormal movement components:
    min(100.0, max_comp + bonus_weight * sum_others).
    Guarantees adding another triggered anomaly component NEVER lowers abnormal_score.
    """
    if not score_components:
        return 0.0
    comps = sorted((max(0.0, float(c)) for c in score_components), reverse=True)
    max_comp = comps[0]
    sum_others = sum(comps[1:])
    return min(100.0, max_comp + float(bonus_weight) * sum_others)
