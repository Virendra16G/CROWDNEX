import math
from typing import List, Dict
from backend.tracking.tracker import TrackedPerson

DIRECTION_ANGLES = {
    "RIGHT": 0.0,
    "DOWN-RIGHT": 45.0,
    "DOWN": 90.0,
    "DOWN-LEFT": 135.0,
    "LEFT": 180.0,
    "UP-LEFT": -135.0,
    "UP": -90.0,
    "UP-RIGHT": -45.0
}

def is_opposite_vector(expected_dir: str, track_dir: str) -> bool:
    """Checks if track direction is counter to expected direction (>110 deg difference)."""
    if expected_dir not in DIRECTION_ANGLES or track_dir not in DIRECTION_ANGLES:
        return False
    exp_deg = DIRECTION_ANGLES[expected_dir]
    trk_deg = DIRECTION_ANGLES[track_dir]
    diff = abs(exp_deg - trk_deg)
    if diff > 180:
        diff = 360 - diff
    return diff >= 110.0

def compute_zone_counterflow(tracks: List[TrackedPerson], expected_direction: str, threshold: float = 0.20) -> Dict:
    """
    Evaluates real counter-flow based on actual tracked person directions.
    Formula: counterflow_ratio = opposite_count / total_moving_count
    """
    if not tracks or not expected_direction:
        return {
            "counterflow_ratio": 0.0,
            "opposite_count": 0,
            "total_moving": 0,
            "counterflow_detected": False,
            "score": 0.0
        }

    moving = [t for t in tracks if t.direction != "STATIONARY"]
    if not moving:
        return {
            "counterflow_ratio": 0.0,
            "opposite_count": 0,
            "total_moving": 0,
            "counterflow_detected": False,
            "score": 0.0
        }

    opposite_count = sum(1 for t in moving if is_opposite_vector(expected_direction, t.direction))
    ratio = float(opposite_count) / float(len(moving))
    detected = ratio >= threshold

    # Counterflow score (0 - 100)
    # 0 to threshold -> 0 to 40
    # threshold to 0.50 -> 40 to 80
    # > 0.50 -> 80 to 100
    if ratio <= threshold:
        score = (ratio / max(0.01, threshold)) * 40.0
    elif ratio <= 0.50:
        score = 40.0 + ((ratio - threshold) / (0.50 - threshold)) * 40.0
    else:
        score = min(100.0, 80.0 + ((ratio - 0.50) / 0.50) * 20.0)

    return {
        "counterflow_ratio": round(ratio, 2),
        "opposite_count": opposite_count,
        "total_moving": len(moving),
        "counterflow_detected": detected,
        "score": round(score, 1)
    }
