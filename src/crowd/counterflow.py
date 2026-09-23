from typing import List, Dict
from src.tracking.bytetrack_tracker import TrackedPerson
from src.utils.calculations import is_opposite_direction

def calculate_counterflow(tracks: List[TrackedPerson], expected_direction: str, threshold: float = 0.25) -> Dict:
    """
    Detects counter-flow by comparing tracked directions with expected_direction.
    Formula:
    counterflow_ratio = opposite_moving_count / total_moving_count
    """
    if not tracks or not expected_direction:
        return {
            "counterflow_ratio": 0.0,
            "opposite_count": 0,
            "total_moving": 0,
            "counterflow_detected": False
        }

    moving_tracks = [t for t in tracks if t.direction != "STATIONARY"]
    total_moving = len(moving_tracks)

    if total_moving == 0:
        return {
            "counterflow_ratio": 0.0,
            "opposite_count": 0,
            "total_moving": 0,
            "counterflow_detected": False
        }

    opposite_count = sum(1 for t in moving_tracks if is_opposite_direction(expected_direction, t.direction))
    ratio = float(opposite_count) / float(total_moving)
    detected = ratio >= threshold

    return {
        "counterflow_ratio": ratio,
        "opposite_count": opposite_count,
        "total_moving": total_moving,
        "counterflow_detected": detected
    }
