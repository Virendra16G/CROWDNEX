from typing import Dict, List, Optional

from backend.tracking.tracker import TrackedPerson
from core.tracking_math import normalize_movement_score


def compute_movement_vectors(
    tracks: List[TrackedPerson],
    frame_height: Optional[int] = None,
    frame_width: Optional[int] = None,
) -> Dict:
    """
    Analyzes speed, normalized movement score (0-100), and movement vectors across all tracks.
    """
    if not tracks:
        return {
            "average_speed": 0.0,
            "movement_score": 0.0,
            "moving_count": 0,
            "stationary_count": 0,
            "direction_breakdown": {},
        }

    moving = [t for t in tracks if t.direction != "STATIONARY"]
    stationary = [t for t in tracks if t.direction == "STATIONARY"]

    speeds = [t.speed for t in tracks]
    avg_speed = sum(speeds) / max(1, len(speeds))

    dir_counts: Dict[str, int] = {}
    for t in moving:
        dir_counts[t.direction] = dir_counts.get(t.direction, 0) + 1

    mov_score = normalize_movement_score(
        avg_speed_px_s=avg_speed,
        tracks=tracks,
        frame_height=frame_height,
        frame_width=frame_width,
    )

    return {
        "average_speed": round(avg_speed, 1),
        "movement_score": mov_score,
        "moving_count": len(moving),
        "stationary_count": len(stationary),
        "direction_breakdown": dir_counts,
    }
