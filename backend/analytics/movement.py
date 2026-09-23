import math
from typing import List, Dict
from backend.tracking.tracker import TrackedPerson

def compute_movement_vectors(tracks: List[TrackedPerson]) -> Dict:
    """
    Analyzes speed and movement vectors across all tracks.
    """
    if not tracks:
        return {
            "average_speed": 0.0,
            "moving_count": 0,
            "stationary_count": 0,
            "direction_breakdown": {}
        }

    moving = [t for t in tracks if t.direction != "STATIONARY"]
    stationary = [t for t in tracks if t.direction == "STATIONARY"]
    
    speeds = [t.speed for t in tracks]
    avg_speed = sum(speeds) / max(1, len(speeds))

    dir_counts: Dict[str, int] = {}
    for t in moving:
        dir_counts[t.direction] = dir_counts.get(t.direction, 0) + 1

    return {
        "average_speed": round(avg_speed, 1),
        "moving_count": len(moving),
        "stationary_count": len(stationary),
        "direction_breakdown": dir_counts
    }
