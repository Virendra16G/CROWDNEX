from collections import Counter
from typing import List, Dict, Tuple
from src.tracking.bytetrack_tracker import TrackedPerson

def analyze_movement(tracks: List[TrackedPerson]) -> Dict:
    """
    Analyzes movement vectors of tracked individuals in a zone.
    Returns:
    - average_speed
    - max_speed
    - dominant_direction
    - direction_counts
    - movement_consistency (0.0 to 1.0)
    """
    if not tracks:
        return {
            "average_speed": 0.0,
            "max_speed": 0.0,
            "dominant_direction": "STATIONARY",
            "direction_counts": {},
            "movement_consistency": 1.0
        }

    speeds = [t.speed for t in tracks]
    directions = [t.direction for t in tracks if t.direction != "STATIONARY"]

    avg_speed = float(sum(speeds) / len(speeds)) if speeds else 0.0
    max_speed = float(max(speeds)) if speeds else 0.0

    if not directions:
        return {
            "average_speed": avg_speed,
            "max_speed": max_speed,
            "dominant_direction": "STATIONARY",
            "direction_counts": {"STATIONARY": len(tracks)},
            "movement_consistency": 1.0
        }

    counts = Counter(directions)
    dominant_direction, dom_count = counts.most_common(1)[0]
    total_moving = len(directions)
    consistency = float(dom_count) / float(total_moving) if total_moving > 0 else 1.0

    return {
        "average_speed": avg_speed,
        "max_speed": max_speed,
        "dominant_direction": dominant_direction,
        "direction_counts": dict(counts),
        "movement_consistency": consistency
    }
