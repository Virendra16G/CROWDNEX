import math
from typing import Dict, List

import numpy as np

from backend.tracking.tracker import TrackedPerson
from core.tracking_math import (
    aggregate_abnormal_components,
    directional_circular_variance,
    max_non_adjacent_compass_sectors,
)


def detect_realtime_abnormal_movement(
    tracks: List[TrackedPerson], speed_threshold: float = 60.0
) -> Dict:
    """
    Detects abnormal movement patterns from actual person tracking histories:
    - High velocity (running/fleeing)
    - High speed variance (panic / uneven surge)
    - High directional turbulence (non-adjacent / circular-variance chaos)
    - Sharp sudden direction changes in individual trajectories

    Uses monotonic max + bonus aggregation so worsening turbulence never lowers abnormal_score.
    """
    if not tracks:
        return {
            "abnormal_score": 0.0,
            "is_abnormal": False,
            "reasons": [],
        }

    reasons: List[str] = []
    score_components: List[float] = []

    speeds = [t.speed for t in tracks]
    avg_speed = float(np.mean(speeds)) if speeds else 0.0
    speed_std = float(np.std(speeds)) if len(speeds) > 1 else 0.0

    # 1. High Speed Indicator
    if avg_speed > speed_threshold:
        reasons.append(f"Elevated movement speed ({avg_speed:.1f} px/s).")
        score_components.append(min(100.0, (avg_speed / speed_threshold) * 60.0))

    # 2. High Speed Variance
    if speed_std > speed_threshold * 0.5:
        reasons.append(f"Significant speed variance among crowd members ({speed_std:.1f}).")
        score_components.append(min(100.0, (speed_std / speed_threshold) * 50.0))

    # 3. Directional Chaos (require non-adjacent compass dispersion or elevated circular variance)
    moving_tracks = [t for t in tracks if t.direction != "STATIONARY"]
    moving_dirs = [t.direction for t in moving_tracks]
    if len(moving_dirs) >= 4:
        unique_dirs = len(set(moving_dirs))
        non_adj = max_non_adjacent_compass_sectors(moving_dirs)
        circ_var = directional_circular_variance(moving_tracks)
        if non_adj >= 3 or (unique_dirs >= 4 and circ_var >= 0.45):
            reasons.append(f"Directional turbulence ({unique_dirs} distinct movement angles).")
            score_components.append(max(55.0, min(90.0, 45.0 + circ_var * 50.0)))

    # 4. Sudden Sharp Turns in Track History
    sharp_turn_count = 0
    for t in tracks:
        if len(t.history) >= 3:
            p1 = t.history[-3]
            p2 = t.history[-2]
            p3 = t.history[-1]
            v1 = (p2[1] - p1[1], p2[2] - p1[2])
            v2 = (p3[1] - p2[1], p3[2] - p2[2])
            m1 = math.sqrt(v1[0] * v1[0] + v1[1] * v1[1])
            m2 = math.sqrt(v2[0] * v2[0] + v2[1] * v2[1])
            if m1 > 5.0 and m2 > 5.0:
                dot = v1[0] * v2[0] + v1[1] * v2[1]
                cos_val = max(-1.0, min(1.0, dot / (m1 * m2)))
                angle = math.degrees(math.acos(cos_val))
                if angle > 70.0:
                    sharp_turn_count += 1

    if tracks and (sharp_turn_count / len(tracks)) >= 0.25:
        reasons.append("Sharp coordinated directional turns detected.")
        score_components.append(65.0)

    abnormal_score = aggregate_abnormal_components(score_components, bonus_weight=0.25)
    is_abnormal = abnormal_score >= 50.0

    return {
        "abnormal_score": round(abnormal_score, 1),
        "is_abnormal": is_abnormal,
        "reasons": reasons if reasons else ["Normal crowd movement."],
    }
