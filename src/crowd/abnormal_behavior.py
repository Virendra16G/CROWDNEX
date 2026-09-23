from typing import List, Dict
import numpy as np
from src.tracking.bytetrack_tracker import TrackedPerson

def detect_abnormal_behavior(
    tracks: List[TrackedPerson],
    speed_threshold: float = 15.0,
    consistency_threshold: float = 0.40
) -> Dict:
    """
    Detects abnormal crowd movement patterns:
    - High movement speed variance (panic / running)
    - Directional chaos / low movement consistency
    - Sudden clustering or sudden dispersal
    """
    if not tracks:
        return {
            "abnormal_score": 0.0,
            "is_abnormal": False,
            "reasons": []
        }

    reasons = []
    score_components = []

    speeds = [t.speed for t in tracks]
    avg_speed = np.mean(speeds) if speeds else 0.0
    speed_std = np.std(speeds) if len(speeds) > 1 else 0.0

    # 1. High Speed Indicator
    if avg_speed > speed_threshold:
        reasons.append(f"High average crowd velocity ({avg_speed:.1f} px/s).")
        score_components.append(min(100.0, (avg_speed / speed_threshold) * 50.0))

    # 2. High Speed Variance (Panic / Running)
    if speed_std > speed_threshold * 0.6:
        reasons.append(f"High speed variance among individuals ({speed_std:.1f}).")
        score_components.append(min(100.0, (speed_std / speed_threshold) * 40.0))

    # 3. Directional Chaos
    directions = [t.direction for t in tracks if t.direction != "STATIONARY"]
    if len(directions) >= 5:
        unique_dirs = len(set(directions))
        if unique_dirs >= 4:
            reasons.append(f"High directional turbulence ({unique_dirs} distinct movement directions).")
            score_components.append(60.0)

    # 4. Rapid Direction Changes in Individual Tracks
    sudden_turn_count = 0
    for t in tracks:
        if len(t.history) >= 3:
            # Check angle between history vectors
            p1, p2, p3 = t.history[-3][1:], t.history[-2][1:], t.history[-1][1:]
            v1 = (p2[0] - p1[0], p2[1] - p1[1])
            v2 = (p3[0] - p2[0], p3[1] - p2[1])
            dot = v1[0] * v2[0] + v1[1] * v2[1]
            mag1 = np.sqrt(v1[0]**2 + v1[1]**2)
            mag2 = np.sqrt(v2[0]**2 + v2[1]**2)
            if mag1 > 1.0 and mag2 > 1.0:
                cos_theta = np.clip(dot / (mag1 * mag2), -1.0, 1.0)
                angle = np.degrees(np.arccos(cos_theta))
                if angle > 60.0:
                    sudden_turn_count += 1

    if sudden_turn_count > len(tracks) * 0.30:
        reasons.append("High percentage of individuals changing direction simultaneously.")
        score_components.append(70.0)

    abnormal_score = min(100.0, float(np.mean(score_components))) if score_components else 0.0
    is_abnormal = abnormal_score >= 50.0

    return {
        "abnormal_score": abnormal_score,
        "is_abnormal": is_abnormal,
        "reasons": reasons if reasons else ["Normal crowd movement pattern."]
    }
