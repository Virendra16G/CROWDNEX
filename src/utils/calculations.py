import math
from typing import Tuple, List, Optional

def calculate_euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Calculates Euclidean distance between two 2D points."""
    return math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)

def calculate_velocity(p1: Tuple[float, float], p2: Tuple[float, float], dt: float) -> Tuple[float, float, float]:
    """Calculates dx, dy, and scalar speed given two positions and delta time."""
    if dt <= 0:
        return 0.0, 0.0, 0.0
    dx = (p2[0] - p1[0]) / dt
    dy = (p2[1] - p1[1]) / dt
    speed = math.sqrt(dx * dx + dy * dy)
    return dx, dy, speed

def classify_direction(dx: float, dy: float, speed_threshold: float = 1.0) -> str:
    """Classifies movement direction into 8 cardinal directions or STATIONARY."""
    speed = math.sqrt(dx * dx + dy * dy)
    if speed < speed_threshold:
        return "STATIONARY"

    angle_rad = math.atan2(-dy, dx)  # Image coordinates: y increases downwards
    angle_deg = math.degrees(angle_rad) % 360

    if 337.5 <= angle_deg or angle_deg < 22.5:
        return "RIGHT"
    elif 22.5 <= angle_deg < 67.5:
        return "UP-RIGHT"
    elif 67.5 <= angle_deg < 112.5:
        return "UP"
    elif 112.5 <= angle_deg < 157.5:
        return "UP-LEFT"
    elif 157.5 <= angle_deg < 202.5:
        return "LEFT"
    elif 202.5 <= angle_deg < 247.5:
        return "DOWN-LEFT"
    elif 247.5 <= angle_deg < 292.5:
        return "DOWN"
    elif 292.5 <= angle_deg < 337.5:
        return "DOWN-RIGHT"
    return "STATIONARY"

def is_opposite_direction(dir1: str, dir2: str) -> bool:
    """Determines if two directions are strictly opposite or counter-flow."""
    opposite_pairs = {
        "RIGHT": ["LEFT", "DOWN-LEFT", "UP-LEFT"],
        "LEFT": ["RIGHT", "DOWN-RIGHT", "UP-RIGHT"],
        "UP": ["DOWN", "DOWN-LEFT", "DOWN-RIGHT"],
        "DOWN": ["UP", "UP-LEFT", "UP-RIGHT"],
        "UP-RIGHT": ["DOWN-LEFT", "LEFT", "DOWN"],
        "DOWN-LEFT": ["UP-RIGHT", "RIGHT", "UP"],
        "UP-LEFT": ["DOWN-RIGHT", "RIGHT", "DOWN"],
        "DOWN-RIGHT": ["UP-LEFT", "LEFT", "UP"]
    }
    return dir2 in opposite_pairs.get(dir1, [])

def point_in_rectangle(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> bool:
    """Checks if a point (px, py) lies inside the rectangle (x1, y1, x2, y2)."""
    min_x, max_x = min(x1, x2), max(x1, x2)
    min_y, max_y = min(y1, y2), max(y1, y2)
    return min_x <= px <= max_x and min_y <= py <= max_y

def calculate_rate_of_change(history: List[Tuple[float, float]]) -> float:
    """
    Given a list of (timestamp, value) tuples sorted by time,
    calculates linear slope (rate of change per second).
    """
    if len(history) < 2:
        return 0.0
    t_start, val_start = history[0]
    t_end, val_end = history[-1]
    dt = t_end - t_start
    if dt <= 0:
        return 0.0
    return (val_end - val_start) / dt
