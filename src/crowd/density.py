from typing import List, Tuple, Dict
from src.utils.calculations import calculate_rate_of_change

def calculate_density(people_count: int, zone_area: float) -> float:
    """Calculates density in people per square meter."""
    if zone_area <= 0:
        return 0.0
    return float(people_count) / float(zone_area)

def calculate_capacity_utilization(people_count: int, zone_capacity: int) -> float:
    """Calculates capacity utilization percentage (0-100+ %)."""
    if zone_capacity <= 0:
        return 0.0
    return (float(people_count) / float(zone_capacity)) * 100.0

def calculate_density_change(history: List[Tuple[float, int]]) -> Tuple[float, float]:
    """
    Given history of (timestamp, count) tuples, returns:
    - total count change (delta)
    - rate of change (people per second)
    """
    if len(history) < 2:
        return 0.0, 0.0
    
    delta = float(history[-1][1] - history[0][1])
    rate = calculate_rate_of_change([(t, float(cnt)) for t, cnt in history])
    return delta, rate
