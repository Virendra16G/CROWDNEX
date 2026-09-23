from typing import List, Tuple, Dict

def compute_zone_density_metrics(people_count: int, capacity: int, area: float) -> Dict:
    """
    Computes occupancy density (people/m^2) and capacity utilization (%).
    """
    cap = max(1, capacity)
    utilization = (float(people_count) / float(cap)) * 100.0
    density_ppm2 = (float(people_count) / float(area)) if area > 0 else 0.0

    # Density score (0 - 100 scale)
    # 0-50% utilization -> 0-35 score
    # 50-80% utilization -> 35-70 score
    # 80-100% utilization -> 70-90 score
    # >100% utilization -> 90-100 score
    if utilization <= 50.0:
        score = (utilization / 50.0) * 35.0
    elif utilization <= 80.0:
        score = 35.0 + ((utilization - 50.0) / 30.0) * 35.0
    elif utilization <= 100.0:
        score = 70.0 + ((utilization - 80.0) / 20.0) * 20.0
    else:
        score = min(100.0, 90.0 + ((utilization - 100.0) / 20.0) * 10.0)

    return {
        "people_count": people_count,
        "capacity": cap,
        "utilization_pct": round(utilization, 1),
        "density_ppm2": round(density_ppm2, 2),
        "density_score": round(score, 1)
    }

def compute_density_rate_of_change(history: List[Tuple[float, int]]) -> float:
    """
    Calculates rate of change (people per second) over the recent time window.
    history is a list of (timestamp, count).
    """
    if len(history) < 2:
        return 0.0
    dt = max(0.1, history[-1][0] - history[0][0])
    delta = history[-1][1] - history[0][1]
    return float(delta / dt)
