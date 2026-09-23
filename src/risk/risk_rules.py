from typing import Dict

def compute_density_score(capacity_utilization: float) -> float:
    """Normalizes capacity utilization (0-100%) to a 0-100 risk score component."""
    if capacity_utilization < 30.0:
        return (capacity_utilization / 30.0) * 20.0
    elif capacity_utilization < 60.0:
        return 20.0 + ((capacity_utilization - 30.0) / 30.0) * 30.0
    elif capacity_utilization < 90.0:
        return 50.0 + ((capacity_utilization - 60.0) / 30.0) * 30.0
    else:
        return min(100.0, 80.0 + ((capacity_utilization - 90.0) / 10.0) * 20.0)

def compute_density_change_score(rate_of_change: float) -> float:
    """Scores rapid crowd concentration rate (people/sec)."""
    if rate_of_change <= 0:
        return 0.0
    elif rate_of_change < 2.0:
        return (rate_of_change / 2.0) * 30.0
    elif rate_of_change < 5.0:
        return 30.0 + ((rate_of_change - 2.0) / 3.0) * 40.0
    else:
        return min(100.0, 70.0 + ((rate_of_change - 5.0) / 5.0) * 30.0)

def compute_movement_score(abnormal_score: float) -> float:
    """Normalizes movement abnormality to a 0-100 score."""
    return max(0.0, min(100.0, abnormal_score))

def compute_counterflow_score(counterflow_ratio: float) -> float:
    """Normalizes counterflow ratio (0.0 to 1.0) to a 0-100 score."""
    if counterflow_ratio <= 0.05:
        return 0.0
    elif counterflow_ratio < 0.25:
        return (counterflow_ratio / 0.25) * 40.0
    elif counterflow_ratio < 0.50:
        return 40.0 + ((counterflow_ratio - 0.25) / 0.25) * 35.0
    else:
        return min(100.0, 75.0 + ((counterflow_ratio - 0.50) / 0.50) * 25.0)

def compute_audio_score(audio_level: float, is_spike: bool) -> float:
    """Normalizes acoustic level and spike indicator to a 0-100 score."""
    base_score = min(100.0, audio_level * 70.0)
    if is_spike:
        base_score = min(100.0, base_score + 30.0)
    return base_score
