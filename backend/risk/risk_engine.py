from typing import Dict, List, Tuple, Optional

from core.config import normalize_weights

DEFAULT_WEIGHTS: Dict[str, float] = {
    "density": 0.25,
    "density_change": 0.15,
    "movement": 0.15,
    "counterflow": 0.20,
    "abnormal": 0.15,
    "audio": 0.10,
}


def _complete_weights(weights: Optional[Dict[str, float]]) -> Dict[str, float]:
    """Fill missing components with defaults, then normalise to sum 1.0."""
    merged = dict(DEFAULT_WEIGHTS)
    if weights:
        merged.update({k: v for k, v in weights.items() if k in DEFAULT_WEIGHTS})
    return normalize_weights(merged)


class RealtimeRiskEngine:
    """
    Multimodal Real-Time Risk Assessment Engine.
    Inputs:
    - density_score (0-100)
    - density_rate / density_change_score (0-100)
    - movement_score (0-100)
    - counterflow_score (0-100)
    - abnormal_score (0-100)
    - audio_score (0-100) -- optional; when audio is unavailable
      (audio_score=None or audio_available=False) its weight is dropped and the
      remaining weights are renormalised so CRITICAL stays reachable.

    Levels:
    0-24: SAFE
    25-49: WARNING
    50-74: HIGH RISK
    75-100: CRITICAL
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None, thresholds: Optional[Dict[str, float]] = None):
        self.weights = _complete_weights(weights)
        self.thresholds = thresholds or {
            "safe": 25.0,
            "warning": 50.0,
            "high_risk": 75.0
        }

    def update_weights(self, new_weights: Dict[str, float]):
        merged = dict(self.weights)
        merged.update(new_weights or {})
        self.weights = _complete_weights(merged)

    def update_thresholds(self, new_thresholds: Dict[str, float]):
        self.thresholds.update(new_thresholds)

    def classify_risk_level(self, score: float) -> str:
        if score < self.thresholds["safe"]:
            return "SAFE"
        elif score < self.thresholds["warning"]:
            return "WARNING"
        elif score < self.thresholds["high_risk"]:
            return "HIGH RISK"
        else:
            return "CRITICAL"

    def evaluate_zone_risk(
        self,
        zone_id: str,
        density_score: float,
        density_rate: float,
        movement_score: float,
        counterflow_score: float,
        abnormal_score: float,
        audio_score: Optional[float] = 0.0,
        audio_available: Optional[bool] = None
    ) -> Dict:
        # Audio is "available" unless explicitly flagged off or score is None.
        if audio_available is None:
            audio_available = audio_score is not None
        if audio_score is None:
            audio_available = False
        audio_val = float(audio_score) if (audio_available and audio_score is not None) else 0.0

        # Convert density rate (people/sec) to 0-100 score; only growth counts.
        den_change_score = 0.0 if density_rate <= 0 else min(100.0, density_rate * 25.0)

        values = {
            "density": float(density_score),
            "density_change": den_change_score,
            "movement": float(movement_score),
            "counterflow": float(counterflow_score),
            "abnormal": float(abnormal_score),
            "audio": audio_val,
        }
        active = {k: self.weights.get(k, 0.0) for k in values if k != "audio" or audio_available}
        w_total = sum(active.values())
        if w_total <= 0:
            eff = {k: 1.0 / len(active) for k in active}
        else:
            eff = {k: v / w_total for k, v in active.items()}

        total_score = sum(eff[k] * values[k] for k in eff)
        total_score = max(0.0, min(100.0, float(total_score)))
        level = self.classify_risk_level(total_score)

        # Generate explainability primary reason
        names = {
            "density": "High Density",
            "density_change": "Rapid Influx Rate",
            "movement": "Movement Turbulence",
            "counterflow": "Counter-Flow Infiltration",
            "abnormal": "Abnormal Movement / Panic",
            "audio": "Acoustic Spikes",
        }
        factors = [(names[k], values[k], eff[k]) for k in eff]
        factors.sort(key=lambda x: x[1] * x[2], reverse=True)
        top_factor = factors[0][0]

        if level == "SAFE":
            reason = "Zone telemetry operating within normal safety limits."
        else:
            elevated = [f"{name} ({score:.0f})" for name, score, _ in factors if score >= 45.0]
            if elevated:
                reason = f"{level}: Driven primarily by {', '.join(elevated[:2])}."
            else:
                reason = f"{level}: Moderate multi-factor accumulation led by {top_factor}."

        return {
            "zone_id": zone_id,
            "risk_score": round(total_score, 1),
            "risk_level": level,
            "density_score": round(density_score, 1),
            "density_change_score": round(den_change_score, 1),
            "movement_score": round(movement_score, 1),
            "counterflow_score": round(counterflow_score, 1),
            "abnormal_score": round(abnormal_score, 1),
            "audio_score": round(audio_val, 1),
            "audio_available": bool(audio_available),
            "effective_weights": {k: round(v, 4) for k, v in eff.items()},
            "primary_reason": reason
        }

    def evaluate_overall_facility_risk(self, zone_evals: List[Dict]) -> Dict:
        if not zone_evals:
            return {"overall_risk": 0.0, "risk_level": "SAFE", "critical_count": 0, "high_count": 0}

        scores = [z["risk_score"] for z in zone_evals]
        max_score = max(scores)
        avg_score = sum(scores) / len(scores)

        # Facility score is weighted towards worst-case zone
        facility_score = 0.65 * max_score + 0.35 * avg_score
        facility_score = min(100.0, max(0.0, facility_score))
        facility_level = self.classify_risk_level(facility_score)

        crit_count = sum(1 for z in zone_evals if z["risk_level"] == "CRITICAL")
        high_count = sum(1 for z in zone_evals if z["risk_level"] == "HIGH RISK")

        return {
            "overall_risk": round(facility_score, 1),
            "risk_level": facility_level,
            "critical_count": crit_count,
            "high_count": high_count,
            "worst_zone": max(zone_evals, key=lambda z: z["risk_score"])["zone_id"]
        }
