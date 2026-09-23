from typing import Dict, List, Tuple, Optional

class RealtimeRiskEngine:
    """
    Multimodal Real-Time Risk Assessment Engine.
    Inputs:
    - density_score (0-100)
    - density_change_score (0-100)
    - movement_score (0-100)
    - counterflow_score (0-100)
    - abnormal_score (0-100)
    - audio_score (0-100)
    
    Levels:
    0–24: SAFE
    25–49: WARNING
    50–74: HIGH RISK
    75–100: CRITICAL
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None, thresholds: Optional[Dict[str, float]] = None):
        self.weights = weights or {
            "density": 0.25,
            "density_change": 0.15,
            "movement": 0.15,
            "counterflow": 0.20,
            "abnormal": 0.15,
            "audio": 0.10
        }
        self.thresholds = thresholds or {
            "safe": 25.0,
            "warning": 50.0,
            "high_risk": 75.0
        }

    def update_weights(self, new_weights: Dict[str, float]):
        self.weights.update(new_weights)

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
        audio_score: float = 0.0
    ) -> Dict:
        # Convert density rate to 0-100 score
        # rate is people/sec: 0 -> 0, 1 -> 30, 3+ -> 80-100
        if density_rate <= 0:
            den_change_score = 0.0
        else:
            den_change_score = min(100.0, density_rate * 25.0)

        w = self.weights
        total_score = (
            w.get("density", 0.25) * density_score +
            w.get("density_change", 0.15) * den_change_score +
            w.get("movement", 0.15) * movement_score +
            w.get("counterflow", 0.20) * counterflow_score +
            w.get("abnormal", 0.15) * abnormal_score +
            w.get("audio", 0.10) * audio_score
        )
        total_score = max(0.0, min(100.0, float(total_score)))
        level = self.classify_risk_level(total_score)

        # Generate explainability primary reason
        factors = [
            ("High Density", density_score, w.get("density", 0.25)),
            ("Rapid Influx Rate", den_change_score, w.get("density_change", 0.15)),
            ("Movement Turbulence", movement_score, w.get("movement", 0.15)),
            ("Counter-Flow Infiltration", counterflow_score, w.get("counterflow", 0.20)),
            ("Abnormal Movement / Panic", abnormal_score, w.get("abnormal", 0.15)),
            ("Acoustic Spikes", audio_score, w.get("audio", 0.10))
        ]
        # Sort by weighted contribution
        factors.sort(key=lambda x: x[1] * x[2], reverse=True)
        top_factor, top_score, _ = factors[0]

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
            "audio_score": round(audio_score, 1),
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
