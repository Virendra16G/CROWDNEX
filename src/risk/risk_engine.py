from typing import Dict, List, Optional, Tuple
from core.config import load_settings, normalize_weights
from src.database.models import RiskRecord
from src.risk.risk_rules import (
    compute_density_score,
    compute_density_change_score,
    compute_movement_score,
    compute_counterflow_score,
    compute_audio_score
)

class RiskEngine:
    """
    Multimodal Risk Assessment Engine for CrowdNex.
    Combines crowd density, density change rate, movement abnormality,
    counter-flow ratio, and acoustic intensity into a unified explainable risk score.
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None,
                 thresholds: Optional[Dict[str, float]] = None):
        settings = None
        if weights is None or thresholds is None:
            settings = load_settings()
        # Weights always normalised to sum to 1.0
        self.weights = normalize_weights(weights if weights is not None else settings["weights"])
        if thresholds is not None:
            self.thresholds = self._parse_thresholds(thresholds)
        else:
            self.thresholds = self._parse_thresholds(settings["risk"])

    @staticmethod
    def _parse_thresholds(th: Dict[str, float]) -> Dict[str, float]:
        return {
            "safe": float(th.get("safe", th.get("safe_threshold", 25.0))),
            "warning": float(th.get("warning", th.get("warning_threshold", 50.0))),
            "high_risk": float(th.get("high_risk", th.get("high_risk_threshold", 75.0))),
        }

    def update_weights(self, new_weights: Dict[str, float]):
        self.weights = normalize_weights(new_weights)

    def update_thresholds(self, new_thresholds: Dict[str, float]):
        self.thresholds = self._parse_thresholds(new_thresholds)

    def classify_risk_level(self, risk_score: float) -> str:
        if risk_score < self.thresholds["safe"]:
            return "SAFE"
        elif risk_score < self.thresholds["warning"]:
            return "WARNING"
        elif risk_score < self.thresholds["high_risk"]:
            return "HIGH RISK"
        else:
            return "CRITICAL"

    def evaluate_zone_risk(
        self,
        zone_id: str,
        people_count: int,
        capacity: int,
        rate_of_change: float,
        abnormal_score: float,
        counterflow_ratio: float,
        audio_level: float,
        is_audio_spike: bool
    ) -> RiskRecord:
        """
        Evaluates zone telemetry and generates a fully explainable RiskRecord.
        """
        utilization = (float(people_count) / float(capacity) * 100.0) if capacity > 0 else 0.0

        s_density = compute_density_score(utilization)
        s_den_change = compute_density_change_score(rate_of_change)
        s_movement = compute_movement_score(abnormal_score)
        s_counterflow = compute_counterflow_score(counterflow_ratio)
        s_audio = compute_audio_score(audio_level, is_audio_spike)

        w = self.weights
        total_risk = (
            w["density"] * s_density +
            w["density_change"] * s_den_change +
            w["movement"] * s_movement +
            w["counterflow"] * s_counterflow +
            w["audio"] * s_audio
        )

        total_risk = float(max(0.0, min(100.0, total_risk)))
        risk_level = self.classify_risk_level(total_risk)

        # Generate Explainability Primary Reason
        primary_reason = self._generate_explainability(
            risk_level, utilization, rate_of_change,
            counterflow_ratio, abnormal_score, is_audio_spike,
            s_density, s_den_change, s_movement, s_counterflow, s_audio
        )

        return RiskRecord(
            zone_id=zone_id,
            risk_score=total_risk,
            risk_level=risk_level,
            density_score=s_density,
            density_change_score=s_den_change,
            movement_score=s_movement,
            counterflow_score=s_counterflow,
            audio_score=s_audio,
            primary_reason=primary_reason
        )

    def _generate_explainability(
        self,
        risk_level: str,
        utilization: float,
        rate_of_change: float,
        counterflow_ratio: float,
        abnormal_score: float,
        is_audio_spike: bool,
        s_density: float,
        s_den_change: float,
        s_movement: float,
        s_counterflow: float,
        s_audio: float
    ) -> str:
        if risk_level == "SAFE":
            return "Normal crowd conditions within safe operating parameters."

        contributors = [
            ("high crowd density", s_density),
            ("rapid crowd concentration rate", s_den_change),
            ("abnormal crowd movement turbulence", s_movement),
            ("opposite direction counter-flow", s_counterflow),
            ("sudden acoustic disturbance", s_audio)
        ]

        # Sort contributors by score
        contributors.sort(key=lambda x: x[1], reverse=True)
        top_reasons = [item[0] for item in contributors if item[1] >= 40.0]

        if not top_reasons:
            top_reasons = [contributors[0][0]]

        if len(top_reasons) == 1:
            return f"Elevated risk driven primarily by {top_reasons[0]}."
        elif len(top_reasons) == 2:
            return f"Elevated risk caused by {top_reasons[0]} combined with {top_reasons[1]}."
        else:
            return f"Elevated risk caused by multi-factor combination of {top_reasons[0]}, {top_reasons[1]}, and {top_reasons[2]}."

    def calculate_overall_facility_risk(self, zone_risks: List[RiskRecord]) -> Tuple[str, float, str]:
        """
        Determines overall facility risk state and identifies the most critical zone.
        Returns (overall_status, max_score, most_critical_zone_id).
        """
        if not zone_risks:
            return "SAFE", 0.0, "N/A"

        max_risk_rec = max(zone_risks, key=lambda r: r.risk_score)
        max_score = max_risk_rec.risk_score
        critical_zone = max_risk_rec.zone_id

        # Rule: If any zone is CRITICAL, overall is CRITICAL
        if any(r.risk_level == "CRITICAL" for r in zone_risks):
            overall_status = "CRITICAL"
        elif any(r.risk_level == "HIGH RISK" for r in zone_risks):
            overall_status = "HIGH RISK"
        elif any(r.risk_level == "WARNING" for r in zone_risks):
            overall_status = "WARNING"
        else:
            overall_status = "SAFE"

        return overall_status, max_score, critical_zone
