import pytest
from src.risk.risk_engine import RiskEngine

def test_risk_classification():
    engine = RiskEngine()
    assert engine.classify_risk_level(10.0) == "SAFE"
    assert engine.classify_risk_level(35.0) == "WARNING"
    assert engine.classify_risk_level(65.0) == "HIGH RISK"
    assert engine.classify_risk_level(85.0) == "CRITICAL"

def test_risk_evaluation():
    engine = RiskEngine()
    rr = engine.evaluate_zone_risk(
        zone_id="ZONE_A",
        people_count=180,
        capacity=200,
        rate_of_change=5.0,
        abnormal_score=80.0,
        counterflow_ratio=0.40,
        audio_level=0.80,
        is_audio_spike=True
    )
    assert rr.risk_level in ["HIGH RISK", "CRITICAL"]
    assert rr.risk_score > 50.0
    assert len(rr.primary_reason) > 0
