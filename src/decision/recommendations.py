from typing import List
from src.database.models import Recommendation, RiskRecord

def generate_action_recommendations(rr: RiskRecord) -> List[Recommendation]:
    """
    Rule-based recommendation engine. Generates actionable decision-support
    guidance based on component risk factors.
    """
    recs = []
    zid = rr.zone_id
    t = rr.timestamp

    # Critical Overall Rule
    if rr.risk_level == "CRITICAL":
        recs.append(Recommendation(
            timestamp=t,
            zone_id=zid,
            priority="URGENT",
            action="Deploy Immediate Security Reinforcements & Open Emergency Overflow Gates",
            reason=f"Zone {zid} reached CRITICAL risk level ({rr.risk_score:.0f}/100)."
        ))

    # High Density Rule
    if rr.density_score >= 65.0:
        recs.append(Recommendation(
            timestamp=t,
            zone_id=zid,
            priority="HIGH",
            action="Implement Inflow Gate Throttling & Restrict Entrance Rate",
            reason=f"Capacity utilization in Zone {zid} is elevated (Density Score: {rr.density_score:.0f})."
        ))

    # Rapid Increase Rule
    if rr.density_change_score >= 50.0:
        recs.append(Recommendation(
            timestamp=t,
            zone_id=zid,
            priority="HIGH",
            action="Monitor Access Pathways & Prepare Secondary Dispersal Routes",
            reason=f"Rapid crowd concentration detected in Zone {zid}."
        ))

    # Counter-flow Rule
    if rr.counterflow_score >= 50.0:
        recs.append(Recommendation(
            timestamp=t,
            zone_id=zid,
            priority="MEDIUM",
            action="Deploy Public Address System / Signage to Direct Crowd Flow",
            reason=f"Significant opposite-direction counter-flow detected in Zone {zid}."
        ))

    # Abnormal Movement Rule
    if rr.movement_score >= 50.0:
        recs.append(Recommendation(
            timestamp=t,
            zone_id=zid,
            priority="HIGH",
            action="Dispatch Patrol Unit for Immediate Zone Inspection",
            reason=f"Turbulent or high-velocity crowd movement detected in Zone {zid}."
        ))

    # Acoustic Disturbance Rule
    if rr.audio_score >= 70.0:
        recs.append(Recommendation(
            timestamp=t,
            zone_id=zid,
            priority="MEDIUM",
            action="Verify Environmental Sound Sources & Check for Sudden Disturbances",
            reason=f"Sudden acoustic energy spike recorded in Zone {zid}."
        ))

    # Safe default if no high factors
    if not recs:
        recs.append(Recommendation(
            timestamp=t,
            zone_id=zid,
            priority="LOW",
            action="Maintain Routine Monitoring",
            reason="Zone operating within safe threshold boundaries."
        ))

    return recs
