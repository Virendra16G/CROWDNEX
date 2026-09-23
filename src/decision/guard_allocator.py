import math
from typing import List, Dict
from src.database.models import Zone, Guard, RiskRecord

def allocate_guards(
    zones: List[Zone],
    guards: List[Guard],
    risk_records: Dict[str, RiskRecord],
    total_guards: int = 20
) -> Dict:
    """
    Dynamic Security Guard Allocation Algorithm.
    Proportionally distributes guards based on zone risk score, priority, and minimum allocation.
    """
    if not zones:
        return {
            "allocation": {},
            "total_guards": total_guards,
            "assigned_guards": 0,
            "unassigned_guards": total_guards,
            "zone_metrics": []
        }

    # Step 1: Check manual overrides
    manual_assignments = {}
    overridden_guards_count = 0
    for g in guards:
        if g.manual_override and g.assigned_zone:
            manual_assignments[g.assigned_zone] = manual_assignments.get(g.assigned_zone, 0) + 1
            overridden_guards_count += 1

    # Step 2: Ensure minimum allocation per zone
    allocation = {}
    min_sum = 0
    for z in zones:
        min_g = z.minimum_guards
        allocation[z.id] = min_g
        min_sum += min_g

    remaining_budget = max(0, total_guards - min_sum)

    # Step 3: Compute risk weights for proportional distribution
    weights = {}
    total_weight = 0.0
    for z in zones:
        rr = risk_records.get(z.id)
        risk_score = rr.risk_score if rr else 0.0
        
        # Priority multiplier
        p_multiplier = float(z.priority)
        if rr and rr.risk_level == "CRITICAL":
            p_multiplier *= 2.5
        elif rr and rr.risk_level == "HIGH RISK":
            p_multiplier *= 1.8

        w = (risk_score + 10.0) * p_multiplier
        weights[z.id] = w
        total_weight += w

    # Step 4: Distribute remaining budget
    if total_weight > 0 and remaining_budget > 0:
        for z in zones:
            prop = weights[z.id] / total_weight
            extra = int(round(prop * remaining_budget))
            allocation[z.id] += extra

    # Ensure total allocated does not exceed total_guards
    allocated_sum = sum(allocation.values())
    while allocated_sum > total_guards:
        # Find zone with lowest priority/risk and reduce 1 guard down to minimum
        reducible = [z.id for z in zones if allocation[z.id] > z.minimum_guards]
        if not reducible:
            break
        min_z = min(reducible, key=lambda zid: weights.get(zid, 0.0))
        allocation[min_z] -= 1
        allocated_sum -= 1

    # Format output telemetry
    zone_metrics = []
    total_assigned = 0

    for z in zones:
        rr = risk_records.get(z.id)
        r_score = rr.risk_score if rr else 0.0
        r_level = rr.risk_level if rr else "SAFE"
        
        rec_count = allocation[z.id]
        
        # Count current guards
        curr_count = sum(1 for g in guards if g.assigned_zone == z.id)
        shortage = max(0, rec_count - curr_count)
        
        total_assigned += curr_count

        zone_metrics.append({
            "zone_id": z.id,
            "zone_name": z.name,
            "risk_level": r_level,
            "risk_score": r_score,
            "minimum_guards": z.minimum_guards,
            "recommended_guards": rec_count,
            "current_guards": curr_count,
            "shortage": shortage,
            "priority": z.priority,
            "has_override": any(g.manual_override and g.assigned_zone == z.id for g in guards)
        })

    return {
        "allocation": allocation,
        "total_guards": total_guards,
        "assigned_guards": total_assigned,
        "unassigned_guards": max(0, total_guards - total_assigned),
        "zone_metrics": zone_metrics
    }
