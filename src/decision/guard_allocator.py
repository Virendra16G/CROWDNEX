from typing import Dict, List, Optional

from core.guard_math import compute_guard_distribution
from src.database.models import Guard, RiskRecord, Zone


def allocate_guards(
    zones: List[Zone],
    guards: List[Guard],
    risk_records: Dict[str, RiskRecord],
    total_guards: int = 20,
    hold_reserve_when_idle: bool = True,
) -> Dict:
    """
    Dynamic Security Guard Allocation Algorithm powered by core.guard_math.
    Respects manual overrides, enforces minimum_guards first, and distributes
    remaining guards via largest-remainder rounding so allocated + reserve == total_guards.
    """
    budget = max(0, int(total_guards))
    if not zones:
        return {
            "allocation": {},
            "total_guards": budget,
            "allocated_guards": 0,
            "assigned_guards": 0,
            "unallocated_guards": budget,
            "unassigned_guards": budget,
            "zone_metrics": [],
        }

    # Aggregate explicit manual overrides per zone from Guard objects
    manual_overrides: Dict[str, int] = {}
    for g in guards or []:
        if g.manual_override and g.assigned_zone:
            manual_overrides[g.assigned_zone] = manual_overrides.get(g.assigned_zone, 0) + 1

    dist = compute_guard_distribution(
        zones=zones,
        telemetry_by_zone=risk_records or {},
        total_guards=budget,
        manual_overrides=manual_overrides,
        hold_reserve_when_idle=hold_reserve_when_idle,
    )
    allocation = dist["allocations"]
    std_tel = dist["standardized_telemetry"]
    locked_zones = dist["locked_zones"]
    allocated_total = dist["allocated_guards"]
    unallocated_reserve = dist["unallocated_guards"]

    zone_metrics = []
    total_assigned = 0
    for z in zones:
        t_std = std_tel.get(z.id, {})
        r_score = float(t_std.get("risk_score", 0.0))
        r_level = str(t_std.get("risk_level", "SAFE"))
        rec_count = int(allocation.get(z.id, 0))
        curr_count = sum(1 for g in (guards or []) if g.assigned_zone == z.id)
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
            "has_override": z.id in locked_zones,
        })

    return {
        "allocation": allocation,
        "total_guards": budget,
        "allocated_guards": allocated_total,
        "assigned_guards": total_assigned,
        "unallocated_guards": unallocated_reserve,
        "unassigned_guards": max(0, budget - total_assigned),
        "reserve_guards": unallocated_reserve,
        "zone_metrics": zone_metrics,
    }
