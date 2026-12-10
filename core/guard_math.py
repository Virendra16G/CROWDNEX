"""Shared security guard allocation math: manual overrides, minimum guarantees, and largest-remainder rounding."""
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def standardize_zone_telemetry(raw: Any) -> Dict[str, Any]:
    """
    Normalizes heterogeneous zone risk/telemetry payloads (dicts or RiskRecord objects)
    into standard keys:
    - risk_score (0-100)
    - risk_level ('SAFE' | 'WARNING' | 'HIGH RISK' | 'CRITICAL')
    - people_count (accepts aliases current_people / peak_people)
    - utilization (accepts alias peak_utilization, or density_score fallback)
    - abnormal_movement_score (accepts alias abnormal_score, or movement_score fallback)
    - counterflow_ratio (accepts counterflow_score / 100 fallback)
    - has_explicit_people (whether people count was explicitly present)
    """
    if raw is None:
        return {
            "risk_score": 0.0,
            "risk_level": "SAFE",
            "people_count": 0,
            "utilization": 0.0,
            "abnormal_movement_score": 0.0,
            "counterflow_ratio": 0.0,
            "has_explicit_people": True,
        }

    risk_score = float(_get_field(raw, "risk_score", 0.0) or 0.0)
    risk_level = str(_get_field(raw, "risk_level", "SAFE") or "SAFE").upper()

    # Standardized people_count with aliases
    has_explicit_people = False
    people_val = None
    for k in ("people_count", "peak_people", "current_people"):
        val = _get_field(raw, k, None)
        if val is not None:
            people_val = int(max(0, round(float(val))))
            has_explicit_people = True
            break
    if people_val is None:
        people_val = 0

    # Standardized utilization with aliases
    util_val = None
    for k in ("utilization", "peak_utilization", "utilization_pct"):
        val = _get_field(raw, k, None)
        if val is not None:
            util_val = max(0.0, float(val))
            break
    if util_val is None:
        den_score = float(_get_field(raw, "density_score", 0.0) or 0.0)
        util_val = den_score

    # Standardized abnormal_movement_score with aliases
    abn_val = None
    for k in ("abnormal_movement_score", "abnormal_score"):
        val = _get_field(raw, k, None)
        if val is not None:
            abn_val = max(0.0, float(val))
            break
    if abn_val is None:
        abn_val = max(0.0, float(_get_field(raw, "movement_score", 0.0) or 0.0))

    # Counterflow ratio
    cf_ratio = _get_field(raw, "counterflow_ratio", None)
    if cf_ratio is not None:
        cf_val = max(0.0, float(cf_ratio))
    else:
        cf_score = float(_get_field(raw, "counterflow_score", 0.0) or 0.0)
        cf_val = max(0.0, min(1.0, cf_score / 100.0))

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "people_count": people_val,
        "utilization": util_val,
        "abnormal_movement_score": abn_val,
        "counterflow_ratio": cf_val,
        "has_explicit_people": has_explicit_people,
    }


def largest_remainder_distribute(
    budget: int,
    weights: Dict[str, float],
    tie_breakers: Optional[Dict[str, Tuple[float, ...]]] = None,
) -> Dict[str, int]:
    """
    Distributes `budget` integer units across keys proportionally to `weights`
    using Hamilton / largest-remainder rounding so sum(result.values()) == budget.
    """
    keys = list(weights.keys())
    if not keys or budget <= 0:
        return {k: 0 for k in keys}

    clean_w = {k: max(0.0, float(weights[k])) for k in keys}
    total_w = sum(clean_w.values())
    if total_w <= 0.0:
        clean_w = {k: 1.0 for k in keys}
        total_w = float(len(keys))

    alloc: Dict[str, int] = {}
    remainders: Dict[str, float] = {}
    allocated = 0
    for k in keys:
        exact = (clean_w[k] / total_w) * float(budget)
        fl = int(exact)
        alloc[k] = fl
        allocated += fl
        remainders[k] = exact - fl

    leftover = budget - allocated
    if leftover > 0:
        # Sort by remainder desc, then weight desc, then caller tie-breaker desc, then zone_id asc
        order = sorted(
            keys,
            key=lambda k: (
                round(remainders[k], 12),
                clean_w[k],
                tie_breakers.get(k, ()) if tie_breakers else (),
            ),
            reverse=True,
        )
        for i in range(leftover):
            alloc[order[i % len(order)]] += 1

    return alloc


def compute_operational_weight(
    telemetry: Dict[str, Any],
    priority: float = 2.0,
) -> float:
    """Computes risk-and-crowd operational weight incorporating abnormal movement & counterflow."""
    risk_score = float(telemetry.get("risk_score", 0.0))
    risk_level = str(telemetry.get("risk_level", "SAFE")).upper()
    people = int(telemetry.get("people_count", 0))
    util = float(telemetry.get("utilization", 0.0))
    abnormal = float(telemetry.get("abnormal_movement_score", 0.0))
    cf_pct = float(telemetry.get("counterflow_ratio", 0.0)) * 100.0
    prio = max(1.0, float(priority))

    base_w = (
        risk_score * 0.42
        + util * 0.25
        + min(60.0, float(people)) * 0.13
        + abnormal * 0.10
        + cf_pct * 0.10
    )

    if risk_level == "CRITICAL":
        mult = 4.0 * prio
    elif risk_level == "HIGH RISK":
        mult = 2.5 * prio
    elif risk_level == "WARNING":
        mult = 1.4 * prio
    else:
        mult = 1.0 * (0.8 + 0.2 * prio)

    return max(0.5, base_w * mult)


def compute_zone_required_guard_count(zone: Any, std_telemetry: Dict[str, Any]) -> int:
    """
    Computes the unconstrained operational guard requirement for a zone based on:
    - configured minimum_guards
    - risk_level (CRITICAL +3, HIGH RISK +2, WARNING +1, SAFE +0)
    - severe crowd utilization (>=85% adds +1, >=100% adds +2)
    """
    min_g = max(1, int(_get_field(zone, "minimum_guards", 1) or 1))
    risk_level = str((std_telemetry or {}).get("risk_level", "SAFE") or "SAFE").upper()
    util = float((std_telemetry or {}).get("utilization", 0.0) or 0.0)
    extra = 0
    if risk_level == "CRITICAL":
        extra += 3
    elif risk_level == "HIGH RISK":
        extra += 2
    elif risk_level == "WARNING":
        extra += 1
    if util >= 100.0:
        extra += 2
    elif util >= 85.0:
        extra += 1
    return min_g + extra


def compute_guard_distribution(
    zones: Sequence[Any],
    telemetry_by_zone: Dict[str, Any],
    total_guards: int,
    manual_overrides: Optional[Dict[str, int]] = None,
    hold_reserve_when_idle: bool = True,
) -> Dict[str, Any]:
    """
    Unified guard distribution engine:
    1. Respects manual overrides / locked zone assignments first (clamped deterministically if > total_guards).
    2. Enforces `minimum_guards` on unlocked zones (scaled down deterministically via largest-remainder if budget < sum(minimums)).
    3. When all unlocked zones are SAFE with 0 people (idle), keeps remaining extra guards in `unallocated_guards` reserve.
    4. Otherwise distributes remaining budget proportionally across unlocked zones via largest-remainder rounding.
    Guarantees: sum(allocations.values()) + unallocated_guards == max(0, total_guards).
    """
    total_budget = max(0, int(total_guards))
    zone_list = list(zones or [])
    if not zone_list or total_budget == 0:
        empty_alloc = {str(_get_field(z, "id", _get_field(z, "zone_id"))): 0 for z in zone_list}
        return {
            "allocations": empty_alloc,
            "total_guards": total_budget,
            "allocated_guards": 0,
            "unallocated_guards": total_budget,
            "standardized_telemetry": {},
            "locked_zones": set(),
        }

    zone_meta: List[Dict[str, Any]] = []
    std_telemetry: Dict[str, Dict[str, Any]] = {}
    for z in zone_list:
        zid = str(_get_field(z, "id", _get_field(z, "zone_id")))
        min_g = max(0, int(_get_field(z, "minimum_guards", 1) or 0))
        prio = max(1.0, float(_get_field(z, "priority", 2) or 1.0))
        raw_t = telemetry_by_zone.get(zid) if telemetry_by_zone else None
        # Also fall back to inline telemetry fields on `z` itself (e.g. /api/video/allocate_guards)
        if raw_t is None or (
            isinstance(raw_t, dict)
            and "risk_score" not in raw_t
            and "people_count" not in raw_t
            and "peak_people" not in raw_t
        ):
            raw_t = z if isinstance(z, dict) and ("risk_score" in z or "people_count" in z) else raw_t
        t_std = standardize_zone_telemetry(raw_t)
        std_telemetry[zid] = t_std
        zone_meta.append({"id": zid, "minimum_guards": min_g, "priority": prio})

    valid_ids = {m["id"] for m in zone_meta}
    overrides: Dict[str, int] = {}
    if manual_overrides:
        for zid, cnt in manual_overrides.items():
            if zid in valid_ids and cnt is not None:
                overrides[zid] = max(0, int(cnt))
    for z in zone_list:
        zid = str(_get_field(z, "id", _get_field(z, "zone_id")))
        ov_inline = _get_field(z, "manual_override_guards", None)
        if ov_inline is not None and zid not in overrides:
            overrides[zid] = max(0, int(ov_inline))

    allocations: Dict[str, int] = {m["id"]: 0 for m in zone_meta}
    locked_zones = set(overrides.keys())

    # Step 1: Apply locked manual overrides (scale down only if overrides alone exceed total_budget)
    override_sum = sum(overrides.values())
    if override_sum > 0:
        if override_sum <= total_budget:
            for zid, cnt in overrides.items():
                allocations[zid] = cnt
            remaining = total_budget - override_sum
        else:
            ov_weights = {zid: float(max(1, cnt)) for zid, cnt in overrides.items()}
            scaled_ov = largest_remainder_distribute(total_budget, ov_weights)
            for zid, cnt in scaled_ov.items():
                allocations[zid] = cnt
            remaining = 0
    else:
        remaining = total_budget

    unlocked_meta = [m for m in zone_meta if m["id"] not in locked_zones]
    if not unlocked_meta or remaining <= 0:
        allocated_sum = sum(allocations.values())
        return {
            "allocations": allocations,
            "total_guards": total_budget,
            "allocated_guards": allocated_sum,
            "unallocated_guards": max(0, total_budget - allocated_sum),
            "standardized_telemetry": std_telemetry,
            "locked_zones": locked_zones,
        }

    # Step 2: Enforce minimum_guards across unlocked zones
    op_weights: Dict[str, float] = {
        m["id"]: compute_operational_weight(std_telemetry[m["id"]], m["priority"])
        for m in unlocked_meta
    }
    risk_rank_map = {"CRITICAL": 4.0, "HIGH RISK": 3.0, "WARNING": 2.0, "SAFE": 1.0}
    tie_breakers: Dict[str, Tuple[float, ...]] = {
        m["id"]: (
            risk_rank_map.get(std_telemetry[m["id"]]["risk_level"], 1.0),
            std_telemetry[m["id"]]["risk_score"],
            m["priority"],
            float(std_telemetry[m["id"]]["people_count"]),
        )
        for m in unlocked_meta
    }

    min_sum = sum(m["minimum_guards"] for m in unlocked_meta)
    if remaining < min_sum:
        # Budget < sum of minimums: scale down deterministically proportional to minimum_guards
        min_weights = {
            m["id"]: float(m["minimum_guards"]) * (1.0 + 1e-3 * op_weights[m["id"]])
            for m in unlocked_meta
        }
        scaled_mins = largest_remainder_distribute(remaining, min_weights, tie_breakers=tie_breakers)
        for zid, cnt in scaled_mins.items():
            allocations[zid] += cnt
        remaining = 0
    else:
        for m in unlocked_meta:
            allocations[m["id"]] += m["minimum_guards"]
        remaining -= min_sum

    # Step 3: Check idle reserve condition (all unlocked zones SAFE with 0 people & no active risk)
    if remaining > 0:
        all_idle_safe = hold_reserve_when_idle and all(
            std_telemetry[m["id"]]["risk_level"] == "SAFE"
            and std_telemetry[m["id"]]["people_count"] == 0
            and (
                # When telemetry comes from RiskRecord without explicit people_count, check score == 0
                (std_telemetry[m["id"]]["has_explicit_people"] and std_telemetry[m["id"]]["risk_score"] < 15.0)
                or (not std_telemetry[m["id"]]["has_explicit_people"] and std_telemetry[m["id"]]["risk_score"] <= 0.0)
            )
            and std_telemetry[m["id"]]["abnormal_movement_score"] <= 0.0
            and std_telemetry[m["id"]]["counterflow_ratio"] <= 0.0
            for m in unlocked_meta
        )
        if not all_idle_safe:
            extra_alloc = largest_remainder_distribute(remaining, op_weights, tie_breakers=tie_breakers)
            for zid, extra in extra_alloc.items():
                allocations[zid] += extra

    allocated_sum = sum(allocations.values())
    unallocated = max(0, total_budget - allocated_sum)

    return {
        "allocations": allocations,
        "total_guards": total_budget,
        "allocated_guards": allocated_sum,
        "unallocated_guards": unallocated,
        "standardized_telemetry": std_telemetry,
        "locked_zones": locked_zones,
    }
