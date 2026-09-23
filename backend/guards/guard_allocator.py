from typing import List, Dict, Optional

class RealtimeGuardAllocator:
    """
    Dynamic Proportional Guard Allocation Engine.
    - Strictly obeys the Admin's available guard budget (NEVER exceeds total_guards).
    - Dynamically recalculates allocations based on people count, capacity utilization,
      risk score, counter-flow, and abnormal movement.
    - If a zone becomes CRITICAL, guards are dynamically shifted from SAFE zones (which can go to 0).
    - Tracks previous allocations and emits human-readable reallocation explanations.
    """

    def __init__(self):
        self.previous_allocations: Dict[str, int] = {}
        self.previous_worst_zone: Optional[str] = None
        self.reallocation_reason: str = "Initial guard deployment active."

    def allocate(
        self,
        zones: List[Dict],
        zone_risks: Dict[str, Dict],
        total_guards: int = 10
    ) -> Dict:
        if not zones or total_guards <= 0:
            return {
                "total_available_guards": total_guards,
                "total_guards": total_guards,
                "allocated_guards": 0,
                "assigned_guards": 0,
                "unallocated_guards": max(0, total_guards),
                "unassigned_guards": max(0, total_guards),
                "reallocation_reason": "No guards or zones available.",
                "allocations": []
            }

        # Step 1: Calculate dynamic operational weight for each zone
        weights: Dict[str, float] = {}
        total_weight = 0.0

        for z in zones:
            zid = z["id"]
            risk_info = zone_risks.get(zid, {})
            risk_score = float(risk_info.get("risk_score", 0.0))
            risk_level = risk_info.get("risk_level", "SAFE")
            people = int(risk_info.get("people_count", 0))
            util = float(risk_info.get("utilization", 0.0))
            cf_ratio = float(risk_info.get("counterflow_ratio", 0.0))
            abnormal = float(risk_info.get("abnormal_movement_score", 0.0))
            priority = float(z.get("priority", 2))

            # Base component from risk score, utilization, and crowd size
            base_w = (risk_score * 0.45) + (util * 0.30) + (min(50, people) * 0.15) + (cf_ratio * 100 * 0.10)

            # Severity multiplier
            if risk_level == "CRITICAL":
                multiplier = 4.0 * priority
            elif risk_level == "HIGH RISK":
                multiplier = 2.5 * priority
            elif risk_level == "WARNING":
                multiplier = 1.4 * priority
            else:
                multiplier = 1.0

            w = max(1.0, base_w * multiplier)
            weights[zid] = w
            total_weight += w

        # Step 2: Distribute total_guards proportionally
        allocations: Dict[str, int] = {z["id"]: 0 for z in zones}
        
        if total_weight > 0 and total_guards > 0:
            exact_shares = {zid: (w / total_weight) * total_guards for zid, w in weights.items()}
            
            # Floor assignment
            allocated_sum = 0
            remainders = {}
            for zid, share in exact_shares.items():
                fl = int(share)
                allocations[zid] = fl
                allocated_sum += fl
                remainders[zid] = share - fl

            # Distribute leftover guards by highest remainder
            leftover = total_guards - allocated_sum
            sorted_remainders = sorted(remainders.items(), key=lambda item: (item[1], weights[item[0]]), reverse=True)
            for i in range(min(leftover, len(sorted_remainders))):
                zid = sorted_remainders[i][0]
                allocations[zid] += 1
                allocated_sum += 1

        # Strict safety check: allocation must NEVER exceed total_guards
        allocated_total = sum(allocations.values())
        while allocated_total > total_guards:
            max_zid = max(allocations.keys(), key=lambda k: allocations[k])
            allocations[max_zid] -= 1
            allocated_total -= 1

        unallocated = max(0, total_guards - allocated_total)

        # Step 3: Detect significant reallocation changes & generate explanation
        crit_zones = [z["id"] for z in zones if zone_risks.get(z["id"], {}).get("risk_level") == "CRITICAL"]
        if crit_zones:
            worst_z = crit_zones[0]
            curr_alloc = allocations.get(worst_z, 0)
            prev_alloc = self.previous_allocations.get(worst_z, 0)
            if curr_alloc > prev_alloc:
                self.reallocation_reason = f"Guard allocation updated: {worst_z} reinforced to {curr_alloc} guards due to CRITICAL risk."
        elif self.previous_allocations != allocations:
            self.reallocation_reason = "Dynamic guard reallocation balanced across facility sectors."

        self.previous_allocations = allocations.copy()

        # Step 4: Build formatted telemetry records
        result_list = []
        for z in zones:
            zid = z["id"]
            r_info = zone_risks.get(zid, {})
            result_list.append({
                "zone_id": zid,
                "zone_name": z.get("name", zid),
                "risk_level": r_info.get("risk_level", "SAFE"),
                "risk_score": r_info.get("risk_score", 0.0),
                "people_count": r_info.get("people_count", 0),
                "utilization": r_info.get("utilization", 0.0),
                "minimum_guards": int(z.get("minimum_guards", 1)),
                "recommended_guards": allocations.get(zid, 0),
                "allocated_guards": allocations.get(zid, 0),
                "guards": allocations.get(zid, 0),
                "priority": z.get("priority", 2)
            })

        return {
            "total_available_guards": total_guards,
            "total_guards": total_guards,
            "allocated_guards": allocated_total,
            "assigned_guards": allocated_total,
            "unallocated_guards": unallocated,
            "unassigned_guards": unallocated,
            "reallocation_reason": self.reallocation_reason,
            "allocations": result_list
        }

