from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime

class ActionChangeTracker:
    """
    Tracks live camera recommended action state.
    Ensures primary action DOES NOT change every frame.
    Logs an audit trail whenever an action meaningfully updates.
    """
    def __init__(self, debounce_cooldown: float = 8.0, cooldown_seconds: Optional[float] = None):
        self.current_action: Optional[Dict[str, Any]] = None
        self.last_change_time: float = 0.0
        self.debounce_cooldown: float = cooldown_seconds if cooldown_seconds is not None else debounce_cooldown
        self.action_history: List[Dict[str, Any]] = []

    def reset(self):
        self.current_action = None
        self.last_change_time = 0.0
        self.action_history.clear()

    def get_stable_action(self) -> Optional[Dict[str, Any]]:
        return self.current_action

    def update(self, action_or_zones: Any, time_or_risk: Any = None) -> Dict[str, Any]:
        """
        Versatile update method:
        Accepts (new_top_action: dict, current_time: float)
        OR (zone_evals: list, fac_risk: dict)
        Returns active stable action dict.
        """
        import time
        now = time.time()

        if isinstance(action_or_zones, list):
            # Zone evaluations list
            cats = self._categorize_static(action_or_zones)
            new_top_action = cats["top_action"]
            current_time = now
        elif isinstance(action_or_zones, dict):
            new_top_action = action_or_zones
            current_time = float(time_or_risk) if isinstance(time_or_risk, (int, float)) else now
        else:
            return self.current_action or {
                "action": "Maintain Standard Visual Surveillance",
                "priority": "NORMAL",
                "reason": "Normal operations",
                "zone": "All Sectors"
            }

        if self.current_action is None:
            self.current_action = new_top_action
            self.last_change_time = current_time
            self.action_history.insert(0, {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "previous_action": "System Standby",
                "new_action": new_top_action["action"],
                "zone": new_top_action.get("zone", "All"),
                "priority": new_top_action.get("priority", "NORMAL"),
                "reason": new_top_action.get("reason", "Initial baseline state")
            })
            return self.current_action

        # Check if meaningful change occurred
        prev_act = self.current_action.get("action", "")
        prev_prio = self.current_action.get("priority", "NORMAL")
        prev_zone = self.current_action.get("zone", "")

        new_act = new_top_action.get("action", "")
        new_prio = new_top_action.get("priority", "NORMAL")
        new_zone = new_top_action.get("zone", "")

        is_escalation = (new_prio in ["IMMEDIATE", "URGENT"] and prev_prio not in ["IMMEDIATE", "URGENT"]) or \
                        (new_prio == "HIGH PRIORITY" and prev_prio in ["MONITORING", "PREVENTIVE", "NORMAL", "LOW"])
        
        is_action_diff = (new_act != prev_act or new_zone != prev_zone)
        cooldown_met = (current_time - self.last_change_time) >= self.debounce_cooldown

        if is_escalation or (is_action_diff and cooldown_met):
            base_reason = new_top_action.get("reason", "")
            if is_escalation:
                reason_text = f"CRITICAL escalation to {new_prio} in {new_zone}: {base_reason}"
            else:
                reason_text = base_reason or f"Action transitioned to {new_act} ({new_prio})"
            self.action_history.insert(0, {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "previous_action": prev_act,
                "new_action": new_act,
                "zone": new_zone,
                "priority": new_prio,
                "reason": reason_text
            })
            if len(self.action_history) > 50:
                self.action_history.pop()

            self.current_action = new_top_action
            self.last_change_time = current_time

        return self.current_action

    def _categorize_static(self, zone_evals: List[Dict]) -> Dict[str, Any]:
        engine = RealtimeRecommendationEngine()
        return engine.generate_categorized_recommendations(zone_evals)

    def get_history(self, limit: int = 25) -> List[Dict[str, Any]]:
        return self.action_history[:limit]


class RealtimeRecommendationEngine:
    """
    Generates structured, categorized recommendations:
    - IMMEDIATE
    - HIGH PRIORITY
    - MONITORING
    - PREVENTIVE
    Also maintains live ActionChangeTracker for stable non-jittering watcher guidance.
    """

    def __init__(self):
        self.live_tracker = ActionChangeTracker(debounce_cooldown=8.0)

    def get_action_change_history(self, limit: int = 25) -> List[Dict[str, Any]]:
        return self.live_tracker.get_history(limit)

    def get_stable_action(self) -> Optional[Dict[str, Any]]:
        return self.live_tracker.get_stable_action()

    def generate_categorized_recommendations(self, zone_evals: List[Dict], fac_risk: Optional[Dict] = None) -> Dict[str, Any]:
        """Categorizes actions into Immediate, High Priority, Monitoring, Preventive."""
        immediate = []
        high_priority = []
        monitoring = []
        preventive = []

        rec_id = 1
        top_action = None

        for z in zone_evals:
            zid = z.get("zone_id", "ZONE")
            zname = z.get("zone_name", zid)
            lvl = z.get("risk_level", "SAFE")
            score = float(z.get("risk_score", 0.0) or 0.0)
            den_score = float(z.get("density_score", 0.0) or 0.0)
            util_pct = float(z.get("utilization", z.get("peak_utilization", den_score)) or 0.0)
            cf_score = float(z.get("counterflow_score", 0.0) or 0.0)
            cf_ratio = z.get("counterflow_ratio")
            cf_pct = float(cf_ratio) * 100.0 if cf_ratio is not None else cf_score
            rate_score = float(z.get("density_change_score", 0.0) or 0.0)
            ab_score = float(
                z.get("abnormal_movement_score")
                if z.get("abnormal_movement_score") is not None
                else z.get("abnormal_score", 0.0)
            )
            aud_score = float(z.get("audio_score", 0.0) or 0.0)
            exp_dir = z.get("expected_direction", "designated pathway")

            if lvl == "CRITICAL" or util_pct >= 85.0 or den_score >= 85.0:
                act = {
                    "id": rec_id,
                    "priority": "IMMEDIATE",
                    "action": f"Deploy Emergency Guards to {zname}",
                    "zone": zname,
                    "zone_id": zid,
                    "reason": f"Critical threshold reached ({score:.0f}/100, {util_pct:.0f}% capacity utilization)."
                }
                immediate.append(act)
                if top_action is None:
                    top_action = act
                rec_id += 1

            elif lvl == "HIGH RISK" or util_pct >= 65.0 or den_score >= 65.0:
                act = {
                    "id": rec_id,
                    "priority": "HIGH PRIORITY",
                    "action": f"Throttle Inflow & Open Bypass for {zname}",
                    "zone": zname,
                    "zone_id": zid,
                    "reason": f"High crowd concentration detected ({util_pct:.0f}% capacity reached)."
                }
                high_priority.append(act)
                if top_action is None:
                    top_action = act
                rec_id += 1

            if cf_score >= 35.0 or cf_pct >= 20.0:
                high_priority.append({
                    "id": rec_id,
                    "priority": "HIGH PRIORITY",
                    "action": f"Station Marshals to Guide Flow in {zname}",
                    "zone": zname,
                    "zone_id": zid,
                    "reason": f"Opposing traffic detected ({cf_pct:.0f}% counter-flow). Guide pedestrians toward {exp_dir}."
                })
                rec_id += 1

            if ab_score >= 45.0:
                high_priority.append({
                    "id": rec_id,
                    "priority": "HIGH PRIORITY",
                    "action": f"Investigate Movement Turbulence in {zname}",
                    "zone": zname,
                    "zone_id": zid,
                    "reason": f"Sudden speed variance or directional turbulence observed (score {ab_score:.0f}/100)."
                })
                rec_id += 1

            if rate_score >= 50.0:
                high_priority.append({
                    "id": rec_id,
                    "priority": "HIGH PRIORITY",
                    "action": f"Pre-Position Perimeter Guards at {zname}",
                    "zone": zname,
                    "zone_id": zid,
                    "reason": f"Rapid crowd growth rate detected in {zname} (influx score {rate_score:.0f}/100)."
                })
                rec_id += 1

            if aud_score >= 70.0:
                high_priority.append({
                    "id": rec_id,
                    "priority": "HIGH PRIORITY",
                    "action": f"Verify Acoustic Surge / Panic Alert in {zname}",
                    "zone": zname,
                    "zone_id": zid,
                    "reason": f"Elevated sound intensity detected (audio score {aud_score:.0f}/100)."
                })
                rec_id += 1

            # Standard ongoing monitoring action per zone
            monitoring.append({
                "id": rec_id,
                "priority": "MONITORING",
                "action": f"Maintain Continuous Camera Surveillance on {zname}",
                "zone": zname,
                "zone_id": zid,
                "reason": "Monitor density progression and crowd flow rates."
            })
            rec_id += 1

        # Standard preventive actions
        preventive.append({
            "id": rec_id,
            "priority": "PREVENTIVE",
            "action": "Ensure Emergency Egress Pathways Remain Completely Unobstructed",
            "zone": "All Sectors",
            "zone_id": "ALL",
            "reason": "Prevent choke point formation at exit gates during peak egress."
        })
        rec_id += 1

        preventive.append({
            "id": rec_id,
            "priority": "PREVENTIVE",
            "action": "Hold Reserve Security Personnel on Standby for Rapid Dispatch",
            "zone": "Command Reserve",
            "zone_id": "RESERVE",
            "reason": "Ensure immediate response capability if critical sector spike occurs."
        })

        if top_action is None:
            primary_name = zone_evals[0].get("zone_name", "all sectors") if zone_evals else "all sectors"
            top_action = {
                "id": 1,
                "priority": "MONITORING",
                "action": f"Maintain Standard Visual Surveillance across {primary_name}",
                "zone": primary_name,
                "zone_id": "ALL",
                "reason": "Crowd conditions operating smoothly within safety thresholds."
            }

        return {
            "top_action": top_action,
            "immediate": immediate[:4],
            "high_priority": high_priority[:4],
            "monitoring": monitoring[:5],
            "preventive": preventive[:3]
        }

    def generate_recommendations(self, zone_evals: List[Dict]) -> List[Dict]:
        """Backward-compatible flattened list for WebSocket feed."""
        cat = self.generate_categorized_recommendations(zone_evals)
        flat = []
        flat.extend(cat["immediate"])
        flat.extend(cat["high_priority"])
        flat.extend(cat["monitoring"])
        flat.extend(cat["preventive"])
        return flat[:8]

