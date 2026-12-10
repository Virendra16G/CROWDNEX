import time
from typing import Dict, Optional, Tuple
from src.database.models import RiskRecord, RecoveryRecord
from src.database.db import DatabaseManager
from src.utils.logger import logger


class RecoveryMonitor:
    """
    Continuous Monitoring & Recovery Verification Engine.
    Enforces continuous stability hysteresis buffer (e.g. 30s) before transitioning
    zones from elevated/critical risk back to SAFE state.

    Uses `latched_high_risk` per zone so gradual dispersal passing through
    WARNING (HIGH RISK/CRITICAL -> WARNING -> SAFE) never bypasses the 30s RECOVERY gate.
    """

    def __init__(self, db: DatabaseManager, required_stable_seconds: float = 30.0, recovery_threshold: float = 25.0):
        self.db = db
        self.required_stable_seconds = float(required_stable_seconds)
        self.recovery_threshold = float(recovery_threshold)
        # {zone_id: {"state": str, "rec_id": Optional[int], "start_time": float, "previous_risk": str, "latched_high_risk": bool, "latched_from": str}}
        self.zone_states: Dict[str, Dict] = {}

    def update_zone(self, rr: RiskRecord, now: Optional[float] = None) -> Tuple[str, str, float]:
        """
        Evaluates risk record against the 5-state recovery machine.
        `now`: optional monotonic/epoch timestamp in seconds for deterministic testing.
        Returns: (current_effective_level, recovery_status_message, recovery_progress_pct)
        """
        zid = rr.zone_id
        score = float(rr.risk_score)
        raw_level = str(rr.risk_level)
        ts = float(now) if now is not None else time.time()

        if zid not in self.zone_states:
            is_elevated = raw_level in ("HIGH RISK", "CRITICAL")
            self.zone_states[zid] = {
                "state": raw_level,
                "rec_id": None,
                "start_time": 0.0,
                "previous_risk": raw_level,
                "latched_high_risk": is_elevated,
                "latched_from": raw_level if is_elevated else "",
            }

        state_data = self.zone_states[zid]
        current_state = state_data["state"]

        # Latch whenever a zone reaches HIGH RISK or CRITICAL
        if raw_level in ("HIGH RISK", "CRITICAL"):
            state_data["latched_high_risk"] = True
            state_data["latched_from"] = raw_level

        # Case 1: Currently in RECOVERY state
        if current_state == "RECOVERY":
            if score >= self.recovery_threshold:
                # Risk spiked (>= recovery_threshold) during recovery! Cancel timer, KEEP latch!
                logger.warning(f"Zone {zid} recovery cancelled due to risk spike ({score:.1f}).")
                if state_data["rec_id"]:
                    self.db.update_recovery_record(
                        record_id=state_data["rec_id"],
                        status="CANCELLED",
                        end_time=time.strftime("%Y-%m-%d %H:%M:%S"),
                        stable_seconds=max(0.0, ts - state_data["start_time"]),
                        final_risk=raw_level,
                    )
                self.db.log_event("RECOVERY", zid, f"Recovery cancelled due to risk spike to {raw_level}.")
                state_data["state"] = raw_level
                state_data["rec_id"] = None
                state_data["start_time"] = 0.0
                state_data["previous_risk"] = raw_level
                # latched_high_risk stays True until a full uninterrupted stable period completes!
                return raw_level, f"Recovery cancelled: risk spiked to {raw_level}", 0.0

            elapsed = max(0.0, ts - state_data["start_time"])
            req_secs = max(1e-6, float(self.required_stable_seconds))
            progress = min(100.0, (elapsed / req_secs) * 100.0)

            if elapsed >= self.required_stable_seconds:
                # RECOVERY VERIFIED! Clear latch and transition to SAFE.
                logger.info(f"Zone {zid} RECOVERY VERIFIED! Transitioning to SAFE state.")
                if state_data["rec_id"]:
                    self.db.update_recovery_record(
                        record_id=state_data["rec_id"],
                        status="VERIFIED",
                        end_time=time.strftime("%Y-%m-%d %H:%M:%S"),
                        stable_seconds=elapsed,
                        final_risk="SAFE",
                    )
                self.db.log_event("RECOVERY", zid, "Recovery verified. Zone returned to SAFE state.")
                state_data["state"] = "SAFE"
                state_data["rec_id"] = None
                state_data["start_time"] = 0.0
                state_data["latched_high_risk"] = False
                state_data["latched_from"] = ""
                state_data["previous_risk"] = "SAFE"
                return "SAFE", "RECOVERY VERIFIED: Safe conditions restored", 100.0

            return "RECOVERY", f"Recovery in progress ({elapsed:.0f}/{self.required_stable_seconds:.0f}s stable)", progress

        # Case 2: Previously latched HIGH RISK / CRITICAL (even if passing through WARNING) drops < threshold
        if (current_state in ("HIGH RISK", "CRITICAL") or state_data.get("latched_high_risk")) and score < self.recovery_threshold:
            prev_elevated = state_data.get("latched_from") or current_state
            logger.info(f"Zone {zid} transitioning from {current_state} (latched from {prev_elevated}) to RECOVERY.")
            rec_id = self.db.add_recovery_record(RecoveryRecord(
                zone_id=zid,
                start_time=time.strftime("%Y-%m-%d %H:%M:%S"),
                previous_risk=prev_elevated,
                final_risk="IN_PROGRESS",
                status="IN_PROGRESS",
            ))
            self.db.log_event("RECOVERY", zid, f"Zone entered RECOVERY verification from {prev_elevated}.")
            state_data["state"] = "RECOVERY"
            state_data["rec_id"] = rec_id
            state_data["start_time"] = ts
            state_data["previous_risk"] = prev_elevated
            state_data["latched_high_risk"] = True
            return "RECOVERY", f"Entering recovery verification ({self.required_stable_seconds:.0f}s stability required)", 0.0

        # Case 3: Normal state updates (note: latched_high_risk persists across intermediate WARNING steps)
        state_data["state"] = raw_level
        state_data["previous_risk"] = raw_level
        return raw_level, "Normal monitoring state", 0.0
