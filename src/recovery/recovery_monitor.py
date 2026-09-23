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
    """

    def __init__(self, db: DatabaseManager, required_stable_seconds: float = 30.0, recovery_threshold: float = 25.0):
        self.db = db
        self.required_stable_seconds = required_stable_seconds
        self.recovery_threshold = recovery_threshold
        # {zone_id: {"state": "SAFE", "rec_id": int, "start_time": float, "previous_risk": str}}
        self.zone_states: Dict[str, Dict] = {}

    def update_zone(self, rr: RiskRecord) -> Tuple[str, str, float]:
        """
        Evaluates risk record against state machine.
        Returns: (current_effective_level, recovery_status_message, recovery_progress_pct)
        """
        zid = rr.zone_id
        score = rr.risk_score
        raw_level = rr.risk_level
        now = time.time()

        if zid not in self.zone_states:
            self.zone_states[zid] = {
                "state": raw_level,
                "rec_id": None,
                "start_time": 0.0,
                "previous_risk": raw_level
            }

        state_data = self.zone_states[zid]
        current_state = state_data["state"]

        # Case 1: Currently in RECOVERY state
        if current_state == "RECOVERY":
            if score >= self.recovery_threshold:
                # Risk spiked during recovery! Cancel recovery.
                logger.warning(f"Zone {zid} recovery cancelled due to risk spike ({score:.1f}).")
                if state_data["rec_id"]:
                    self.db.update_recovery_record(
                        record_id=state_data["rec_id"],
                        status="CANCELLED",
                        end_time=time.strftime("%Y-%m-%d %H:%M:%S"),
                        stable_seconds=now - state_data["start_time"],
                        final_risk=raw_level
                    )
                self.db.log_event("RECOVERY", zid, f"Recovery cancelled due to risk spike to {raw_level}.")
                state_data["state"] = raw_level
                state_data["rec_id"] = None
                return raw_level, f"Recovery cancelled: risk spiked to {raw_level}", 0.0

            elapsed = now - state_data["start_time"]
            progress = min(100.0, (elapsed / self.required_stable_seconds) * 100.0)

            if elapsed >= self.required_stable_seconds:
                # RECOVERY VERIFIED! Transition to SAFE.
                logger.info(f"Zone {zid} RECOVERY VERIFIED! Transitioning to SAFE state.")
                if state_data["rec_id"]:
                    self.db.update_recovery_record(
                        record_id=state_data["rec_id"],
                        status="VERIFIED",
                        end_time=time.strftime("%Y-%m-%d %H:%M:%S"),
                        stable_seconds=elapsed,
                        final_risk="SAFE"
                    )
                self.db.log_event("RECOVERY", zid, "Recovery verified. Zone returned to SAFE state.")
                state_data["state"] = "SAFE"
                state_data["rec_id"] = None
                return "SAFE", "RECOVERY VERIFIED: Safe conditions restored", 100.0

            return "RECOVERY", f"Recovery in progress ({elapsed:.0f}/{self.required_stable_seconds:.0f}s stable)", progress

        # Case 2: Transition from HIGH RISK or CRITICAL down to low risk (< threshold)
        if current_state in ["HIGH RISK", "CRITICAL"] and score < self.recovery_threshold:
            logger.info(f"Zone {zid} transitioning from {current_state} to RECOVERY.")
            rec_id = self.db.add_recovery_record(RecoveryRecord(
                zone_id=zid,
                start_time=time.strftime("%Y-%m-%d %H:%M:%S"),
                previous_risk=current_state,
                final_risk="IN_PROGRESS",
                status="IN_PROGRESS"
            ))
            self.db.log_event("RECOVERY", zid, f"Zone entered RECOVERY verification from {current_state}.")
            state_data["state"] = "RECOVERY"
            state_data["rec_id"] = rec_id
            state_data["start_time"] = now
            state_data["previous_risk"] = current_state
            return "RECOVERY", f"Entering recovery verification ({self.required_stable_seconds:.0f}s stability required)", 0.0

        # Case 3: Normal state updates
        state_data["state"] = raw_level
        state_data["previous_risk"] = raw_level
        return raw_level, "Normal monitoring state", 0.0
