import time
import threading
from typing import List, Dict, Optional, Any
from datetime import datetime

class ActiveAlert:
    def __init__(self, alert_id: int, zone_id: str, alert_type: str, severity: str, message: str, risk_score: float, peak_val: str = ""):
        self.id: int = alert_id
        self.zone_id: str = zone_id
        self.alert_type: str = alert_type  # "CRITICAL", "HIGH_RISK", "COUNTERFLOW", "ABNORMAL", "AUDIO", "MONITORING_ACTIVE"
        self.severity: str = severity      # "CRITICAL", "HIGH RISK", "WARNING", "INFORMATION"
        self.message: str = message
        self.risk_score: float = risk_score
        self.peak_val: str = peak_val or f"Risk: {risk_score:.0f}/100"
        
        self.start_time: float = time.time()
        self.last_seen: float = time.time()
        self.duration_seconds: float = 0.0
        self.status: str = "ACTIVE"  # "ACTIVE", "RESOLVED"
        self.start_time_str: str = datetime.now().strftime("%H:%M:%S")
        self.end_time_str: str = self.start_time_str

    def update(self, message: str, risk_score: float, peak_val: str = ""):
        now = time.time()
        self.last_seen = now
        self.duration_seconds = max(0.0, now - self.start_time)
        self.end_time_str = datetime.now().strftime("%H:%M:%S")
        self.message = message
        if risk_score > self.risk_score:
            self.risk_score = risk_score
        if peak_val:
            self.peak_val = peak_val

    def to_dict(self) -> Dict:
        now = time.time()
        dur = int(max(1.0, now - self.start_time)) if self.status == "ACTIVE" else int(max(1.0, self.duration_seconds))
        return {
            "id": self.id,
            "zone_id": self.zone_id,
            "zone": self.zone_id,
            "alert_type": self.alert_type,
            "event_type": self.alert_type.replace("_", " "),
            "title": self.alert_type.replace("_", " "),
            "severity": self.severity,
            "message": self.message,
            "reason": self.message,
            "risk_score": round(self.risk_score, 1),
            "peak_val": self.peak_val,
            "peak_value": self.peak_val,
            "start_time": self.start_time_str,
            "start_time_str": self.start_time_str,
            "end_time": self.end_time_str,
            "end_time_str": self.end_time_str,
            "duration_sec": dur,
            "duration_seconds": dur,
            "duration_str": f"{dur}s",
            "time_str": self.start_time_str,
            "status": self.status
        }


class RealtimeAlertManager:
    """
    Debounced, Deduplicated Real-Time Alert & Incident Manager.
    - Prevents frame-by-frame alert flooding
    - Maintains persistent active alert durations and peak values
    - Consolidates events without duplicate notification spam
    """

    def __init__(self, cooldown_seconds: float = 5.0):
        self.next_id: int = 1
        self.cooldown_seconds: float = cooldown_seconds
        self.active_alerts: Dict[str, ActiveAlert] = {}  # key: f"{zone_id}_{alert_type}"
        self.alert_history: List[Dict] = []
        self._lock = threading.RLock()

    def evaluate_telemetry(
        self,
        zone_id: str,
        risk_level: str,
        risk_score: float,
        utilization: float,
        counterflow_data: Dict,
        abnormal_data: Dict,
        primary_reason: str,
        audio_telemetry: Optional[Dict] = None,
    ):
        with self._lock:
            self._evaluate_locked(
                zone_id,
                risk_level,
                risk_score,
                utilization,
                counterflow_data or {},
                abnormal_data or {},
                primary_reason,
                audio_telemetry,
            )

    def _evaluate_locked(self, zone_id, risk_level, risk_score, utilization,
                         counterflow_data, abnormal_data, primary_reason,
                         audio_telemetry=None):
        now = time.time()

        # 1. Critical Alert Check
        crit_key = f"{zone_id}_CRITICAL"
        if risk_level == "CRITICAL":
            msg = f"Critical Risk ({risk_score:.0f}/100) - {primary_reason}"
            peak_v = f"Peak Risk {risk_score:.0f}/100, Util {utilization:.0f}%"
            self._trigger_or_update(crit_key, zone_id, "CRITICAL CROWD EVENT", "CRITICAL", msg, risk_score, peak_v)
        else:
            self._check_resolve(crit_key, now)

        # 2. High Risk Alert Check
        high_key = f"{zone_id}_HIGH_RISK"
        if risk_level == "HIGH RISK":
            msg = f"Elevated Density ({risk_score:.0f}/100) - {primary_reason}"
            peak_v = f"Util {utilization:.0f}%"
            self._trigger_or_update(high_key, zone_id, "HIGH DENSITY EVENT", "HIGH RISK", msg, risk_score, peak_v)
        else:
            self._check_resolve(high_key, now)

        # 3. Counter-flow Alert Check
        cf_key = f"{zone_id}_COUNTERFLOW"
        if counterflow_data.get("counterflow_detected", False):
            ratio = counterflow_data.get("counterflow_ratio", 0.0)
            msg = f"Counter-Flow detected: {ratio*100:.0f}% opposing traffic"
            peak_v = f"{ratio*100:.0f}% counter-flow"
            self._trigger_or_update(cf_key, zone_id, "COUNTER-FLOW EVENT", "WARNING", msg, counterflow_data.get("score", 50.0), peak_v)
        else:
            self._check_resolve(cf_key, now)

        # 4. Abnormal Motion Alert Check
        ab_key = f"{zone_id}_ABNORMAL"
        if abnormal_data.get("is_abnormal", False):
            reasons = abnormal_data.get("reasons") or ["Abnormal crowd dynamics"]
            msg = f"Abnormal Movement: {reasons[0]}"
            peak_v = f"Score {abnormal_data.get('abnormal_score', 50.0):.0f}"
            self._trigger_or_update(ab_key, zone_id, "ABNORMAL MOVEMENT", "WARNING", msg, abnormal_data.get("abnormal_score", 50.0), peak_v)
        else:
            self._check_resolve(ab_key, now)

        # 5. Acoustic Spike Alert Check
        aud_key = f"{zone_id}_AUDIO_SPIKE"
        if audio_telemetry and bool(audio_telemetry.get("is_spike", False)):
            aud_score = float(audio_telemetry.get("score", 75.0) or 75.0)
            db_val = audio_telemetry.get("decibels")
            lvl_pct = audio_telemetry.get("audio_level_pct")
            if db_val:
                peak_v = f"{float(db_val):.1f} dB"
            elif lvl_pct is not None:
                peak_v = f"Audio {float(lvl_pct):.0f}%"
            else:
                peak_v = f"Audio Score {aud_score:.0f}"
            msg = f"Sudden acoustic spike detected ({peak_v})"
            self._trigger_or_update(aud_key, zone_id, "AUDIO_SPIKE", "WARNING", msg, aud_score, peak_v)
        elif audio_telemetry is not None or aud_key in self.active_alerts:
            self._check_resolve(aud_key, now)

    def resolve_zone(self, zone_id: str):
        """Force-resolves all active alerts for a zone (e.g. zone deleted)."""
        with self._lock:
            now = time.time()
            for key in [k for k, a in self.active_alerts.items() if a.zone_id == zone_id]:
                self.active_alerts[key].last_seen = 0.0
                self._check_resolve(key, now)

    def _trigger_or_update(self, key: str, zone_id: str, alert_type: str, severity: str, msg: str, risk_score: float, peak_val: str = ""):
        if key in self.active_alerts:
            self.active_alerts[key].update(msg, risk_score, peak_val)
            # Update history record in-place
            for h in self.alert_history:
                if h["id"] == self.active_alerts[key].id:
                    h.update(self.active_alerts[key].to_dict())
                    break
        else:
            new_alert = ActiveAlert(
                alert_id=self.next_id,
                zone_id=zone_id,
                alert_type=alert_type,
                severity=severity,
                message=msg,
                risk_score=risk_score,
                peak_val=peak_val
            )
            self.active_alerts[key] = new_alert
            self.alert_history.insert(0, new_alert.to_dict())
            self.next_id += 1

    def _check_resolve(self, key: str, now: float):
        if key in self.active_alerts:
            alert = self.active_alerts[key]
            # Cooldown check before closing
            if now - alert.last_seen >= self.cooldown_seconds:
                alert.status = "RESOLVED"
                alert.duration_seconds = max(1.0, now - alert.start_time)
                alert.end_time_str = datetime.now().strftime("%H:%M:%S")
                # Update in history
                for h in self.alert_history:
                    if h["id"] == alert.id:
                        h.update(alert.to_dict())
                        break
                del self.active_alerts[key]

    def reset(self):
        """Cleanses all active alerts and history for fresh session analysis."""
        with self._lock:
            self.active_alerts.clear()
            self.alert_history.clear()
            self.next_id = 1

    def get_active_count(self) -> int:
        """Returns strict count of currently ACTIVE alerts (0 when safe)."""
        with self._lock:
            return len(self.active_alerts)

    def get_active_alerts(self, limit: int = 25) -> List[Dict]:
        """Returns only currently ACTIVE alerts (never fabricates placeholder alerts)."""
        with self._lock:
            active = sorted(self.active_alerts.values(), key=lambda a: a.start_time, reverse=True)
            return [a.to_dict() for a in active[:limit]]

    def get_live_alerts(self, limit: int = 10) -> List[Dict]:
        """Returns active alerts first, then recently RESOLVED ones (real data only;
        nothing is fabricated when there are no alerts)."""
        with self._lock:
            active = sorted(self.active_alerts.values(), key=lambda a: a.start_time, reverse=True)
            result = [a.to_dict() for a in active]
            if len(result) < limit:
                active_ids = {a.id for a in active}
                for h in self.alert_history:  # newest first
                    if h.get("id") in active_ids:
                        continue
                    result.append(dict(h))
                    if len(result) >= limit:
                        break
            return result[:limit]

    def get_all_history(self, limit: int = 50, severity_filter: Optional[str] = None) -> List[Dict]:
        """Returns deduplicated event history, optionally filtered by severity."""
        with self._lock:
            events = [dict(e) for e in self.alert_history]
        if severity_filter and severity_filter.upper() != "ALL":
            events = [e for e in events if e.get("severity", "").upper() == severity_filter.upper()]
        return events[:limit]

    def get_final_alert_summary(self) -> Dict[str, Any]:
        """Returns consolidated event counts and deduplicated incident log (real events only)."""
        with self._lock:
            events = [dict(e) for e in self.alert_history]
        crit_count = sum(1 for e in events if e["severity"] == "CRITICAL")
        high_count = sum(1 for e in events if e["severity"] == "HIGH RISK")
        warn_count = sum(1 for e in events if e["severity"] == "WARNING")
        info_count = sum(1 for e in events if e["severity"] == "INFORMATION")

        return {
            "critical_events": crit_count,
            "high_risk_events": high_count,
            "warning_events": warn_count,
            "information_events": info_count,
            "total_incidents": len(events),
            "events": events,
            "incidents": events
        }
