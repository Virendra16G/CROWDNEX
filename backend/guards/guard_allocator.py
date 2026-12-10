from datetime import datetime
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from core.guard_math import compute_guard_distribution, compute_zone_required_guard_count
from src.database.models import Guard

DISPATCH_STATUSES = ("Pending", "Accepted", "On Duty", "Completed")
GUARD_STATUSES = ("AVAILABLE", "ASSIGNED", "ON DUTY", "OFFLINE", "UNAVAILABLE")
RISK_ORDER = {"SAFE": 0, "WARNING": 1, "HIGH RISK": 2, "CRITICAL": 3}

_STATUS_ORDER = {
    "Pending": 0,
    "Accepted": 1,
    "On Duty": 2,
    "Completed": 3,
}
_STATUS_ALIASES = {
    "pending": "Pending",
    "accepted": "Accepted",
    "acknowledged": "Accepted",
    "on duty": "On Duty",
    "on_duty": "On Duty",
    "onduty": "On Duty",
    "completed": "Completed",
    "complete": "Completed",
    "done": "Completed",
}


def normalize_dispatch_status(raw_status: str) -> str:
    key = str(raw_status or "").strip().lower()
    if key in _STATUS_ALIASES:
        return _STATUS_ALIASES[key]
    raise ValueError(
        f"Invalid assignment status '{raw_status}'. Expected one of: {', '.join(DISPATCH_STATUSES)}."
    )


def normalize_guard_status(raw_status: str) -> str:
    key = str(raw_status or "").strip().upper().replace("_", " ")
    if key in GUARD_STATUSES:
        return key
    raise ValueError(
        f"Invalid guard status '{raw_status}'. Expected one of: {', '.join(GUARD_STATUSES)}."
    )


class RealtimeGuardAllocator:
    """
    Authoritative Guard Management, Dynamic Allocation, Stability Validation,
    Manual Override, Transfer/Release, and Audit History Engine.

    Priority hierarchy:
    1. Authorized emergency override / escalation (alerts + awaits admin review; never silently overwrites manual).
    2. Admin-protected Manual assignments (`allocation_type == "Manual"`).
    3. Automatic allocation using remaining AVAILABLE guards with 5-6s sustained validation,
       risk hysteresis, cooldown, and minimal-change transitions.
    """

    def __init__(
        self,
        initial_guards: int = 12,
        db: Any = None,
        stability_seconds: float = 5.5,
        cooldown_seconds: float = 8.0,
        min_assignment_duration: float = 10.0,
    ):
        self._lock = threading.RLock()
        self.db = db
        self.stability_seconds = max(1.0, float(stability_seconds))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.min_assignment_duration = max(0.0, float(min_assignment_duration))

        self.previous_allocations: Dict[str, int] = {}
        self.previous_worst_zone: Optional[str] = None
        self.reallocation_reason: str = "Initial guard deployment active."

        self._budget: int = max(0, int(initial_guards))
        self._seq: int = 0
        self._guards: Dict[str, Dict[str, Any]] = {}
        self._active_assignments: Dict[str, Dict[str, Any]] = {}
        self._completed_history: List[Dict[str, Any]] = []
        self._allocation_history: List[Dict[str, Any]] = []
        self._guard_alerts: List[Dict[str, Any]] = []
        self._last_alert_fingerprints: Dict[str, float] = {}

        # Stability & hysteresis state
        self._initial_allocation_done: bool = False
        self._last_allocated_budget: Optional[int] = None
        self._deployment_session_id: Optional[str] = None
        self._approved_limit: Optional[int] = None
        self._committed_zone_risks: Dict[str, str] = {}
        self._pending_reallocations: Dict[str, Dict[str, Any]] = {}
        self._last_zone_reallocation_ts: Dict[str, float] = {}
        self._emergency_requests: Dict[str, Dict[str, Any]] = {}
        self._active_alert_popups: Dict[str, Dict[str, Any]] = {}
        self._dismissed_alert_levels: Dict[str, str] = {}

        if self.db is not None:
            self._hydrate_from_db_locked()
        else:
            self._reconcile_roster_locked(self._budget)

    def _now_strings(self) -> tuple:
        now = datetime.now()
        return now.isoformat(timespec="seconds"), now.strftime("%H:%M:%S")

    def _next_assignment_id_locked(self) -> str:
        self._seq += 1
        return f"DSP-{self._seq:04d}-{uuid.uuid4().hex[:4].upper()}"

    def _next_event_id_locked(self) -> str:
        return f"EVT-{uuid.uuid4().hex[:8].upper()}"

    def _hydrate_from_db_locked(self) -> None:
        try:
            db_guards = self.db.get_all_guards()
        except Exception:
            db_guards = []

        self._guards.clear()
        for g in db_guards:
            st = normalize_guard_status(g.status) if g.status in GUARD_STATUSES else (
                "ASSIGNED" if g.assigned_zone else "AVAILABLE"
            )
            self._guards[g.id] = {
                "guard_id": g.id,
                "guard_name": g.name,
                "status": st,
                "available": st == "AVAILABLE" and not g.assigned_zone,
                "assigned_zone": g.assigned_zone,
                "allocation_type": getattr(g, "allocation_type", "Automatic") or ("Manual" if g.manual_override else "Automatic"),
                "manual_override": bool(g.manual_override),
                "assignment_status": "On Duty" if st == "ON DUTY" else ("Pending" if g.assigned_zone else "Available"),
                "current_assignment_id": None,
                "assigned_at": getattr(g, "assigned_at", None),
                "created_at": getattr(g, "created_at", None),
                "updated_at": getattr(g, "updated_at", None),
            }

        try:
            db_asgs = self.db.get_guard_assignments(limit=200)
        except Exception:
            db_asgs = []

        self._active_assignments.clear()
        self._completed_history.clear()
        for a in db_asgs:
            aid = a["assignment_id"]
            st = a.get("status", "Pending")
            gid = a.get("guard_id")
            item = {
                "assignment_id": aid,
                "guard_id": gid,
                "guard_name": a.get("guard_name") or gid,
                "zone_id": a.get("zone_id"),
                "zone_name": a.get("zone_name") or a.get("zone_id"),
                "risk_level": a.get("risk_level", "SAFE"),
                "risk_score": float(a.get("risk_score", 0.0) or 0.0),
                "reason": a.get("reason", ""),
                "status": st,
                "allocation_type": a.get("allocation_type") or ("Manual" if a.get("manual") else "Automatic"),
                "assigned_at": a.get("assigned_at", ""),
                "assigned_time": str(a.get("assigned_at", ""))[11:19] or "",
                "released_at": a.get("released_at"),
                "assigned_by": a.get("assigned_by", "system"),
                "acknowledged": bool(a.get("acknowledged", False)),
                "acknowledged_at": a.get("acknowledged_at"),
                "on_duty_at": a.get("on_duty_at"),
                "completed_at": a.get("completed_at"),
                "manual": bool(a.get("manual", False)) or (a.get("allocation_type") == "Manual"),
                "assigned_ts": time.time(),
            }
            if st == "Completed":
                self._completed_history.append(item)
            else:
                # Only bind if guard is still assigned in DB
                g_rec = self._guards.get(gid)
                if g_rec and g_rec["status"] in ("ASSIGNED", "ON DUTY"):
                    self._active_assignments[aid] = item
                    g_rec["current_assignment_id"] = aid
                    g_rec["assigned_zone"] = item["zone_id"]
                    g_rec["assignment_status"] = st
                    g_rec["available"] = False
                    g_rec["assigned_at"] = item["assigned_at"]

        # Reconcile any assigned guards in DB that didn't have an active guard_assignments row
        for gid, g_rec in self._guards.items():
            if g_rec["status"] in ("ASSIGNED", "ON DUTY") and g_rec["assigned_zone"] and not g_rec["current_assignment_id"]:
                aid = self._next_assignment_id_locked()
                now_iso, now_hms = self._now_strings()
                asg = {
                    "assignment_id": aid,
                    "guard_id": gid,
                    "guard_name": g_rec["guard_name"],
                    "zone_id": g_rec["assigned_zone"],
                    "zone_name": g_rec["assigned_zone"],
                    "risk_level": "SAFE",
                    "risk_score": 0.0,
                    "reason": "Restored persistent assignment",
                    "status": "On Duty" if g_rec["status"] == "ON DUTY" else "Accepted",
                    "allocation_type": g_rec["allocation_type"],
                    "assigned_at": g_rec.get("assigned_at") or now_iso,
                    "assigned_time": (g_rec.get("assigned_at") or now_iso)[11:19] or now_hms,
                    "released_at": None,
                    "assigned_by": "admin" if g_rec["manual_override"] else "system",
                    "acknowledged": True,
                    "acknowledged_at": now_iso,
                    "on_duty_at": now_iso if g_rec["status"] == "ON DUTY" else None,
                    "completed_at": None,
                    "manual": bool(g_rec["manual_override"] or g_rec["allocation_type"] == "Manual"),
                    "assigned_ts": time.time(),
                }
                self._active_assignments[aid] = asg
                g_rec["current_assignment_id"] = aid
                self._persist_assignment_locked(asg)

        if self._active_assignments:
            self._initial_allocation_done = True

        try:
            self._allocation_history = self.db.get_allocation_history(limit=200)
        except Exception:
            self._allocation_history = []
        try:
            self._guard_alerts = self.db.get_guard_alerts(limit=100)
        except Exception:
            self._guard_alerts = []

        if self._guards:
            self._budget = len(self._guards)

        try:
            sess = self.db.get_video_deployment_session()
            if sess and sess.get("status") == "ACTIVE":
                self._deployment_session_id = sess["session_id"]
                self._approved_limit = int(sess["approved_guards"])
                self._budget = self._approved_limit
        except Exception:
            pass

    def _persist_guard_locked(self, g_rec: Dict[str, Any]) -> None:
        if self.db is None:
            return
        try:
            now_iso, _ = self._now_strings()
            g_rec["updated_at"] = now_iso
            self.db.save_guard(Guard(
                id=g_rec["guard_id"],
                name=g_rec["guard_name"],
                status=g_rec["status"],
                assigned_zone=g_rec["assigned_zone"],
                manual_override=bool(g_rec.get("manual_override", False)),
                allocation_type=g_rec.get("allocation_type", "Automatic"),
                assigned_at=g_rec.get("assigned_at"),
                created_at=g_rec.get("created_at") or now_iso,
                updated_at=now_iso,
            ))
        except Exception:
            pass

    def _persist_assignment_locked(self, asg: Dict[str, Any]) -> None:
        if self.db is None:
            return
        try:
            self.db.save_guard_assignment(asg)
        except Exception:
            pass

    def _record_history_locked(
        self,
        guard_rec: Dict[str, Any],
        previous_zone_id: Optional[str],
        new_zone_id: Optional[str],
        previous_status: str,
        new_status: str,
        allocation_type: str,
        event_type: str,
        reason: str,
        previous_risk_level: str = "",
        new_risk_level: str = "",
        admin_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        now_iso, _ = self._now_strings()
        evt = {
            "event_id": self._next_event_id_locked(),
            "guard_id": guard_rec["guard_id"],
            "guard_name": guard_rec["guard_name"],
            "previous_zone_id": previous_zone_id,
            "new_zone_id": new_zone_id,
            "previous_status": previous_status,
            "new_status": new_status,
            "allocation_type": allocation_type,
            "event_type": event_type,
            "reason": reason,
            "previous_risk_level": previous_risk_level,
            "new_risk_level": new_risk_level,
            "admin_id": admin_id,
            "timestamp": now_iso,
        }
        self._allocation_history.append(evt)
        if len(self._allocation_history) > 300:
            self._allocation_history = self._allocation_history[-300:]
        if self.db is not None:
            try:
                self.db.record_allocation_event(evt)
            except Exception:
                pass
        return evt

    def _emit_guard_alert_locked(
        self,
        event_type: str,
        zone_id: Optional[str],
        severity: str,
        risk_level: str,
        guards_count: int,
        message: str,
        reason: str = "",
        dedup_key: Optional[str] = None,
        dedup_window_sec: float = 12.0,
    ) -> Optional[Dict[str, Any]]:
        now_ts = time.time()
        fp = dedup_key or f"{event_type}:{zone_id}:{risk_level}:{guards_count}:{message}"
        last_ts = self._last_alert_fingerprints.get(fp)
        if last_ts is not None and (now_ts - last_ts) < dedup_window_sec:
            return None
        self._last_alert_fingerprints[fp] = now_ts

        now_iso, _ = self._now_strings()
        alert = {
            "alert_id": f"GAL-{uuid.uuid4().hex[:8].upper()}",
            "event_type": event_type,
            "zone_id": zone_id,
            "severity": severity,
            "risk_level": risk_level,
            "guards_count": int(guards_count),
            "message": message,
            "reason": reason,
            "acknowledged": False,
            "timestamp": now_iso,
        }
        self._guard_alerts.insert(0, alert)
        if len(self._guard_alerts) > 150:
            self._guard_alerts = self._guard_alerts[:150]
        if self.db is not None:
            try:
                self.db.save_guard_alert(alert)
            except Exception:
                pass
        return alert

    def _reconcile_roster_locked(self, target_budget: int) -> None:
        budget = max(0, int(target_budget))
        self._budget = budget
        # When DB-backed, never delete or regenerate existing persistent guard IDs during budget adjustments
        if self.db is not None and self._guards:
            return

        cur = len(self._guards)
        now_iso, _ = self._now_strings()
        if budget > cur:
            n = 1
            while len(self._guards) < budget:
                gid = f"GUARD_{n:02d}"
                label = f"Guard {n:02d}"
                n += 1
                if gid in self._guards:
                    continue
                self._guards[gid] = {
                    "guard_id": gid,
                    "guard_name": label,
                    "status": "AVAILABLE",
                    "available": True,
                    "assigned_zone": None,
                    "allocation_type": "Automatic",
                    "manual_override": False,
                    "assignment_status": "Available",
                    "current_assignment_id": None,
                    "assigned_at": None,
                    "created_at": now_iso,
                    "updated_at": now_iso,
                }
        elif budget < cur:
            ordered = sorted(
                self._guards.values(),
                key=lambda g: (0 if g["available"] else 1, g["guard_id"]),
                reverse=True,
            )
            to_remove = ordered[: cur - budget]
            for g in to_remove:
                aid = g.get("current_assignment_id")
                if aid and aid in self._active_assignments:
                    asg = self._active_assignments.pop(aid)
                    asg["status"] = "Completed"
                    asg["completed_at"] = now_iso
                    asg["released_at"] = now_iso
                    self._completed_history.insert(0, asg)
                self._guards.pop(g["guard_id"], None)

    def _available_guard_records_locked(self) -> List[Dict[str, Any]]:
        return sorted(
            (g for g in self._guards.values() if g["available"] and g["status"] == "AVAILABLE"),
            key=lambda g: g["guard_id"],
        )

    def _create_assignment_locked(
        self,
        guard_rec: Dict[str, Any],
        zone_id: str,
        zone_name: str,
        risk_level: str,
        risk_score: float,
        reason: str,
        manual: bool = False,
        admin_id: Optional[str] = None,
        event_type: Optional[str] = None,
        previous_risk_level: str = "",
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        aid = self._next_assignment_id_locked()
        now_iso, now_hms = self._now_strings()
        alloc_type = "Manual" if manual else "Automatic"
        prev_zone = guard_rec.get("assigned_zone")
        prev_status = guard_rec.get("status", "AVAILABLE")

        asg = {
            "assignment_id": aid,
            "guard_id": guard_rec["guard_id"],
            "guard_name": guard_rec["guard_name"],
            "zone_id": str(zone_id),
            "zone_name": str(zone_name or zone_id),
            "risk_level": str(risk_level or "SAFE"),
            "risk_score": round(float(risk_score or 0.0), 1),
            "reason": str(reason or "Assigned to sector"),
            "status": "Pending",
            "allocation_type": alloc_type,
            "assigned_at": now_iso,
            "assigned_time": now_hms,
            "released_at": None,
            "assigned_by": admin_id or ("admin" if manual else "system"),
            "acknowledged": False,
            "acknowledged_at": None,
            "on_duty_at": None,
            "completed_at": None,
            "manual": bool(manual),
            "assigned_ts": float(now_ts) if now_ts is not None else time.time(),
        }
        self._active_assignments[aid] = asg
        guard_rec["available"] = False
        guard_rec["status"] = "ASSIGNED"
        guard_rec["assignment_status"] = "Pending"
        guard_rec["assigned_zone"] = str(zone_id)
        guard_rec["allocation_type"] = alloc_type
        guard_rec["manual_override"] = bool(manual)
        guard_rec["current_assignment_id"] = aid
        guard_rec["assigned_at"] = now_iso
        guard_rec["updated_at"] = now_iso

        self._persist_guard_locked(guard_rec)
        self._persist_assignment_locked(asg)
        self._record_history_locked(
            guard_rec=guard_rec,
            previous_zone_id=prev_zone,
            new_zone_id=str(zone_id),
            previous_status=prev_status,
            new_status="ASSIGNED",
            allocation_type=alloc_type,
            event_type=event_type or ("MANUAL ASSIGNMENT" if manual else "AUTOMATIC REALLOCATION"),
            reason=asg["reason"],
            previous_risk_level=previous_risk_level,
            new_risk_level=asg["risk_level"],
            admin_id=admin_id,
        )
        return asg

    def _complete_assignment_locked(
        self,
        aid: str,
        reason: str = "Assignment completed",
        event_type: str = "AUTOMATIC REALLOCATION",
        admin_id: Optional[str] = None,
        target_guard_status: str = "AVAILABLE",
    ) -> Optional[Dict[str, Any]]:
        asg = self._active_assignments.pop(aid, None)
        if not asg:
            return None
        now_iso, _ = self._now_strings()
        asg["status"] = "Completed"
        asg["completed_at"] = now_iso
        asg["released_at"] = now_iso
        self._completed_history.insert(0, asg)
        if len(self._completed_history) > 200:
            self._completed_history = self._completed_history[:200]
        self._persist_assignment_locked(asg)

        gid = asg["guard_id"]
        if gid in self._guards:
            g_rec = self._guards[gid]
            prev_zone = g_rec.get("assigned_zone")
            prev_status = g_rec.get("status", "ASSIGNED")
            g_rec["status"] = target_guard_status
            g_rec["available"] = target_guard_status == "AVAILABLE"
            g_rec["assignment_status"] = "Available" if target_guard_status == "AVAILABLE" else target_guard_status
            g_rec["assigned_zone"] = None
            g_rec["allocation_type"] = "Automatic"
            g_rec["manual_override"] = False
            g_rec["current_assignment_id"] = None
            g_rec["updated_at"] = now_iso
            self._persist_guard_locked(g_rec)
            self._record_history_locked(
                guard_rec=g_rec,
                previous_zone_id=prev_zone,
                new_zone_id=None,
                previous_status=prev_status,
                new_status=target_guard_status,
                allocation_type=asg.get("allocation_type", "Automatic"),
                event_type=event_type,
                reason=reason,
                previous_risk_level=asg.get("risk_level", ""),
                new_risk_level="",
                admin_id=admin_id,
            )
        return asg

    def _find_active_locked(self, target_id: str) -> Optional[Dict[str, Any]]:
        key = str(target_id or "").strip()
        if not key:
            return None
        if key in self._active_assignments:
            return self._active_assignments[key]
        for asg in self._active_assignments.values():
            if asg["guard_id"] == key:
                return asg
        return None

    def register_guard(
        self,
        name: str,
        guard_id: Optional[str] = None,
        status: str = "AVAILABLE",
        admin_id: str = "admin",
    ) -> Dict[str, Any]:
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("Guard name is required.")
        norm_status = normalize_guard_status(status)
        if norm_status in ("ASSIGNED", "ON DUTY"):
            raise ValueError("Newly registered guards must start as AVAILABLE, OFFLINE, or UNAVAILABLE.")

        with self._lock:
            if self.db is not None:
                guard_obj = self.db.register_guard(name=clean_name, guard_id=guard_id, status=norm_status)
                gid = guard_obj.id
                created_at = guard_obj.created_at
                updated_at = guard_obj.updated_at
            else:
                if guard_id:
                    gid = str(guard_id).strip()
                    if gid in self._guards:
                        raise ValueError(f"Guard ID '{gid}' already exists.")
                else:
                    max_num = 1000
                    for existing_id in self._guards:
                        if existing_id.startswith("GRD-") and existing_id[4:].isdigit():
                            max_num = max(max_num, int(existing_id[4:]))
                    gid = f"GRD-{max_num + 1}"
                created_at, _ = self._now_strings()
                updated_at = created_at

            g_rec = {
                "guard_id": gid,
                "guard_name": clean_name,
                "status": norm_status,
                "available": norm_status == "AVAILABLE",
                "assigned_zone": None,
                "allocation_type": "Automatic",
                "manual_override": False,
                "assignment_status": "Available" if norm_status == "AVAILABLE" else norm_status,
                "current_assignment_id": None,
                "assigned_at": None,
                "created_at": created_at,
                "updated_at": updated_at,
            }
            self._guards[gid] = g_rec
            self._budget = len(self._guards)
            self._record_history_locked(
                guard_rec=g_rec,
                previous_zone_id=None,
                new_zone_id=None,
                previous_status="NONE",
                new_status=norm_status,
                allocation_type="Manual",
                event_type="GUARD REGISTERED",
                reason=f"Registered persistent guard {gid} ({clean_name})",
                admin_id=admin_id,
            )
            return dict(g_rec)

    def get_guard_details(self, guard_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            g = self._guards.get(str(guard_id or "").strip())
            if not g:
                return None
            out = dict(g)
            aid = g.get("current_assignment_id")
            if aid and aid in self._active_assignments:
                out["active_assignment"] = dict(self._active_assignments[aid])
            out["history"] = [
                dict(h) for h in self._allocation_history if h.get("guard_id") == g["guard_id"]
            ][-25:]
            return out

    def get_available_guards(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(g) for g in self._available_guard_records_locked()]

    def set_guard_status(
        self,
        guard_id: str,
        new_status: str,
        reason: str = "Admin status update",
        admin_id: str = "admin",
    ) -> Dict[str, Any]:
        canonical = normalize_guard_status(new_status)
        with self._lock:
            gid = str(guard_id or "").strip()
            g_rec = self._guards.get(gid)
            if not g_rec:
                raise ValueError(f"Unknown guard_id '{gid}'.")
            prev_status = g_rec["status"]
            if canonical in ("OFFLINE", "UNAVAILABLE"):
                aid = g_rec.get("current_assignment_id")
                if aid and aid in self._active_assignments:
                    asg = self._active_assignments[aid]
                    affected_zone = asg["zone_id"]
                    self._complete_assignment_locked(
                        aid,
                        reason=f"Guard marked {canonical}: {reason}",
                        event_type="GUARD UNAVAILABLE",
                        admin_id=admin_id,
                        target_guard_status=canonical,
                    )
                    self._emit_guard_alert_locked(
                        event_type="GUARD UNAVAILABLE",
                        zone_id=affected_zone,
                        severity="WARNING",
                        risk_level=asg.get("risk_level", ""),
                        guards_count=1,
                        message=f"{gid} marked {canonical}; {affected_zone} may require replacement.",
                        reason=reason,
                    )
                    return dict(self._guards[gid])

                g_rec["status"] = canonical
                g_rec["available"] = False
                g_rec["assignment_status"] = canonical
                self._persist_guard_locked(g_rec)
                self._record_history_locked(
                    guard_rec=g_rec,
                    previous_zone_id=g_rec.get("assigned_zone"),
                    new_zone_id=g_rec.get("assigned_zone"),
                    previous_status=prev_status,
                    new_status=canonical,
                    allocation_type=g_rec.get("allocation_type", "Automatic"),
                    event_type="STATUS CHANGE",
                    reason=reason,
                    admin_id=admin_id,
                )
                return dict(g_rec)

            if canonical == "AVAILABLE":
                aid = g_rec.get("current_assignment_id")
                if aid and aid in self._active_assignments:
                    self._complete_assignment_locked(
                        aid,
                        reason=reason,
                        event_type="MANUAL RELEASE",
                        admin_id=admin_id,
                        target_guard_status="AVAILABLE",
                    )
                else:
                    g_rec["status"] = "AVAILABLE"
                    g_rec["available"] = True
                    g_rec["assignment_status"] = "Available"
                    g_rec["assigned_zone"] = None
                    self._persist_guard_locked(g_rec)
                return dict(self._guards[gid])

            if canonical == "ON DUTY":
                aid = g_rec.get("current_assignment_id")
                if not aid or aid not in self._active_assignments:
                    raise ValueError(f"Guard {gid} has no active zone assignment to mark ON DUTY.")
                self.update_assignment_status(aid, "On Duty")
                return dict(self._guards[gid])

            # ASSIGNED
            if not g_rec.get("assigned_zone"):
                raise ValueError(f"Use manual assign or dispatch to assign {gid} to a zone.")
            return dict(g_rec)

    def manual_assign_guards(
        self,
        zone_id: str,
        guard_ids: List[str],
        reason: str = "Manual admin reinforcement",
        admin_id: str = "admin",
        zone_name: Optional[str] = None,
        risk_level: str = "WARNING",
        risk_score: float = 0.0,
    ) -> Dict[str, Any]:
        zid = str(zone_id or "").strip()
        if not zid:
            raise ValueError("zone_id is required.")
        clean_ids = [str(g).strip() for g in (guard_ids or []) if str(g).strip()]
        if not clean_ids:
            raise ValueError("Select at least one available guard.")
        if len(set(clean_ids)) != len(clean_ids):
            raise ValueError("Duplicate guard IDs selected.")

        with self._lock:
            selected_recs: List[Dict[str, Any]] = []
            for gid in clean_ids:
                g_rec = self._guards.get(gid)
                if g_rec is None:
                    raise ValueError(f"Unknown guard '{gid}'.")
                if g_rec["status"] in ("OFFLINE", "UNAVAILABLE"):
                    raise ValueError(f"Guard {gid} is {g_rec['status']} and cannot be assigned.")
                if not g_rec["available"] or g_rec["status"] != "AVAILABLE":
                    raise ValueError(
                        f"Guard {gid} is already assigned to {g_rec['assigned_zone']} ({g_rec['status']})."
                    )
                selected_recs.append(g_rec)

            created = []
            for g_rec in selected_recs:
                asg = self._create_assignment_locked(
                    guard_rec=g_rec,
                    zone_id=zid,
                    zone_name=zone_name or zid,
                    risk_level=risk_level,
                    risk_score=risk_score,
                    reason=reason or "Manual admin assignment",
                    manual=True,
                    admin_id=admin_id,
                    event_type="MANUAL ASSIGNMENT",
                )
                created.append(dict(asg))

            self._emit_guard_alert_locked(
                event_type="MANUAL ASSIGNMENT",
                zone_id=zid,
                severity="INFO",
                risk_level=risk_level,
                guards_count=len(created),
                message=f"Admin ({admin_id}) manually assigned {len(created)} guard(s) to {zone_name or zid}.",
                reason=reason,
                dedup_window_sec=1.0,
            )
            return {
                "status": "SUCCESS",
                "zone_id": zid,
                "assigned_count": len(created),
                "assignments": created,
            }

    def transfer_guard(
        self,
        guard_id: str,
        to_zone_id: str,
        reason: str = "Tactical zone transfer",
        admin_id: str = "admin",
        to_zone_name: Optional[str] = None,
        to_risk_level: str = "SAFE",
        to_risk_score: float = 0.0,
    ) -> Dict[str, Any]:
        gid = str(guard_id or "").strip()
        dest_zid = str(to_zone_id or "").strip()
        if not gid or not dest_zid:
            raise ValueError("guard_id and to_zone_id are required.")

        with self._lock:
            g_rec = self._guards.get(gid)
            if not g_rec:
                raise ValueError(f"Unknown guard '{gid}'.")
            if g_rec["status"] in ("OFFLINE", "UNAVAILABLE"):
                raise ValueError(f"Guard {gid} is {g_rec['status']} and cannot be transferred.")
            aid = g_rec.get("current_assignment_id")
            if not aid or aid not in self._active_assignments:
                raise ValueError(f"Guard {gid} is not currently assigned to any zone.")

            asg = self._active_assignments[aid]
            prev_zone = asg["zone_id"]
            if prev_zone == dest_zid:
                raise ValueError(f"Guard {gid} is already assigned to {dest_zid}.")
            prev_risk = asg.get("risk_level", "")
            prev_status = g_rec["status"]

            now_iso, now_hms = self._now_strings()
            asg["zone_id"] = dest_zid
            asg["zone_name"] = to_zone_name or dest_zid
            asg["risk_level"] = to_risk_level or "SAFE"
            asg["risk_score"] = round(float(to_risk_score or 0.0), 1)
            asg["reason"] = reason or f"Transferred from {prev_zone} to {dest_zid}"
            asg["allocation_type"] = "Manual"
            asg["manual"] = True
            asg["assigned_by"] = admin_id
            asg["assigned_at"] = now_iso
            asg["assigned_time"] = now_hms
            asg["assigned_ts"] = time.time()

            g_rec["assigned_zone"] = dest_zid
            g_rec["allocation_type"] = "Manual"
            g_rec["manual_override"] = True
            g_rec["updated_at"] = now_iso

            self._persist_guard_locked(g_rec)
            self._persist_assignment_locked(asg)
            self._record_history_locked(
                guard_rec=g_rec,
                previous_zone_id=prev_zone,
                new_zone_id=dest_zid,
                previous_status=prev_status,
                new_status=g_rec["status"],
                allocation_type="Manual",
                event_type="MANUAL TRANSFER",
                reason=asg["reason"],
                previous_risk_level=prev_risk,
                new_risk_level=asg["risk_level"],
                admin_id=admin_id,
            )
            self._emit_guard_alert_locked(
                event_type="MANUAL TRANSFER",
                zone_id=dest_zid,
                severity="INFO",
                risk_level=asg["risk_level"],
                guards_count=1,
                message=f"Transferred {gid} from {prev_zone} to {asg['zone_name']}.",
                reason=asg["reason"],
                dedup_window_sec=1.0,
            )
            return dict(asg)

    def release_guard(
        self,
        guard_id: str,
        reason: str = "Released by admin",
        admin_id: str = "admin",
        force: bool = False,
    ) -> Dict[str, Any]:
        gid = str(guard_id or "").strip()
        with self._lock:
            g_rec = self._guards.get(gid)
            if not g_rec:
                raise ValueError(f"Unknown guard '{gid}'.")
            aid = g_rec.get("current_assignment_id")
            if not aid or aid not in self._active_assignments:
                raise ValueError(f"Guard {gid} has no active zone assignment to release.")

            if g_rec["status"] == "ON DUTY" and not force:
                raise ValueError(
                    f"Guard {gid} is currently ON DUTY in {g_rec['assigned_zone']}. Explicit confirmation is required to release."
                )

            asg = self._active_assignments[aid]
            prev_zone = asg["zone_id"]
            risk_lvl = asg.get("risk_level", "")
            completed = self._complete_assignment_locked(
                aid,
                reason=reason or "Manual release by admin",
                event_type="MANUAL RELEASE",
                admin_id=admin_id,
                target_guard_status="AVAILABLE",
            )
            self._emit_guard_alert_locked(
                event_type="MANUAL RELEASE",
                zone_id=prev_zone,
                severity="INFO",
                risk_level=risk_lvl,
                guards_count=1,
                message=f"Guard {gid} released from {prev_zone} and returned to AVAILABLE reserve.",
                reason=reason,
                dedup_window_sec=1.0,
            )
            return dict(completed)

    def request_emergency_escalation(
        self,
        zone_id: str,
        requested_guards: int,
        reason: str,
        admin_id: str = "system",
        zone_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        zid = str(zone_id or "").strip()
        with self._lock:
            req_id = f"EMG-{uuid.uuid4().hex[:6].upper()}"
            now_iso, _ = self._now_strings()
            req = {
                "request_id": req_id,
                "zone_id": zid,
                "zone_name": zone_name or zid,
                "requested_guards": max(1, int(requested_guards)),
                "reason": reason,
                "status": "AWAITING_REVIEW",
                "requested_by": admin_id,
                "created_at": now_iso,
            }
            self._emergency_requests[req_id] = req
            self._emit_guard_alert_locked(
                event_type="EMERGENCY ESCALATION",
                zone_id=zid,
                severity="CRITICAL",
                risk_level="CRITICAL",
                guards_count=req["requested_guards"],
                message=f"EMERGENCY ESCALATION: {zone_name or zid} requires {req['requested_guards']} guard(s); manual assignments protected pending admin review.",
                reason=reason,
                dedup_key=f"EMG:{zid}:{req['requested_guards']}",
                dedup_window_sec=10.0,
            )
            return dict(req)

    def resolve_emergency_escalation(
        self,
        request_id: str,
        approve: bool,
        admin_id: str = "admin",
        reassign_guard_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            req = self._emergency_requests.get(str(request_id or "").strip())
            if not req:
                raise ValueError(f"Emergency request '{request_id}' not found.")
            req["status"] = "APPROVED" if approve else "DISMISSED"
            req["resolved_by"] = admin_id
            req["resolved_at"] = self._now_strings()[0]

            if approve and reassign_guard_ids:
                for gid in reassign_guard_ids:
                    g_rec = self._guards.get(gid)
                    if not g_rec:
                        continue
                    if g_rec["available"]:
                        self._create_assignment_locked(
                            guard_rec=g_rec,
                            zone_id=req["zone_id"],
                            zone_name=req["zone_name"],
                            risk_level="CRITICAL",
                            risk_score=95.0,
                            reason=f"Authorized emergency override ({req['request_id']})",
                            manual=True,
                            admin_id=admin_id,
                            event_type="EMERGENCY ESCALATION",
                        )
                    elif g_rec["assigned_zone"] != req["zone_id"]:
                        self.transfer_guard(
                            guard_id=gid,
                            to_zone_id=req["zone_id"],
                            to_zone_name=req["zone_name"],
                            reason=f"Authorized emergency override ({req['request_id']})",
                            admin_id=admin_id,
                            to_risk_level="CRITICAL",
                            to_risk_score=95.0,
                        )
            return dict(req)

    def dispatch_guard(
        self,
        zone_id: str,
        zone_name: Optional[str] = None,
        guard_id: Optional[str] = None,
        risk_level: str = "WARNING",
        risk_score: float = 0.0,
        reason: str = "Manual dispatch to affected zone",
        total_guards: Optional[int] = None,
        admin_id: str = "admin",
    ) -> Dict[str, Any]:
        """Assigns an available (or specifically selected) guard to an affected zone."""
        zid = str(zone_id or "").strip()
        if not zid:
            raise ValueError("zone_id is required to dispatch a guard.")

        with self._lock:
            if total_guards is not None:
                self._reconcile_roster_locked(max(0, int(total_guards)))

            if guard_id:
                gid = str(guard_id).strip()
                guard_rec = self._guards.get(gid)
                if guard_rec is None:
                    raise ValueError(f"Unknown guard_id '{gid}'.")
                if not guard_rec["available"] or guard_rec["status"] != "AVAILABLE":
                    raise ValueError(
                        f"Guard {gid} is not available (currently {guard_rec['status']} in {guard_rec['assigned_zone']})."
                    )
            else:
                avail = self._available_guard_records_locked()
                if not avail:
                    raise ValueError("No available guards in reserve pool.")
                guard_rec = avail[0]

            asg = self._create_assignment_locked(
                guard_rec=guard_rec,
                zone_id=zid,
                zone_name=zone_name or zid,
                risk_level=risk_level,
                risk_score=risk_score,
                reason=reason,
                manual=True,
                admin_id=admin_id,
                event_type="MANUAL ASSIGNMENT",
            )
            self._emit_guard_alert_locked(
                event_type="MANUAL ASSIGNMENT",
                zone_id=zid,
                severity="INFO",
                risk_level=risk_level,
                guards_count=1,
                message=f"Dispatched {guard_rec['guard_id']} to {zone_name or zid}.",
                reason=reason,
                dedup_window_sec=1.0,
            )
            return dict(asg)

    def acknowledge_assignment(self, target_id: str) -> Dict[str, Any]:
        """Marks an active assignment as Accepted by the assigned guard."""
        with self._lock:
            asg = self._find_active_locked(target_id)
            if asg is None:
                for comp in self._completed_history:
                    if comp["assignment_id"] == str(target_id).strip():
                        raise ValueError(f"Assignment {comp['assignment_id']} is already Completed.")
                raise ValueError(f"Active assignment '{target_id}' not found.")

            now_iso, _ = self._now_strings()
            if asg["status"] == "Pending":
                asg["status"] = "Accepted"
            asg["acknowledged"] = True
            if not asg.get("acknowledged_at"):
                asg["acknowledged_at"] = now_iso

            gid = asg["guard_id"]
            if gid in self._guards:
                self._guards[gid]["assignment_status"] = asg["status"]
                self._guards[gid]["status"] = "ON DUTY" if asg["status"] == "On Duty" else "ASSIGNED"
                self._persist_guard_locked(self._guards[gid])
            self._persist_assignment_locked(asg)
            return dict(asg)

    def update_assignment_status(self, target_id: str, new_status: str) -> Dict[str, Any]:
        """Advances an active assignment through Pending -> Accepted -> On Duty -> Completed."""
        canonical = normalize_dispatch_status(new_status)
        with self._lock:
            asg = self._find_active_locked(target_id)
            if asg is None:
                for comp in self._completed_history:
                    if comp["assignment_id"] == str(target_id).strip():
                        raise ValueError(f"Assignment {comp['assignment_id']} is already Completed.")
                raise ValueError(f"Active assignment '{target_id}' not found.")

            curr = asg["status"]
            if _STATUS_ORDER[canonical] < _STATUS_ORDER[curr]:
                raise ValueError(f"Cannot revert assignment status from '{curr}' back to '{canonical}'.")

            now_iso, _ = self._now_strings()
            if canonical == "Accepted":
                asg["status"] = "Accepted"
                asg["acknowledged"] = True
                if not asg.get("acknowledged_at"):
                    asg["acknowledged_at"] = now_iso
            elif canonical == "On Duty":
                asg["status"] = "On Duty"
                asg["acknowledged"] = True
                if not asg.get("acknowledged_at"):
                    asg["acknowledged_at"] = now_iso
                if not asg.get("on_duty_at"):
                    asg["on_duty_at"] = now_iso
            elif canonical == "Completed":
                if not asg.get("acknowledged_at"):
                    asg["acknowledged_at"] = now_iso
                asg["acknowledged"] = True
                completed = self._complete_assignment_locked(
                    asg["assignment_id"],
                    reason="Assignment marked Completed",
                    event_type="MANUAL RELEASE" if asg.get("manual") else "AUTOMATIC REALLOCATION",
                )
                return dict(completed)

            gid = asg["guard_id"]
            if gid in self._guards:
                g_rec = self._guards[gid]
                prev_st = g_rec["status"]
                g_rec["assignment_status"] = asg["status"]
                g_rec["status"] = "ON DUTY" if asg["status"] == "On Duty" else "ASSIGNED"
                self._persist_guard_locked(g_rec)
                if prev_st != g_rec["status"]:
                    self._record_history_locked(
                        guard_rec=g_rec,
                        previous_zone_id=asg["zone_id"],
                        new_zone_id=asg["zone_id"],
                        previous_status=prev_st,
                        new_status=g_rec["status"],
                        allocation_type=asg.get("allocation_type", "Automatic"),
                        event_type="STATUS CHANGE",
                        reason=f"Guard status updated to {g_rec['status']}",
                    )
            self._persist_assignment_locked(asg)
            return dict(asg)

    def reset_dispatches(self, total_guards: Optional[int] = None, clear_manual: bool = False) -> None:
        with self._lock:
            self.previous_allocations.clear()
            self.previous_worst_zone = None
            self.reallocation_reason = "Initial guard deployment active."
            self._initial_allocation_done = False
            self._committed_zone_risks.clear()
            self._pending_reallocations.clear()
            self._last_zone_reallocation_ts.clear()
            self._emergency_requests.clear()
            self._active_alert_popups.clear()
            self._dismissed_alert_levels.clear()

            if self.db is None:
                self._active_assignments.clear()
                self._completed_history.clear()
                self._guards.clear()
                if total_guards is not None:
                    self._budget = max(0, int(total_guards))
                self._reconcile_roster_locked(self._budget)
            else:
                # Preserve registered persistent guard IDs; release only automatic assignments unless clear_manual=True
                if total_guards is not None:
                    self._budget = max(0, int(total_guards))
                for aid in [k for k, a in self._active_assignments.items() if clear_manual or not a.get("manual")]:
                    self._complete_assignment_locked(aid, reason="Session reset")

    def _snapshot_locked(self, effective_budget: Optional[int] = None) -> Dict[str, Any]:
        all_avail = [dict(g) for g in self._available_guard_records_locked()]
        roster = [dict(self._guards[k]) for k in sorted(self._guards.keys())]
        active = sorted(
            (dict(a) for a in self._active_assignments.values()),
            key=lambda a: (a["zone_id"], a["guard_id"]),
        )
        budget_out = effective_budget if effective_budget is not None else len(roster)
        avail = all_avail[: max(0, budget_out - len(active))] if budget_out < len(roster) else all_avail
        completed = [dict(c) for c in self._completed_history[:40]]
        status_counts = {
            "Pending": sum(1 for a in active if a["status"] == "Pending"),
            "Accepted": sum(1 for a in active if a["status"] == "Accepted"),
            "On Duty": sum(1 for a in active if a["status"] == "On Duty"),
            "Completed": len(self._completed_history),
        }
        guard_status_counts = {
            "TOTAL": len(roster),
            "AVAILABLE": sum(1 for g in roster if g["status"] == "AVAILABLE"),
            "ASSIGNED": sum(1 for g in roster if g["status"] == "ASSIGNED"),
            "ON DUTY": sum(1 for g in roster if g["status"] == "ON DUTY"),
            "OFFLINE_UNAVAILABLE": sum(1 for g in roster if g["status"] in ("OFFLINE", "UNAVAILABLE")),
        }
        budget_out = effective_budget if effective_budget is not None else len(roster)
        operational_total = sum(1 for g in roster if g["status"] not in ("OFFLINE", "UNAVAILABLE"))
        approved_out = self._approved_limit if self._approved_limit is not None else budget_out
        if effective_budget is not None and self._approved_limit is None:
            approved_out = effective_budget
        approved_out = max(0, min(int(approved_out), operational_total)) if operational_total > 0 else max(0, int(approved_out))
        assigned_cnt = len(active)
        remaining_approved = max(0, approved_out - assigned_cnt)
        undeployed_cnt = max(0, operational_total - max(approved_out, assigned_cnt))
        return {
            "total_guards": budget_out,
            "total_registered_guards": len(roster),
            "total_available_in_db": operational_total,
            "available_in_db_count": len(all_avail),
            "approved_deployment": approved_out,
            "currently_assigned_guards": assigned_cnt,
            "remaining_approved_guards": remaining_approved,
            "undeployed_guards": undeployed_cnt,
            "deployment_session_id": self._deployment_session_id,
            "available_guards": avail,
            "available_count": len(avail),
            "roster": roster,
            "guard_status_counts": guard_status_counts,
            "active_assignments": active,
            "completed_assignments": completed,
            "assignments": active + completed,
            "status_counts": status_counts,
            "pending_reallocations": [dict(p) for p in self._pending_reallocations.values()],
            "emergency_requests": [dict(e) for e in self._emergency_requests.values() if e.get("status") == "AWAITING_REVIEW"],
            "pending_alert_confirmations": sorted(
                (dict(n) for n in self._active_alert_popups.values() if n.get("status") == "PENDING"),
                key=lambda x: (0 if x.get("is_critical") else 1, -float(x.get("risk_score", 0.0))),
            ),
            "allocation_history": [dict(h) for h in self._allocation_history[-150:]],
            "guard_alerts": [dict(al) for al in self._guard_alerts[:60]],
            "stability_config": {
                "stability_seconds": self.stability_seconds,
                "cooldown_seconds": self.cooldown_seconds,
                "min_assignment_duration": self.min_assignment_duration,
                "initial_allocation_done": self._initial_allocation_done,
            },
        }

    def get_deployment_config(self) -> Dict[str, Any]:
        with self._lock:
            avail_guards = self._available_guard_records_locked()
            operational = [
                g for g in self._guards.values() if g["status"] not in ("OFFLINE", "UNAVAILABLE")
            ]
            assigned_cnt = len(self._active_assignments)
            total_avail_db = len(operational)
            avail_unassigned = len(avail_guards)
            approved = self._approved_limit if self._approved_limit is not None else min(self._budget, total_avail_db)
            approved = max(0, min(int(approved), total_avail_db))
            remaining_approved = max(0, approved - assigned_cnt)
            undeployed = max(0, total_avail_db - max(approved, assigned_cnt))
            sess = None
            if self.db is not None:
                try:
                    sess = self.db.get_video_deployment_session(self._deployment_session_id)
                except Exception:
                    sess = None
            return {
                "session_id": self._deployment_session_id,
                "total_registered_guards": len(self._guards),
                "total_available_in_db": total_avail_db,
                "available_in_db_count": avail_unassigned,
                "approved_guards": approved,
                "currently_assigned_guards": assigned_cnt,
                "remaining_approved_guards": remaining_approved,
                "undeployed_guards": undeployed,
                "session": sess,
            }

    def configure_deployment(
        self,
        approved_guards: int,
        video_source: str = "",
        session_id: Optional[str] = None,
        admin_id: str = "admin",
        release_excess_auto: bool = True,
    ) -> Dict[str, Any]:
        with self._lock:
            requested = int(approved_guards)
            operational = [
                g for g in self._guards.values() if g["status"] not in ("OFFLINE", "UNAVAILABLE")
            ]
            total_avail_db = len(operational)
            if requested < 0:
                raise ValueError("Number of guards to deploy cannot be negative.")
            if requested > total_avail_db:
                raise ValueError(
                    f"Requested deployment ({requested}) exceeds available operational guards in database ({total_avail_db})."
                )

            sid = str(session_id).strip() if session_id else (
                f"VID-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
            )
            self._deployment_session_id = sid
            self._approved_limit = requested
            self._budget = requested

            # If existing automatic assignments exceed the newly approved limit, release excess
            if release_excess_auto and len(self._active_assignments) > requested:
                auto_asgs = [
                    a for a in self._active_assignments.values() if not a.get("manual")
                ]
                for a in auto_asgs:
                    if len(self._active_assignments) <= requested:
                        break
                    self._complete_assignment_locked(
                        a["assignment_id"],
                        reason=f"Deployment limit set to {requested} for session {sid}",
                        event_type="AUTOMATIC REALLOCATION",
                    )

            sess = None
            if self.db is not None:
                try:
                    sess = self.db.create_video_deployment_session(
                        session_id=sid,
                        video_source=video_source,
                        total_available_guards=total_avail_db,
                        approved_guards=requested,
                        admin_id=admin_id,
                    )
                except Exception:
                    sess = None

            self._emit_guard_alert_locked(
                event_type="DEPLOYMENT CONFIGURED",
                zone_id=None,
                severity="INFO",
                risk_level="SAFE",
                guards_count=requested,
                message=f"Admin approved {requested} of {total_avail_db} guards for session {sid} ({max(0, total_avail_db - requested)} remaining undeployed).",
                reason=f"Session {sid} configured by {admin_id}",
                dedup_window_sec=1.0,
            )
            cfg = self.get_deployment_config()
            if sess:
                cfg["session"] = sess
            return cfg

    def approve_additional_deployment(
        self,
        additional_count: Optional[int] = None,
        new_approved_guards: Optional[int] = None,
        admin_id: str = "admin",
        reason: str = "Admin approved additional guard deployment",
    ) -> Dict[str, Any]:
        with self._lock:
            operational = [
                g for g in self._guards.values() if g["status"] not in ("OFFLINE", "UNAVAILABLE")
            ]
            total_avail_db = len(operational)
            cur_approved = self._approved_limit if self._approved_limit is not None else min(self._budget, total_avail_db)
            if new_approved_guards is not None:
                target = int(new_approved_guards)
            elif additional_count is not None:
                target = int(cur_approved) + int(additional_count)
            else:
                raise ValueError("Provide additional_count or new_approved_guards.")

            if target <= cur_approved:
                raise ValueError(f"New approved limit ({target}) must exceed current approved limit ({cur_approved}).")
            if target > total_avail_db:
                raise ValueError(
                    f"Cannot approve {target} guards: only {total_avail_db} operational guards exist in database."
                )

            self._approved_limit = target
            self._budget = target
            if self.db is not None and self._deployment_session_id:
                try:
                    self.db.update_video_deployment_session(
                        session_id=self._deployment_session_id,
                        approved_guards=target,
                        total_available_guards=total_avail_db,
                    )
                except Exception:
                    pass

            self._emit_guard_alert_locked(
                event_type="ADDITIONAL DEPLOYMENT APPROVED",
                zone_id=None,
                severity="INFO",
                risk_level="HIGH RISK",
                guards_count=target,
                message=f"Admin expanded approved deployment from {cur_approved} to {target} guards ({max(0, total_avail_db - target)} undeployed).",
                reason=reason,
                dedup_window_sec=1.0,
            )
            return self.get_deployment_config()

    def get_dispatch_snapshot(self, total_guards: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            if total_guards is not None:
                self._reconcile_roster_locked(max(0, int(total_guards)))
            eff_budget = total_guards if total_guards is not None else (self._budget if self._budget > 0 else len(self._guards))
            return self._snapshot_locked(effective_budget=eff_budget)

    def evaluate_high_alert_notifications(
        self,
        zones: List[Dict[str, Any]],
        zone_risks: Dict[str, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Public wrapper to evaluate HIGH RISK / CRITICAL zones without mutating assignments."""
        with self._lock:
            from core.guard_math import standardize_zone_telemetry
            std_tel = {
                str(z.get("id") or z.get("zone_id")): standardize_zone_telemetry(
                    (zone_risks or {}).get(str(z.get("id") or z.get("zone_id")))
                )
                for z in (zones or [])
                if z.get("id") or z.get("zone_id")
            }
            self._evaluate_high_alert_notifications_locked(zones or [], std_tel, zone_risks or {})
            return self.get_pending_alert_confirmations()

    def _evaluate_high_alert_notifications_locked(
        self,
        zones: List[Dict[str, Any]],
        std_tel: Dict[str, Dict[str, Any]],
        raw_zone_risks: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        avail_list = [dict(g) for g in self._available_guard_records_locked()]
        avail_cnt = len(avail_list)
        now_iso, _ = self._now_strings()

        for z in zones:
            zid = str(z.get("id") or z.get("zone_id") or "").strip()
            if not zid:
                continue
            zname = str(z.get("name") or z.get("zone_name") or zid)
            t_std = std_tel.get(zid, {})
            raw_t = (raw_zone_risks or {}).get(zid, {})
            risk_level = str(t_std.get("risk_level", "SAFE") or "SAFE").upper()
            risk_score = round(float(t_std.get("risk_score", 0.0) or 0.0), 1)

            if risk_level not in ("HIGH RISK", "CRITICAL"):
                # Zone recovered below HIGH RISK -> clear continuing fingerprint so future alert re-notifies
                self._active_alert_popups.pop(zid, None)
                self._dismissed_alert_levels.pop(zid, None)
                continue

            curr_guards = sum(1 for a in self._active_assignments.values() if a["zone_id"] == zid)
            ideal_req = compute_zone_required_guard_count(z, t_std)
            rec_add = max(1, ideal_req - curr_guards)

            shortage = max(0, rec_add - avail_cnt)
            reason = str(
                raw_t.get("primary_reason")
                or raw_t.get("reason")
                or f"{risk_level} crowd condition in {zname} (Risk {risk_score}/100)"
            )

            # Deduplicate continuing alert at same risk level unless escalated (HIGH RISK -> CRITICAL)
            handled_lvl = self._dismissed_alert_levels.get(zid)
            if handled_lvl and RISK_ORDER.get(risk_level, 0) <= RISK_ORDER.get(handled_lvl, 0):
                continue

            existing = self._active_alert_popups.get(zid)
            if existing and existing.get("status") == "PENDING":
                if RISK_ORDER.get(risk_level, 0) <= RISK_ORDER.get(existing.get("risk_level", "SAFE"), 0):
                    # Refresh live counts in-place without generating a duplicate popup
                    existing["current_guards"] = curr_guards
                    existing["ideal_required_guards"] = ideal_req
                    existing["recommended_additional"] = rec_add
                    existing["available_guards_count"] = avail_cnt
                    existing["shortage"] = shortage
                    existing["available_guards"] = avail_list
                    existing["risk_score"] = risk_score
                    continue

            nid = f"ALT-{uuid.uuid4().hex[:8].upper()}"
            notif = {
                "notification_id": nid,
                "zone_id": zid,
                "zone_name": zname,
                "risk_level": risk_level,
                "risk_score": risk_score,
                "is_critical": risk_level == "CRITICAL",
                "current_guards": curr_guards,
                "ideal_required_guards": ideal_req,
                "recommended_additional": rec_add,
                "available_guards_count": avail_cnt,
                "shortage": shortage,
                "available_guards": avail_list,
                "reason": reason,
                "timestamp": now_iso,
                "status": "PENDING",
            }
            self._active_alert_popups[zid] = notif
            self._emit_guard_alert_locked(
                event_type="CRITICAL_ALERT_CONFIRMATION" if risk_level == "CRITICAL" else "HIGH_ALERT_CONFIRMATION",
                zone_id=zid,
                severity="CRITICAL" if risk_level == "CRITICAL" else "HIGH",
                risk_level=risk_level,
                guards_count=rec_add,
                message=(
                    f"{risk_level} in {zname}: {curr_guards} deployed, +{rec_add} recommended "
                    f"({avail_cnt} available{f', shortage {shortage}' if shortage > 0 else ''}). Admin confirmation required."
                ),
                reason=reason,
                dedup_key=f"CONFIRM_POPUP:{zid}:{risk_level}",
                dedup_window_sec=10.0,
            )

    def get_pending_alert_confirmations(self) -> List[Dict[str, Any]]:
        with self._lock:
            avail_list = [dict(g) for g in self._available_guard_records_locked()]
            out = []
            for n in self._active_alert_popups.values():
                if n.get("status") != "PENDING":
                    continue
                item = dict(n)
                item["available_guards"] = avail_list
                item["available_guards_count"] = len(avail_list)
                item["shortage"] = max(0, int(item.get("recommended_additional", 0)) - len(avail_list))
                out.append(item)
            out.sort(key=lambda x: (0 if x.get("is_critical") else 1, -float(x.get("risk_score", 0.0))))
            return out

    def _find_alert_popup_locked(self, notification_id: str) -> Optional[Dict[str, Any]]:
        nid = str(notification_id or "").strip()
        for n in self._active_alert_popups.values():
            if n.get("notification_id") == nid:
                return n
        return None

    def deploy_recommended_for_alert(self, notification_id: str, admin_id: str = "admin") -> Dict[str, Any]:
        with self._lock:
            notif = self._find_alert_popup_locked(notification_id)
            if not notif or notif.get("status") != "PENDING":
                raise ValueError(f"Alert notification '{notification_id}' is not active.")
            avail = self._available_guard_records_locked()
            want = max(1, int(notif.get("recommended_additional", 1) or 1))
            chosen = avail[:want]
            if not chosen:
                raise ValueError("No available guards to deploy. Release or bring guards online first.")

            created = []
            for g_rec in chosen:
                asg = self._create_assignment_locked(
                    guard_rec=g_rec,
                    zone_id=notif["zone_id"],
                    zone_name=notif["zone_name"],
                    risk_level=notif["risk_level"],
                    risk_score=float(notif.get("risk_score", 0.0)),
                    reason=f"Admin confirmed {notif['risk_level']} deployment ({notif['notification_id']})",
                    manual=True,
                    admin_id=admin_id,
                    event_type="HIGH ALERT DEPLOYMENT",
                    previous_risk_level=notif["risk_level"],
                )
                created.append(asg)

            notif["status"] = "DEPLOYED"
            self._dismissed_alert_levels[notif["zone_id"]] = notif["risk_level"]
            self._emit_guard_alert_locked(
                event_type="HIGH ALERT DEPLOYED",
                zone_id=notif["zone_id"],
                severity="INFO",
                risk_level=notif["risk_level"],
                guards_count=len(created),
                message=f"Admin deployed {len(created)} recommended guard(s) to {notif['zone_name']} ({notif['risk_level']}).",
                reason=notif["reason"],
                dedup_window_sec=1.0,
            )
            return {
                "notification": dict(notif),
                "deployed_assignments": created,
                "shortage_remaining": max(0, want - len(created)),
            }

    def deploy_manual_for_alert(
        self,
        notification_id: str,
        guard_ids: List[str],
        admin_id: str = "admin",
        reason: str = "",
    ) -> Dict[str, Any]:
        with self._lock:
            notif = self._find_alert_popup_locked(notification_id)
            if not notif or notif.get("status") != "PENDING":
                raise ValueError(f"Alert notification '{notification_id}' is not active.")
            clean_ids = [str(gid).strip() for gid in (guard_ids or []) if str(gid).strip()]
            if not clean_ids:
                raise ValueError("Select at least one available guard to deploy.")

            # Validate all selected guards are strictly AVAILABLE & unassigned
            targets = []
            for gid in clean_ids:
                g_rec = self._guards.get(gid)
                if not g_rec:
                    raise ValueError(f"Unknown guard '{gid}'.")
                if not g_rec.get("available") or g_rec.get("status") != "AVAILABLE" or g_rec.get("assigned_zone"):
                    raise ValueError(f"Guard {gid} is already assigned or unavailable ({g_rec.get('status')}).")
                targets.append(g_rec)

            created = []
            for g_rec in targets:
                asg = self._create_assignment_locked(
                    guard_rec=g_rec,
                    zone_id=notif["zone_id"],
                    zone_name=notif["zone_name"],
                    risk_level=notif["risk_level"],
                    risk_score=float(notif.get("risk_score", 0.0)),
                    reason=reason or f"Admin manual {notif['risk_level']} selection ({notif['notification_id']})",
                    manual=True,
                    admin_id=admin_id,
                    event_type="HIGH ALERT MANUAL DEPLOYMENT",
                    previous_risk_level=notif["risk_level"],
                )
                created.append(asg)

            notif["status"] = "DEPLOYED"
            self._dismissed_alert_levels[notif["zone_id"]] = notif["risk_level"]
            self._emit_guard_alert_locked(
                event_type="HIGH ALERT MANUAL DEPLOYMENT",
                zone_id=notif["zone_id"],
                severity="INFO",
                risk_level=notif["risk_level"],
                guards_count=len(created),
                message=f"Admin manually deployed {len(created)} guard(s) to {notif['zone_name']} ({notif['risk_level']}).",
                reason=reason or notif["reason"],
                dedup_window_sec=1.0,
            )
            return {"notification": dict(notif), "deployed_assignments": created}

    def dismiss_alert_notification(self, notification_id: str, admin_id: str = "admin") -> Dict[str, Any]:
        with self._lock:
            notif = self._find_alert_popup_locked(notification_id)
            if not notif:
                raise ValueError(f"Unknown alert notification '{notification_id}'.")
            notif["status"] = "DISMISSED"
            self._dismissed_alert_levels[notif["zone_id"]] = notif["risk_level"]
            self._emit_guard_alert_locked(
                event_type="ALERT DISMISSED",
                zone_id=notif["zone_id"],
                severity="INFO",
                risk_level=notif["risk_level"],
                guards_count=0,
                message=f"Admin dismissed {notif['risk_level']} deployment prompt for {notif['zone_name']}.",
                reason=f"Dismissed by {admin_id}",
                dedup_window_sec=1.0,
            )
            return dict(notif)

    def get_deployment_board(
        self,
        zones: Optional[List[Dict[str, Any]]] = None,
        zone_telemetry: Optional[Dict[str, Any]] = None,
        total_guards: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Builds a single, mutually exclusive visual guard deployment board from authoritative state:
        - Every guard appears in exactly one section: deployed in a zone, available_pool, or inactive_pool.
        - Summary cards: total_guards, deployed_guards, available_guards (+ offline/unavailable counts).
        """
        with self._lock:
            roster = [dict(self._guards[k]) for k in sorted(self._guards.keys())]
            active_by_guard: Dict[str, Dict[str, Any]] = {
                a["guard_id"]: dict(a) for a in self._active_assignments.values()
            }

            # Map zone metadata from provided zones, telemetry, or active assignments
            zone_meta: Dict[str, Dict[str, Any]] = {}
            for z in (zones or []):
                zid = str(z.get("zone_id") or z.get("id") or "").strip()
                if not zid:
                    continue
                zone_meta[zid] = {
                    "zone_id": zid,
                    "zone_name": z.get("zone_name") or z.get("name") or zid,
                    "people_count": int(z.get("people_count", 0) or 0),
                    "risk_level": str(z.get("risk_level", "SAFE") or "SAFE").upper(),
                    "risk_score": round(float(z.get("risk_score", 0.0) or 0.0), 1),
                    "required_count": int(z.get("ideal_required_guards") or z.get("required_guards") or z.get("minimum_guards") or 1),
                }

            if zone_telemetry:
                for zid, t in zone_telemetry.items():
                    if not zid:
                        continue
                    cur = zone_meta.setdefault(zid, {
                        "zone_id": zid,
                        "zone_name": t.get("zone_name") or t.get("name") or zid,
                        "people_count": 0,
                        "risk_level": "SAFE",
                        "risk_score": 0.0,
                        "required_count": int(t.get("minimum_guards", 1) or 1),
                    })
                    cur["zone_name"] = t.get("zone_name") or t.get("name") or cur["zone_name"]
                    cur["people_count"] = int(t.get("people_count", t.get("peak_people", cur["people_count"])) or 0)
                    cur["risk_level"] = str(t.get("risk_level", cur["risk_level"]) or "SAFE").upper()
                    cur["risk_score"] = round(float(t.get("risk_score", cur["risk_score"]) or 0.0), 1)
                    if t.get("ideal_required_guards") is not None or t.get("required_guards") is not None:
                        cur["required_count"] = int(t.get("ideal_required_guards") or t.get("required_guards") or cur["required_count"])

            for asg in active_by_guard.values():
                zid = str(asg.get("zone_id") or "").strip()
                if zid and zid not in zone_meta:
                    zone_meta[zid] = {
                        "zone_id": zid,
                        "zone_name": asg.get("zone_name") or zid,
                        "people_count": 0,
                        "risk_level": str(asg.get("risk_level", "SAFE") or "SAFE").upper(),
                        "risk_score": round(float(asg.get("risk_score", 0.0) or 0.0), 1),
                        "required_count": 1,
                    }

            zone_guards: Dict[str, List[Dict[str, Any]]] = {zid: [] for zid in zone_meta}
            deployed_ids = set()
            available_pool: List[Dict[str, Any]] = []
            inactive_pool: List[Dict[str, Any]] = []

            for g in roster:
                gid = g["guard_id"]
                asg = active_by_guard.get(gid)
                raw_status = str(g.get("status", "AVAILABLE")).upper()
                if asg and asg.get("zone_id"):
                    zid = str(asg["zone_id"])
                    deployed_ids.add(gid)
                    zone_guards.setdefault(zid, []).append({
                        "guard_id": gid,
                        "guard_name": g["guard_name"],
                        "status": "Deployed",
                        "raw_status": raw_status,
                        "allocation_type": asg.get("allocation_type") or g.get("allocation_type") or "Automatic",
                        "assigned_at": asg.get("assigned_at") or g.get("assigned_at") or "",
                        "assigned_time": asg.get("assigned_time") or "",
                        "assignment_id": asg.get("assignment_id"),
                        "assignment_status": asg.get("status", "Pending"),
                        "zone_id": zid,
                        "zone_name": zone_meta.get(zid, {}).get("zone_name", zid),
                        "reason": asg.get("reason", ""),
                    })
                elif raw_status == "AVAILABLE":
                    available_pool.append({
                        "guard_id": gid,
                        "guard_name": g["guard_name"],
                        "status": "Available",
                        "raw_status": "AVAILABLE",
                        "allocation_type": "Unassigned",
                        "assigned_at": None,
                        "zone_id": None,
                    })
                else:
                    label = "Offline" if raw_status == "OFFLINE" else "Unavailable"
                    inactive_pool.append({
                        "guard_id": gid,
                        "guard_name": g["guard_name"],
                        "status": label,
                        "raw_status": raw_status,
                        "allocation_type": "Inactive",
                        "assigned_at": None,
                        "zone_id": None,
                    })

            zones_board = []
            for zid in sorted(zone_meta.keys()):
                zm = dict(zone_meta[zid])
                g_list = sorted(zone_guards.get(zid, []), key=lambda item: item["guard_id"])
                zm["assigned_count"] = len(g_list)
                zm["assigned_guards"] = g_list
                zones_board.append(zm)

            configured_total = (
                int(total_guards)
                if total_guards is not None
                else (int(self._approved_limit) if self._approved_limit is not None else len(roster))
            )
            if configured_total >= 0 and configured_total < len(roster):
                effective_total = max(configured_total, len(deployed_ids))
                available_pool = available_pool[: max(0, effective_total - len(deployed_ids))]
            else:
                effective_total = len(roster)

            return {
                "summary": {
                    "total_guards": effective_total,
                    "deployed_guards": len(deployed_ids),
                    "available_guards": len(available_pool),
                    "offline_guards": sum(1 for x in inactive_pool if x["raw_status"] == "OFFLINE"),
                    "unavailable_guards": sum(1 for x in inactive_pool if x["raw_status"] == "UNAVAILABLE"),
                },
                "zones_board": zones_board,
                "available_pool": available_pool,
                "inactive_pool": inactive_pool,
            }

    def allocate(
        self,
        zones: List[Dict],
        zone_risks: Dict[str, Dict],
        total_guards: int = 10,
        manual_overrides: Optional[Dict[str, int]] = None,
        hold_reserve_when_idle: bool = True,
        now: Optional[float] = None,
        is_initial: Optional[bool] = None,
    ) -> Dict:
        with self._lock:
            ts = float(now) if now is not None else time.time()
            requested_budget = max(0, int(total_guards))
            self._reconcile_roster_locked(requested_budget)

            operational_guards = [
                g for g in self._guards.values() if g["status"] not in ("OFFLINE", "UNAVAILABLE")
            ]
            # Effective operational pool respects both requested budget and operational roster
            if self.db is not None and self._guards:
                budget = min(requested_budget, len(operational_guards)) if requested_budget > 0 else 0
            else:
                budget = requested_budget

            if not zones or budget <= 0:
                for aid in list(self._active_assignments.keys()):
                    if not self._active_assignments[aid].get("manual"):
                        self._complete_assignment_locked(aid, reason="Zero active zones or budget")
                snap = self._snapshot_locked(effective_budget=requested_budget)
                return {
                    "total_available_guards": requested_budget,
                    "total_guards": requested_budget,
                    "allocated_guards": len(snap["active_assignments"]),
                    "assigned_guards": len(snap["active_assignments"]),
                    "unallocated_guards": snap["available_count"],
                    "unassigned_guards": snap["available_count"],
                    "remaining_guards": snap["available_count"],
                    "reallocation_reason": "No guards or zones available.",
                    "allocations": [],
                    "zone_breakdown": [],
                    **snap,
                    "available_guard_count": snap["available_count"],
                }

            dist = compute_guard_distribution(
                zones=zones,
                telemetry_by_zone=zone_risks or {},
                total_guards=budget,
                manual_overrides=manual_overrides,
                hold_reserve_when_idle=hold_reserve_when_idle,
            )
            desired_allocations = dict(dist["allocations"])
            std_tel = dist["standardized_telemetry"]
            locked_zones = set(dist["locked_zones"])

            # Count protected manual assignments per zone
            manual_by_zone: Dict[str, int] = {}
            for asg in self._active_assignments.values():
                if asg.get("manual"):
                    manual_by_zone[asg["zone_id"]] = manual_by_zone.get(asg["zone_id"], 0) + 1

            # Ensure desired_allocations never undercuts protected manual assignments
            unalloc_des = max(0, budget - sum(desired_allocations.values()))
            for zid, man_cnt in manual_by_zone.items():
                if zid not in desired_allocations:
                    continue
                deficit = man_cnt - int(desired_allocations.get(zid, 0))
                if deficit <= 0:
                    continue
                if unalloc_des > 0:
                    take = min(deficit, unalloc_des)
                    desired_allocations[zid] += take
                    unalloc_des -= take
                    deficit -= take
                if deficit > 0:
                    donors = sorted(
                        (oz for oz in desired_allocations if oz != zid and oz not in locked_zones),
                        key=lambda oz: std_tel.get(oz, {}).get("risk_score", 0.0),
                    )
                    for oz in donors:
                        if deficit <= 0:
                            break
                        spare = max(0, int(desired_allocations[oz]) - manual_by_zone.get(oz, 0))
                        if spare > 0:
                            give = min(deficit, spare)
                            desired_allocations[oz] -= give
                            desired_allocations[zid] += give
                            deficit -= give

            zone_lookup = {z["id"]: z for z in zones}
            # Remove stale automatic dispatches for deleted zones
            for aid, asg in list(self._active_assignments.items()):
                if asg["zone_id"] not in zone_lookup and not asg.get("manual"):
                    self._complete_assignment_locked(aid, reason="Zone removed")

            zones_changed = bool(self.previous_allocations) and set(zone_lookup.keys()) != set(self.previous_allocations.keys())
            budget_changed = self._last_allocated_budget is not None and requested_budget != self._last_allocated_budget
            explicit_override = bool(manual_overrides)
            if is_initial is not None:
                do_initial = bool(is_initial)
            else:
                do_initial = (not self._initial_allocation_done) or zones_changed or budget_changed or explicit_override
            self._last_allocated_budget = requested_budget

            # Refresh risk metadata on active assignments
            for a in self._active_assignments.values():
                zid = a["zone_id"]
                if zid in zone_lookup:
                    t_std = std_tel.get(zid, {})
                    a["zone_name"] = zone_lookup[zid].get("name", zid)
                    a["risk_level"] = str(t_std.get("risk_level", "SAFE"))
                    a["risk_score"] = round(float(t_std.get("risk_score", 0.0)), 1)

            if do_initial:
                # INITIAL ALLOCATION: immediately satisfy desired_allocations
                for zid, z in zone_lookup.items():
                    target_cnt = int(desired_allocations.get(zid, 0))
                    z_asgs = [a for a in self._active_assignments.values() if a["zone_id"] == zid]
                    if len(z_asgs) > target_cnt:
                        excess = len(z_asgs) - target_cnt
                        auto_rem = sorted(
                            (a for a in z_asgs if not a.get("manual")),
                            key=lambda a: (_STATUS_ORDER.get(a["status"], 0), a["guard_id"]),
                            reverse=True,
                        )
                        for a in auto_rem[:excess]:
                            self._complete_assignment_locked(
                                a["assignment_id"], reason="Initial quota adjustment", event_type="INITIAL ALLOCATION"
                            )
                for z in zones:
                    zid = z["id"]
                    t_std = std_tel.get(zid, {})
                    r_level = str(t_std.get("risk_level", "SAFE"))
                    r_score = round(float(t_std.get("risk_score", 0.0)), 1)
                    target_cnt = int(desired_allocations.get(zid, 0))
                    z_asgs = [a for a in self._active_assignments.values() if a["zone_id"] == zid]
                    need = target_cnt - len(z_asgs)
                    if need > 0:
                        avail = self._available_guard_records_locked()
                        for g_rec in avail[:need]:
                            self._create_assignment_locked(
                                guard_rec=g_rec,
                                zone_id=zid,
                                zone_name=z.get("name", zid),
                                risk_level=r_level,
                                risk_score=r_score,
                                reason=f"Initial sector allocation ({r_level})",
                                manual=False,
                                event_type="INITIAL ALLOCATION",
                                now_ts=ts,
                            )
                    self._committed_zone_risks[zid] = r_level
                    self._last_zone_reallocation_ts[zid] = ts
                self._initial_allocation_done = True
                self._pending_reallocations.clear()
                self._emit_guard_alert_locked(
                    event_type="INITIAL ALLOCATION",
                    zone_id="ALL",
                    severity="INFO",
                    risk_level="SAFE",
                    guards_count=len(self._active_assignments),
                    message=f"Initial guard allocation complete: {len(self._active_assignments)} assigned across {len(zones)} zones.",
                    reason="Initial video/session allocation",
                    dedup_key=f"INIT:{len(self._active_assignments)}:{len(zones)}",
                    dedup_window_sec=5.0,
                )
            else:
                # SUSTAINED STABILITY & MINIMAL-CHANGE REALLOCATION
                for z in zones:
                    zid = z["id"]
                    t_std = std_tel.get(zid, {})
                    new_risk = str(t_std.get("risk_level", "SAFE"))
                    r_score = round(float(t_std.get("risk_score", 0.0)), 1)
                    prev_risk = self._committed_zone_risks.get(zid, new_risk)
                    z_asgs = [a for a in self._active_assignments.values() if a["zone_id"] == zid]
                    curr_cnt = len(z_asgs)
                    target_cnt = int(desired_allocations.get(zid, 0))

                    # Check if a meaningful change is needed
                    risk_escalated = RISK_ORDER.get(new_risk, 0) > RISK_ORDER.get(prev_risk, 0)
                    needs_more = target_cnt > curr_cnt and (risk_escalated or new_risk in ("HIGH RISK", "CRITICAL") or curr_cnt == 0)

                    if needs_more:
                        pend = self._pending_reallocations.get(zid)
                        if pend is None:
                            self._pending_reallocations[zid] = {
                                "zone_id": zid,
                                "zone_name": z.get("name", zid),
                                "started_at_ts": ts,
                                "started_at": self._now_strings()[0],
                                "elapsed_seconds": 0.0,
                                "required_seconds": self.stability_seconds,
                                "remaining_seconds": round(self.stability_seconds, 1),
                                "current_guards": curr_cnt,
                                "target_guards": target_cnt,
                                "delta_guards": target_cnt - curr_cnt,
                                "from_risk": prev_risk,
                                "to_risk": new_risk,
                                "risk_score": r_score,
                                "status": "VALIDATING",
                                "reason": f"Sustained {new_risk} ({r_score}/100) validation",
                            }
                            self._emit_guard_alert_locked(
                                event_type="SUSTAINED CROWD INCREASE",
                                zone_id=zid,
                                severity="WARNING" if new_risk != "CRITICAL" else "CRITICAL",
                                risk_level=new_risk,
                                guards_count=target_cnt - curr_cnt,
                                message=f"Sustained crowd increase detected in {z.get('name', zid)} ({new_risk}); validating for {self.stability_seconds:.1f}s.",
                                reason=f"Risk {prev_risk} -> {new_risk}",
                                dedup_key=f"PEND:{zid}:{new_risk}",
                                dedup_window_sec=self.stability_seconds,
                            )
                        else:
                            elapsed = max(0.0, ts - float(pend["started_at_ts"]))
                            pend["elapsed_seconds"] = round(elapsed, 1)
                            pend["remaining_seconds"] = round(max(0.0, self.stability_seconds - elapsed), 1)
                            pend["target_guards"] = target_cnt
                            pend["delta_guards"] = target_cnt - curr_cnt
                            pend["to_risk"] = new_risk
                            pend["risk_score"] = r_score

                            last_re_ts = self._last_zone_reallocation_ts.get(zid, -1e9)
                            in_cooldown = (ts - last_re_ts) < self.cooldown_seconds

                            if elapsed >= self.stability_seconds and not in_cooldown:
                                # Validation complete! Apply minimal-change delta
                                need = target_cnt - curr_cnt
                                avail = self._available_guard_records_locked()
                                added = 0
                                for g_rec in avail[:need]:
                                    self._create_assignment_locked(
                                        guard_rec=g_rec,
                                        zone_id=zid,
                                        zone_name=z.get("name", zid),
                                        risk_level=new_risk,
                                        risk_score=r_score,
                                        reason=f"Sustained {new_risk} confirmed after {elapsed:.1f}s",
                                        manual=False,
                                        previous_risk_level=prev_risk,
                                        event_type="AUTOMATIC REALLOCATION",
                                        now_ts=ts,
                                    )
                                    added += 1

                                # If still short, check excess automatic guards in lower-risk zones past min_assignment_duration
                                still_need = need - added
                                if still_need > 0:
                                    donor_zones = sorted(
                                        (oz for oz in zone_lookup if oz != zid),
                                        key=lambda oz: std_tel.get(oz, {}).get("risk_score", 0.0),
                                    )
                                    for oz in donor_zones:
                                        if still_need <= 0:
                                            break
                                        oz_target = int(desired_allocations.get(oz, 0))
                                        oz_asgs = [a for a in self._active_assignments.values() if a["zone_id"] == oz]
                                        if len(oz_asgs) > oz_target:
                                            movable = [
                                                a for a in oz_asgs
                                                if not a.get("manual")
                                                and (ts - float(a.get("assigned_ts", ts))) >= self.min_assignment_duration
                                            ]
                                            for ma in movable[: min(still_need, len(oz_asgs) - oz_target)]:
                                                self._complete_assignment_locked(
                                                    ma["assignment_id"],
                                                    reason=f"Reassigned to {zid} ({new_risk})",
                                                    event_type="AUTOMATIC REALLOCATION",
                                                )
                                                g_free = self._guards.get(ma["guard_id"])
                                                if g_free and g_free["available"]:
                                                    self._create_assignment_locked(
                                                        guard_rec=g_free,
                                                        zone_id=zid,
                                                        zone_name=z.get("name", zid),
                                                        risk_level=new_risk,
                                                        risk_score=r_score,
                                                        reason=f"Minimal-change shift from {oz} to {zid}",
                                                        manual=False,
                                                        previous_risk_level=prev_risk,
                                                        event_type="AUTOMATIC REALLOCATION",
                                                        now_ts=ts,
                                                    )
                                                    added += 1
                                                    still_need -= 1

                                if still_need > 0:
                                    self._emit_guard_alert_locked(
                                        event_type="INSUFFICIENT GUARDS",
                                        zone_id=zid,
                                        severity="HIGH RISK",
                                        risk_level=new_risk,
                                        guards_count=still_need,
                                        message=f"Insufficient available guards for {z.get('name', zid)}: {still_need} more needed ({new_risk}).",
                                        reason="Reserve pool exhausted or manual assignments protected",
                                        dedup_key=f"INSUFF:{zid}:{still_need}",
                                    )
                                    if new_risk == "CRITICAL" and any(a.get("manual") for a in self._active_assignments.values()):
                                        self.request_emergency_escalation(
                                            zone_id=zid,
                                            requested_guards=still_need,
                                            reason=f"CRITICAL zone {z.get('name', zid)} needs {still_need} additional guard(s); manual assignments protected.",
                                            zone_name=z.get("name", zid),
                                        )

                                self._committed_zone_risks[zid] = new_risk
                                self._last_zone_reallocation_ts[zid] = ts
                                self._pending_reallocations.pop(zid, None)
                    else:
                        # Condition returned to normal or within hysteresis -> cancel pending reallocation
                        self._pending_reallocations.pop(zid, None)

                        # De-escalate only if risk actually dropped and past min_assignment_duration
                        risk_dropped = RISK_ORDER.get(new_risk, 0) < RISK_ORDER.get(prev_risk, 0)
                        if target_cnt < curr_cnt and risk_dropped:
                            last_re_ts = self._last_zone_reallocation_ts.get(zid, -1e9)
                            if (ts - last_re_ts) >= self.cooldown_seconds:
                                excess = curr_cnt - target_cnt
                                removable = [
                                    a for a in z_asgs
                                    if not a.get("manual")
                                    and (ts - float(a.get("assigned_ts", ts))) >= self.min_assignment_duration
                                ]
                                for a in removable[:excess]:
                                    self._complete_assignment_locked(
                                        a["assignment_id"],
                                        reason=f"Risk de-escalated ({prev_risk} -> {new_risk})",
                                        event_type="AUTOMATIC REALLOCATION",
                                    )
                                self._committed_zone_risks[zid] = new_risk
                                self._last_zone_reallocation_ts[zid] = ts

            # Compute actual committed per-zone allocations
            actual_allocations: Dict[str, int] = {
                z["id"]: sum(1 for a in self._active_assignments.values() if a["zone_id"] == z["id"])
                for z in zones
            }
            allocated_total = sum(actual_allocations.values())
            raw_unallocated = len(self._available_guard_records_locked())
            unallocated = min(raw_unallocated, max(0, requested_budget - allocated_total))

            crit_zones = [
                z["id"] for z in zones
                if std_tel.get(z["id"], {}).get("risk_level") == "CRITICAL"
            ]
            if self._pending_reallocations:
                pz = next(iter(self._pending_reallocations.values()))
                self.reallocation_reason = (
                    f"Validating {pz['to_risk']} in {pz['zone_id']} "
                    f"({pz['elapsed_seconds']:.1f}/{pz['required_seconds']:.1f}s stability check)."
                )
            elif crit_zones:
                wz = crit_zones[0]
                self.reallocation_reason = (
                    f"Guard allocation active: {wz} has {actual_allocations.get(wz, 0)} guard(s) for CRITICAL risk."
                )
            elif unallocated > 0:
                self.reallocation_reason = (
                    f"Stable allocation: {allocated_total} guards assigned, {unallocated} available in reserve."
                )
            elif self.previous_allocations != actual_allocations:
                self.reallocation_reason = "Minimal-change guard allocation updated."

            self.previous_allocations = actual_allocations.copy()
            self._evaluate_high_alert_notifications_locked(zones, std_tel, zone_risks)

            snap = self._snapshot_locked(effective_budget=requested_budget)
            result_list = []
            total_unmet = 0
            unmet_zones: List[str] = []
            for z in zones:
                zid = z["id"]
                t_std = std_tel.get(zid, {})
                cnt = actual_allocations.get(zid, 0)
                req_cnt = int(desired_allocations.get(zid, 0))
                ideal_req = compute_zone_required_guard_count(z, t_std)
                unmet_cnt = max(0, ideal_req - cnt)
                if unmet_cnt > 0:
                    total_unmet += unmet_cnt
                    unmet_zones.append(f"{z.get('name', zid)} (+{unmet_cnt})")
                z_dispatches = [
                    {
                        "guard_id": a["guard_id"],
                        "guard_name": a["guard_name"],
                        "assignment_id": a["assignment_id"],
                        "status": a["status"],
                        "allocation_type": a.get("allocation_type", "Automatic"),
                        "assigned_at": a.get("assigned_at"),
                    }
                    for a in snap["active_assignments"]
                    if a["zone_id"] == zid
                ]
                result_list.append({
                    "zone_id": zid,
                    "zone_name": z.get("name", zid),
                    "risk_level": t_std.get("risk_level", "SAFE"),
                    "risk_score": round(float(t_std.get("risk_score", 0.0)), 1),
                    "people_count": int(t_std.get("people_count", 0)),
                    "utilization": round(float(t_std.get("utilization", 0.0)), 1),
                    "abnormal_movement_score": round(float(t_std.get("abnormal_movement_score", 0.0)), 1),
                    "minimum_guards": int(z.get("minimum_guards", 1)),
                    "manual_override": zid in locked_zones or zid in manual_by_zone,
                    "required_guards": req_cnt,
                    "ideal_required_guards": ideal_req,
                    "unmet_guards": unmet_cnt,
                    "recommended_guards": cnt,
                    "allocated_guards": cnt,
                    "guards": cnt,
                    "priority": z.get("priority", 2),
                    "assigned_guard_ids": [d["guard_id"] for d in z_dispatches],
                    "dispatches": z_dispatches,
                })

            additional_needed = total_unmet > 0 and snap["undeployed_guards"] > 0
            if total_unmet > 0:
                self._emit_guard_alert_locked(
                    event_type="ADDITIONAL DEPLOYMENT NEEDED",
                    zone_id=None,
                    severity="WARNING",
                    risk_level="HIGH RISK" if crit_zones else "WARNING",
                    guards_count=total_unmet,
                    message=(
                        f"Approved limit ({requested_budget}) reached: {total_unmet} additional guard(s) needed for "
                        f"{', '.join(unmet_zones)}. Admin confirmation required to deploy from undeployed reserve ({snap['undeployed_guards']})."
                    ),
                    reason="Zone operational requirements exceed admin-approved deployment limit",
                    dedup_key=f"ADDITIONAL_NEEDED:{requested_budget}:{total_unmet}",
                    dedup_window_sec=15.0,
                )

            return {
                "total_available_guards": requested_budget,
                "total_guards": requested_budget,
                "allocated_guards": allocated_total,
                "assigned_guards": allocated_total,
                "unallocated_guards": unallocated,
                "unassigned_guards": unallocated,
                "remaining_guards": unallocated,
                "unmet_requirements": total_unmet,
                "additional_deployment_needed": additional_needed,
                "reallocation_reason": self.reallocation_reason,
                "allocations": result_list,
                "zone_breakdown": [
                    {
                        "zone_id": r["zone_id"],
                        "zone_name": r["zone_name"],
                        "assigned_guards": r["recommended_guards"],
                        "required_guards": r["required_guards"],
                        "ideal_required_guards": r["ideal_required_guards"],
                        "unmet_guards": r["unmet_guards"],
                    }
                    for r in result_list
                ],
                **snap,
                "deployment_board": self.get_deployment_board(
                    zones=result_list, zone_telemetry=std_tel, total_guards=requested_budget
                ),
                "available_guard_count": snap["available_count"],
            }
