import sqlite3
import os
import json
import threading
from typing import List, Optional, Dict, Any
from datetime import datetime
from core.paths import DB_PATH, ZONES_JSON, resolve_path
from src.database.models import (
    Facility, Zone, Guard, Observation, RiskRecord,
    Alert, Recommendation, RecoveryRecord, SystemEvent
)
from src.utils.logger import logger


class _ConnectionContext:
    """Thin wrapper around sqlite3.Connection.

    Used as ``with db.get_connection() as conn:`` -> commits on success,
    rolls back on error, and ALWAYS closes the connection (unless it is the
    shared in-memory connection). Attribute access is delegated to the real
    connection, so ``conn.cursor()``, ``conn.execute()`` and ``conn.commit()``
    keep working."""

    def __init__(self, conn: sqlite3.Connection, shared: bool = False, lock=None):
        self._conn = conn
        self._shared = shared
        self._lock = lock
        self._closed = False

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def __enter__(self):
        if self._lock is not None:
            self._lock.acquire()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self._conn.commit()
            else:
                self._conn.rollback()
        finally:
            try:
                if not self._shared:
                    self.close()
            finally:
                if self._lock is not None:
                    self._lock.release()
        return False

    def close(self):
        if not self._closed and not self._shared:
            self._closed = True
            self._conn.close()


class _PathLocks:
    """Process-wide re-entrant locks keyed by normalized DB file path to prevent
    intra-process multi-threaded SQLite write contention on Windows."""
    _guard = threading.Lock()
    _locks: Dict[str, threading.RLock] = {}

    @classmethod
    def for_path(cls, path: str) -> threading.RLock:
        key = os.path.normcase(os.path.abspath(path))
        with cls._guard:
            lock = cls._locks.get(key)
            if lock is None:
                lock = threading.RLock()
                cls._locks[key] = lock
            return lock


class DatabaseManager:
    """SQLite Database Manager for CrowdNex persistence."""

    def __init__(self, db_path: Optional[str] = None):
        db_path = db_path or DB_PATH
        self.is_memory = db_path == ":memory:"
        self.db_path = db_path if self.is_memory else resolve_path(db_path)
        if not self.is_memory:
            d = os.path.dirname(self.db_path)
            if d:
                os.makedirs(d, exist_ok=True)
        self._mem_conn: Optional[sqlite3.Connection] = None
        self._lock = threading.RLock() if self.is_memory else _PathLocks.for_path(self.db_path)
        self._wal_initialized = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=not self.is_memory)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=10000;")
        if not self.is_memory and not self._wal_initialized:
            conn.execute("PRAGMA journal_mode=WAL;")
            self._wal_initialized = True
        return conn

    def get_connection(self) -> _ConnectionContext:
        if self.is_memory:
            if self._mem_conn is None:
                self._mem_conn = self._connect()
            return _ConnectionContext(self._mem_conn, shared=True, lock=self._lock)
        return _ConnectionContext(self._connect(), shared=False, lock=self._lock)

    def close(self):
        if self._mem_conn is not None:
            self._mem_conn.close()
            self._mem_conn = None
    def _init_db(self):
        """Creates SQLite tables and seeds initial data if empty."""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS facility (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                facility_type TEXT NOT NULL,
                total_guards INTEGER DEFAULT 20,
                created_at TEXT NOT NULL
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS zones (
                id TEXT PRIMARY KEY,
                facility_id TEXT NOT NULL,
                name TEXT NOT NULL,
                area REAL NOT NULL,
                capacity INTEGER NOT NULL,
                expected_direction TEXT DEFAULT 'RIGHT',
                minimum_guards INTEGER DEFAULT 1,
                priority INTEGER DEFAULT 1,
                x1 REAL DEFAULT 0,
                y1 REAL DEFAULT 0,
                x2 REAL DEFAULT 640,
                y2 REAL DEFAULT 360,
                FOREIGN KEY (facility_id) REFERENCES facility(id)
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS guards (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                status TEXT DEFAULT 'AVAILABLE',
                assigned_zone TEXT,
                manual_override INTEGER DEFAULT 0,
                allocation_type TEXT DEFAULT 'Automatic',
                assigned_at TEXT,
                created_at TEXT,
                updated_at TEXT
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                zone_id TEXT NOT NULL,
                people_count INTEGER NOT NULL,
                density REAL NOT NULL,
                density_change REAL DEFAULT 0.0,
                movement_score REAL DEFAULT 0.0,
                counterflow_ratio REAL DEFAULT 0.0,
                abnormal_movement INTEGER DEFAULT 0,
                sound_intensity REAL DEFAULT 0.0
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS risk_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                zone_id TEXT NOT NULL,
                risk_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                density_score REAL DEFAULT 0.0,
                density_change_score REAL DEFAULT 0.0,
                movement_score REAL DEFAULT 0.0,
                counterflow_score REAL DEFAULT 0.0,
                audio_score REAL DEFAULT 0.0,
                primary_reason TEXT DEFAULT ''
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                zone_id TEXT NOT NULL,
                severity TEXT NOT NULL,
                risk_score REAL NOT NULL,
                message TEXT NOT NULL,
                status TEXT DEFAULT 'ACTIVE'
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                zone_id TEXT NOT NULL,
                priority TEXT NOT NULL,
                action TEXT NOT NULL,
                reason TEXT NOT NULL,
                status TEXT DEFAULT 'ACTIVE'
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS recovery_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                zone_id TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT,
                previous_risk TEXT NOT NULL,
                final_risk TEXT NOT NULL,
                stable_seconds REAL DEFAULT 0.0,
                status TEXT DEFAULT 'IN_PROGRESS'
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS system_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                zone_id TEXT,
                message TEXT NOT NULL
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS live_sessions (
                session_id TEXT PRIMARY KEY,
                start_time TEXT NOT NULL,
                end_time TEXT,
                source TEXT NOT NULL,
                peak_people INTEGER DEFAULT 0,
                peak_risk REAL DEFAULT 0.0,
                total_alerts INTEGER DEFAULT 0,
                critical_events INTEGER DEFAULT 0
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS video_deployment_sessions (
                session_id TEXT PRIMARY KEY,
                video_source TEXT,
                total_available_guards INTEGER NOT NULL,
                approved_guards INTEGER NOT NULL,
                undeployed_guards INTEGER NOT NULL,
                status TEXT DEFAULT 'ACTIVE',
                admin_id TEXT DEFAULT 'admin',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS guard_assignments (
                assignment_id TEXT PRIMARY KEY,
                guard_id TEXT NOT NULL,
                guard_name TEXT DEFAULT '',
                zone_id TEXT NOT NULL,
                zone_name TEXT DEFAULT '',
                risk_level TEXT DEFAULT 'SAFE',
                risk_score REAL DEFAULT 0.0,
                reason TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'Pending',
                allocation_type TEXT DEFAULT 'Automatic',
                assigned_at TEXT NOT NULL,
                released_at TEXT,
                assigned_by TEXT DEFAULT 'system',
                acknowledged INTEGER DEFAULT 0,
                acknowledged_at TEXT,
                on_duty_at TEXT,
                completed_at TEXT,
                manual INTEGER DEFAULT 0
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS allocation_history (
                event_id TEXT PRIMARY KEY,
                guard_id TEXT NOT NULL,
                guard_name TEXT DEFAULT '',
                previous_zone_id TEXT,
                new_zone_id TEXT,
                previous_status TEXT DEFAULT '',
                new_status TEXT DEFAULT '',
                allocation_type TEXT DEFAULT 'Automatic',
                event_type TEXT NOT NULL,
                reason TEXT DEFAULT '',
                previous_risk_level TEXT DEFAULT '',
                new_risk_level TEXT DEFAULT '',
                admin_id TEXT,
                timestamp TEXT NOT NULL
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS admin_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT DEFAULT 'admin',
                is_active INTEGER DEFAULT 1,
                failed_attempts INTEGER DEFAULT 0,
                locked_until REAL DEFAULT 0.0,
                last_login_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS auth_sessions (
                session_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                csrf_token TEXT NOT NULL,
                remember_me INTEGER DEFAULT 0,
                ip_address TEXT DEFAULT '',
                user_agent TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                expires_at REAL NOT NULL,
                revoked INTEGER DEFAULT 0,
                FOREIGN KEY (user_id) REFERENCES admin_users(id) ON DELETE CASCADE
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS auth_rate_limits (
                rate_key TEXT PRIMARY KEY,
                attempts INTEGER DEFAULT 0,
                window_start REAL NOT NULL,
                locked_until REAL DEFAULT 0.0
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS guard_alerts (
                alert_id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                zone_id TEXT,
                severity TEXT DEFAULT 'INFO',
                risk_level TEXT DEFAULT '',
                guards_count INTEGER DEFAULT 0,
                message TEXT NOT NULL,
                reason TEXT DEFAULT '',
                acknowledged INTEGER DEFAULT 0,
                timestamp TEXT NOT NULL
            );
            """)

            # Backward-compatible schema migrations for existing databases
            self._ensure_columns(cursor, "guards", {
                "allocation_type": "TEXT DEFAULT 'Automatic'",
                "assigned_at": "TEXT",
                "created_at": "TEXT",
                "updated_at": "TEXT",
            })
            self._ensure_columns(cursor, "guard_assignments", {
                "allocation_type": "TEXT DEFAULT 'Automatic'",
                "released_at": "TEXT",
                "assigned_by": "TEXT DEFAULT 'system'",
            })

            conn.commit()

        self._seed_default_data()

    @staticmethod
    def _ensure_columns(cursor, table_name: str, columns: dict):
        existing = {row[1] for row in cursor.execute(f"PRAGMA table_info({table_name});").fetchall()}
        for col_name, col_def in columns.items():
            if col_name not in existing:
                cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def};")

    def _seed_default_data(self):
        """Seeds initial facility, zones, and guards if database is brand new."""
        facility = self.get_facility()
        if not facility:
            logger.info("Seeding default Facility, Zones, and Guards...")
            self.save_facility(Facility(
                id="FAC_MAIN",
                name="College Festival Ground",
                facility_type="Open Ground",
                total_guards=20
            ))

            zones_file = ZONES_JSON
            if os.path.exists(zones_file):
                with open(zones_file, "r", encoding="utf-8") as f:
                    zones_data = json.load(f)
                    raw_zones = zones_data if isinstance(zones_data, list) else zones_data.get("zones", [])
                    for z_item in raw_zones:
                        self.save_zone(Zone(
                            id=z_item["id"],
                            facility_id="FAC_MAIN",
                            name=z_item["name"],
                            area=z_item["area"],
                            capacity=z_item["capacity"],
                            expected_direction=z_item.get("expected_direction", "RIGHT"),
                            minimum_guards=z_item.get("minimum_guards", 1),
                            priority=z_item.get("priority", 1),
                            x1=z_item.get("x1", 0.0),
                            y1=z_item.get("y1", 0.0),
                            x2=z_item.get("x2", 640.0),
                            y2=z_item.get("y2", 360.0)
                        ))
            
            # Seed 20 guards with persistent GRD-1001+ IDs
            now_iso = datetime.now().isoformat(timespec="seconds")
            for i in range(1, 21):
                self.save_guard(Guard(
                    id=f"GRD-{1000 + i}",
                    name=f"Guard Officer {i:02d}",
                    status="AVAILABLE",
                    assigned_zone=None,
                    manual_override=False,
                    allocation_type="Automatic",
                    assigned_at=None,
                    created_at=now_iso,
                    updated_at=now_iso,
                ))

            self.log_event("SYSTEM", None, "System initialized with default configuration.")

    # --- Facility CRUD ---
    def get_facility(self) -> Optional[Facility]:
        with self.get_connection() as conn:
            row = conn.cursor().execute("SELECT * FROM facility LIMIT 1;").fetchone()
            if row:
                return Facility(
                    id=row["id"],
                    name=row["name"],
                    facility_type=row["facility_type"],
                    total_guards=row["total_guards"],
                    created_at=row["created_at"]
                )
        return None

    def save_facility(self, fac: Facility):
        with self.get_connection() as conn:
            conn.cursor().execute("""
                INSERT INTO facility (id, name, facility_type, total_guards, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    facility_type = excluded.facility_type,
                    total_guards = excluded.total_guards,
                    created_at = excluded.created_at;
            """, (fac.id, fac.name, fac.facility_type, fac.total_guards, fac.created_at))
            conn.commit()

    # --- Zones CRUD ---
    def get_zones(self) -> List[Zone]:
        return self.get_all_zones()

    def get_all_zones(self) -> List[Zone]:
        with self.get_connection() as conn:
            rows = conn.cursor().execute("SELECT * FROM zones ORDER BY id;").fetchall()
            return [
                Zone(
                    id=r["id"],
                    facility_id=r["facility_id"],
                    name=r["name"],
                    area=r["area"],
                    capacity=r["capacity"],
                    expected_direction=r["expected_direction"],
                    minimum_guards=r["minimum_guards"],
                    priority=r["priority"],
                    x1=r["x1"],
                    y1=r["y1"],
                    x2=r["x2"],
                    y2=r["y2"]
                ) for r in rows
            ]

    def save_zone(self, zone: Zone):
        with self.get_connection() as conn:
            conn.cursor().execute("""
                INSERT INTO zones 
                (id, facility_id, name, area, capacity, expected_direction, minimum_guards, priority, x1, y1, x2, y2)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    facility_id = excluded.facility_id,
                    name = excluded.name,
                    area = excluded.area,
                    capacity = excluded.capacity,
                    expected_direction = excluded.expected_direction,
                    minimum_guards = excluded.minimum_guards,
                    priority = excluded.priority,
                    x1 = excluded.x1,
                    y1 = excluded.y1,
                    x2 = excluded.x2,
                    y2 = excluded.y2;
            """, (
                zone.id, zone.facility_id, zone.name, zone.area, zone.capacity,
                zone.expected_direction, zone.minimum_guards, zone.priority,
                zone.x1, zone.y1, zone.x2, zone.y2
            ))
            conn.commit()

    def upsert_zone(self, zone: Zone):
        """Insert or update a zone, resolving blank facility_id to the active facility."""
        fac_id = zone.facility_id
        if not fac_id:
            fac = self.get_facility()
            fac_id = fac.id if fac else "FAC_MAIN"
        resolved = Zone(
            id=zone.id,
            facility_id=fac_id,
            name=zone.name,
            area=zone.area,
            capacity=zone.capacity,
            expected_direction=zone.expected_direction,
            minimum_guards=zone.minimum_guards,
            priority=zone.priority,
            x1=zone.x1,
            y1=zone.y1,
            x2=zone.x2,
            y2=zone.y2,
        )
        self.save_zone(resolved)

    def add_zone(self, zone: Zone):
        """Alias for upsert_zone for API compatibility."""
        self.upsert_zone(zone)

    def delete_zone(self, zone_id: str):
        with self.get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE guards SET status = 'AVAILABLE', assigned_zone = NULL, manual_override = 0 WHERE assigned_zone = ?;",
                (zone_id,),
            )
            cur.execute("DELETE FROM zones WHERE id = ?;", (zone_id,))
            conn.commit()

    # --- Guards CRUD ---
    def generate_next_guard_id(self) -> str:
        with self.get_connection() as conn:
            rows = conn.cursor().execute("SELECT id FROM guards;").fetchall()
            max_num = 1000
            for r in rows:
                gid = str(r["id"] or "")
                if gid.startswith("GRD-"):
                    tail = gid[4:]
                    if tail.isdigit():
                        max_num = max(max_num, int(tail))
            return f"GRD-{max_num + 1}"

    def register_guard(self, name: str, guard_id: Optional[str] = None, status: str = "AVAILABLE") -> Guard:
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("Guard name is required.")
        now_iso = datetime.now().isoformat(timespec="seconds")
        with self.get_connection() as conn:
            cur = conn.cursor()
            gid = str(guard_id or "").strip() or self.generate_next_guard_id()
            exists = cur.execute("SELECT 1 FROM guards WHERE id = ?;", (gid,)).fetchone()
            if exists:
                raise ValueError(f"Guard ID '{gid}' already exists.")
            guard = Guard(
                id=gid,
                name=clean_name,
                status=str(status or "AVAILABLE").upper(),
                assigned_zone=None,
                manual_override=False,
                allocation_type="Automatic",
                assigned_at=None,
                created_at=now_iso,
                updated_at=now_iso,
            )
            cur.execute(
                """
                INSERT INTO guards (id, name, status, assigned_zone, manual_override, allocation_type, assigned_at, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    guard.id, guard.name, guard.status, guard.assigned_zone,
                    int(guard.manual_override), guard.allocation_type,
                    guard.assigned_at, guard.created_at, guard.updated_at,
                ),
            )
            conn.commit()
            return guard

    def get_guard(self, guard_id: str) -> Optional[Guard]:
        with self.get_connection() as conn:
            r = conn.cursor().execute("SELECT * FROM guards WHERE id = ?;", (guard_id,)).fetchone()
            if not r:
                return None
            keys = set(r.keys())
            return Guard(
                id=r["id"],
                name=r["name"],
                status=r["status"],
                assigned_zone=r["assigned_zone"],
                manual_override=bool(r["manual_override"]),
                allocation_type=(r["allocation_type"] if "allocation_type" in keys and r["allocation_type"] else "Automatic"),
                assigned_at=r["assigned_at"] if "assigned_at" in keys else None,
                created_at=(r["created_at"] if "created_at" in keys and r["created_at"] else datetime.now().isoformat(timespec="seconds")),
                updated_at=(r["updated_at"] if "updated_at" in keys and r["updated_at"] else datetime.now().isoformat(timespec="seconds")),
            )

    def get_all_guards(self) -> List[Guard]:
        with self.get_connection() as conn:
            rows = conn.cursor().execute("SELECT * FROM guards ORDER BY id;").fetchall()
            out = []
            for r in rows:
                keys = set(r.keys())
                out.append(
                    Guard(
                        id=r["id"],
                        name=r["name"],
                        status=r["status"],
                        assigned_zone=r["assigned_zone"],
                        manual_override=bool(r["manual_override"]),
                        allocation_type=(r["allocation_type"] if "allocation_type" in keys and r["allocation_type"] else "Automatic"),
                        assigned_at=r["assigned_at"] if "assigned_at" in keys else None,
                        created_at=(r["created_at"] if "created_at" in keys and r["created_at"] else datetime.now().isoformat(timespec="seconds")),
                        updated_at=(r["updated_at"] if "updated_at" in keys and r["updated_at"] else datetime.now().isoformat(timespec="seconds")),
                    )
                )
            return out

    def save_guard(self, guard: Guard):
        now_iso = datetime.now().isoformat(timespec="seconds")
        created_at = getattr(guard, "created_at", None) or now_iso
        updated_at = now_iso
        guard.updated_at = updated_at
        with self.get_connection() as conn:
            conn.cursor().execute("""
                INSERT OR REPLACE INTO guards
                (id, name, status, assigned_zone, manual_override, allocation_type, assigned_at, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                guard.id,
                guard.name,
                guard.status,
                guard.assigned_zone,
                int(guard.manual_override),
                getattr(guard, "allocation_type", "Automatic") or "Automatic",
                getattr(guard, "assigned_at", None),
                created_at,
                updated_at,
            ))
            conn.commit()

    def delete_guard(self, guard_id: str):
        with self.get_connection() as conn:
            conn.cursor().execute("DELETE FROM guards WHERE id = ?;", (guard_id,))
            conn.commit()

    # --- Guard Dispatch & Acknowledgements ---
    def save_guard_assignment(self, assignment: dict):
        if not assignment or not assignment.get("assignment_id"):
            return
        with self.get_connection() as conn:
            conn.cursor().execute(
                """
                INSERT OR REPLACE INTO guard_assignments
                (assignment_id, guard_id, guard_name, zone_id, zone_name, risk_level, risk_score,
                 reason, status, allocation_type, assigned_at, released_at, assigned_by,
                 acknowledged, acknowledged_at, on_duty_at, completed_at, manual)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    str(assignment.get("assignment_id")),
                    str(assignment.get("guard_id", "")),
                    str(assignment.get("guard_name", "")),
                    str(assignment.get("zone_id", "")),
                    str(assignment.get("zone_name", "")),
                    str(assignment.get("risk_level", "SAFE")),
                    float(assignment.get("risk_score", 0.0) or 0.0),
                    str(assignment.get("reason", "")),
                    str(assignment.get("status", "Pending")),
                    str(assignment.get("allocation_type") or ("Manual" if assignment.get("manual") else "Automatic")),
                    str(assignment.get("assigned_at") or datetime.now().isoformat(timespec="seconds")),
                    assignment.get("released_at"),
                    str(assignment.get("assigned_by") or ("admin" if assignment.get("manual") else "system")),
                    int(bool(assignment.get("acknowledged", False))),
                    assignment.get("acknowledged_at"),
                    assignment.get("on_duty_at"),
                    assignment.get("completed_at"),
                    int(bool(assignment.get("manual", False))),
                ),
            )
            conn.commit()

    # --- Allocation History & Guard Alerts ---
    def record_allocation_event(self, event: dict):
        if not event or not event.get("event_id"):
            return
        with self.get_connection() as conn:
            conn.cursor().execute(
                """
                INSERT OR REPLACE INTO allocation_history
                (event_id, guard_id, guard_name, previous_zone_id, new_zone_id,
                 previous_status, new_status, allocation_type, event_type, reason,
                 previous_risk_level, new_risk_level, admin_id, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    str(event.get("event_id")),
                    str(event.get("guard_id", "")),
                    str(event.get("guard_name", "")),
                    event.get("previous_zone_id"),
                    event.get("new_zone_id"),
                    str(event.get("previous_status", "")),
                    str(event.get("new_status", "")),
                    str(event.get("allocation_type", "Automatic")),
                    str(event.get("event_type", "AUTOMATIC REALLOCATION")),
                    str(event.get("reason", "")),
                    str(event.get("previous_risk_level", "")),
                    str(event.get("new_risk_level", "")),
                    event.get("admin_id"),
                    str(event.get("timestamp") or datetime.now().isoformat(timespec="seconds")),
                ),
            )
            conn.commit()

    def get_allocation_history(self, limit: int = 200) -> List[dict]:
        safe_limit = max(1, int(limit or 200))
        with self.get_connection() as conn:
            rows = conn.cursor().execute(
                "SELECT * FROM allocation_history ORDER BY timestamp ASC, rowid ASC LIMIT ?;",
                (safe_limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_guard_alert(self, alert: dict):
        if not alert or not alert.get("alert_id"):
            return
        with self.get_connection() as conn:
            conn.cursor().execute(
                """
                INSERT OR REPLACE INTO guard_alerts
                (alert_id, event_type, zone_id, severity, risk_level, guards_count, message, reason, acknowledged, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    str(alert.get("alert_id")),
                    str(alert.get("event_type", "INFO")),
                    alert.get("zone_id"),
                    str(alert.get("severity", "INFO")),
                    str(alert.get("risk_level", "")),
                    int(alert.get("guards_count", 0) or 0),
                    str(alert.get("message", "")),
                    str(alert.get("reason", "")),
                    int(bool(alert.get("acknowledged", False))),
                    str(alert.get("timestamp") or datetime.now().isoformat(timespec="seconds")),
                ),
            )
            conn.commit()

    def get_guard_alerts(self, limit: int = 100) -> List[dict]:
        safe_limit = max(1, int(limit or 100))
        with self.get_connection() as conn:
            rows = conn.cursor().execute(
                "SELECT * FROM guard_alerts ORDER BY timestamp DESC, rowid DESC LIMIT ?;",
                (safe_limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_guard_assignments(self, status: Optional[str] = None, limit: int = 100):
        safe_limit = max(1, int(limit or 100))
        with self.get_connection() as conn:
            cur = conn.cursor()
            if status:
                rows = cur.execute(
                    "SELECT * FROM guard_assignments WHERE status = ? ORDER BY assigned_at DESC LIMIT ?;",
                    (status, safe_limit),
                ).fetchall()
            else:
                rows = cur.execute(
                    "SELECT * FROM guard_assignments ORDER BY assigned_at DESC LIMIT ?;",
                    (safe_limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    # --- Observations ---
    def add_observation(self, obs: Observation):
        with self.get_connection() as conn:
            conn.cursor().execute("""
                INSERT INTO observations 
                (timestamp, zone_id, people_count, density, density_change, movement_score, counterflow_ratio, abnormal_movement, sound_intensity)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                obs.timestamp, obs.zone_id, obs.people_count, obs.density,
                obs.density_change, obs.movement_score, obs.counterflow_ratio,
                int(obs.abnormal_movement), obs.sound_intensity
            ))
            conn.commit()

    def get_recent_observations(self, zone_id: str, limit: int = 30) -> List[Observation]:
        with self.get_connection() as conn:
            rows = conn.cursor().execute("""
                SELECT * FROM observations WHERE zone_id = ? ORDER BY id DESC LIMIT ?;
            """, (zone_id, limit)).fetchall()
            return [
                Observation(
                    id=r["id"], timestamp=r["timestamp"], zone_id=r["zone_id"],
                    people_count=r["people_count"], density=r["density"],
                    density_change=r["density_change"], movement_score=r["movement_score"],
                    counterflow_ratio=r["counterflow_ratio"],
                    abnormal_movement=bool(r["abnormal_movement"]),
                    sound_intensity=r["sound_intensity"]
                ) for r in reversed(rows)
            ]

    # --- Risk Records ---
    def add_risk_record(self, rr: RiskRecord) -> int:
        with self.get_connection() as conn:
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO risk_records 
                (timestamp, zone_id, risk_score, risk_level, density_score, density_change_score, movement_score, counterflow_score, audio_score, primary_reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                rr.timestamp, rr.zone_id, rr.risk_score, rr.risk_level,
                rr.density_score, rr.density_change_score, rr.movement_score,
                rr.counterflow_score, rr.audio_score, rr.primary_reason
            ))
            conn.commit()
            rr.id = cur.lastrowid
            return cur.lastrowid

    @staticmethod
    def _row_to_risk(r) -> RiskRecord:
        return RiskRecord(
            id=r["id"], timestamp=r["timestamp"], zone_id=r["zone_id"],
            risk_score=r["risk_score"], risk_level=r["risk_level"],
            density_score=r["density_score"], density_change_score=r["density_change_score"],
            movement_score=r["movement_score"], counterflow_score=r["counterflow_score"],
            audio_score=r["audio_score"], primary_reason=r["primary_reason"]
        )

    def get_risk_records(self, zone_id: Optional[str] = None, limit: int = 100,
                         ascending: bool = False) -> List[RiskRecord]:
        """Newest `limit` risk records. Default newest-first (backward
        compatible); ascending=True returns the same window oldest-first."""
        with self.get_connection() as conn:
            if zone_id:
                rows = conn.cursor().execute(
                    "SELECT * FROM risk_records WHERE zone_id = ? ORDER BY id DESC LIMIT ?;",
                    (zone_id, limit)).fetchall()
            else:
                rows = conn.cursor().execute(
                    "SELECT * FROM risk_records ORDER BY id DESC LIMIT ?;", (limit,)).fetchall()
            if ascending:
                rows = list(reversed(rows))
            return [self._row_to_risk(r) for r in rows]

    def get_latest_risk_by_zone(self) -> Dict[str, RiskRecord]:
        """Newest risk record for each zone."""
        with self.get_connection() as conn:
            rows = conn.cursor().execute(
                "SELECT * FROM risk_records WHERE id IN (SELECT MAX(id) FROM risk_records GROUP BY zone_id);"
            ).fetchall()
            return {r["zone_id"]: self._row_to_risk(r) for r in rows}

    # --- Alerts ---
    def add_alert(self, alert: Alert) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO alerts (timestamp, zone_id, severity, risk_score, message, status)
                VALUES (?, ?, ?, ?, ?, ?);
            """, (
                alert.timestamp, alert.zone_id, alert.severity,
                alert.risk_score, alert.message, alert.status
            ))
            conn.commit()
            return cursor.lastrowid

    def has_active_alert(self, zone_id: str, severity: Optional[str] = None) -> bool:
        sql = "SELECT 1 FROM alerts WHERE status = 'ACTIVE' AND zone_id = ?"
        args = [zone_id]
        if severity:
            sql += " AND severity = ?"
            args.append(severity)
        with self.get_connection() as conn:
            return conn.cursor().execute(sql + " LIMIT 1;", args).fetchone() is not None

    def has_active_recommendation(self, zone_id: str, action: Optional[str] = None) -> bool:
        sql = "SELECT 1 FROM recommendations WHERE status = 'ACTIVE' AND zone_id = ?"
        args = [zone_id]
        if action is not None:
            sql += " AND action = ?"
            args.append(action)
        with self.get_connection() as conn:
            return conn.cursor().execute(sql + " LIMIT 1;", args).fetchone() is not None

    def update_alert_status(self, alert_id: int, status: str):
        with self.get_connection() as conn:
            conn.cursor().execute("UPDATE alerts SET status = ? WHERE id = ?;", (status, alert_id))
            conn.commit()

    def get_alerts(self, status: Optional[str] = None, limit: Optional[int] = 50) -> List[Alert]:
        if limit is None:
            limit = -1  # SQLite: negative LIMIT == no limit
        with self.get_connection() as conn:
            if status:
                rows = conn.cursor().execute("""
                    SELECT * FROM alerts WHERE status = ? ORDER BY id DESC LIMIT ?;
                """, (status, limit)).fetchall()
            else:
                rows = conn.cursor().execute("""
                    SELECT * FROM alerts ORDER BY id DESC LIMIT ?;
                """, (limit,)).fetchall()
            return [
                Alert(
                    id=r["id"], timestamp=r["timestamp"], zone_id=r["zone_id"],
                    severity=r["severity"], risk_score=r["risk_score"],
                    message=r["message"], status=r["status"]
                ) for r in rows
            ]

    # --- Recommendations ---
    def add_recommendation(self, rec: Recommendation) -> int:
        with self.get_connection() as conn:
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO recommendations (timestamp, zone_id, priority, action, reason, status)
                VALUES (?, ?, ?, ?, ?, ?);
            """, (
                rec.timestamp, rec.zone_id, rec.priority,
                rec.action, rec.reason, rec.status
            ))
            conn.commit()
            rec.id = cur.lastrowid
            return cur.lastrowid

    def update_recommendation_status(self, rec_id: int, status: str):
        with self.get_connection() as conn:
            conn.cursor().execute("UPDATE recommendations SET status = ? WHERE id = ?;", (status, rec_id))
            conn.commit()

    def get_recommendations(self, status: Optional[str] = None, limit: Optional[int] = 50) -> List[Recommendation]:
        if limit is None:
            limit = -1
        with self.get_connection() as conn:
            if status:
                rows = conn.cursor().execute("""
                    SELECT * FROM recommendations WHERE status = ? ORDER BY id DESC LIMIT ?;
                """, (status, limit)).fetchall()
            else:
                rows = conn.cursor().execute("""
                    SELECT * FROM recommendations ORDER BY id DESC LIMIT ?;
                """, (limit,)).fetchall()
            return [
                Recommendation(
                    id=r["id"], timestamp=r["timestamp"], zone_id=r["zone_id"],
                    priority=r["priority"], action=r["action"],
                    reason=r["reason"], status=r["status"]
                ) for r in rows
            ]

    # --- System Events ---
    def log_event(self, event_type: str, zone_id: Optional[str], message: str):
        timestamp = datetime.now().isoformat()
        with self.get_connection() as conn:
            conn.cursor().execute("""
                INSERT INTO system_events (timestamp, event_type, zone_id, message)
                VALUES (?, ?, ?, ?);
            """, (timestamp, event_type, zone_id, message))
            conn.commit()

    def get_system_events(self, limit: int = 100) -> List[SystemEvent]:
        with self.get_connection() as conn:
            rows = conn.cursor().execute("""
                SELECT * FROM system_events ORDER BY id DESC LIMIT ?;
            """, (limit,)).fetchall()
            return [
                SystemEvent(
                    id=r["id"], timestamp=r["timestamp"], event_type=r["event_type"],
                    zone_id=r["zone_id"], message=r["message"]
                ) for r in rows
            ]

    # --- Recovery Records ---
    def add_recovery_record(self, rec: RecoveryRecord) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO recovery_records (zone_id, start_time, end_time, previous_risk, final_risk, stable_seconds, status)
                VALUES (?, ?, ?, ?, ?, ?, ?);
            """, (
                rec.zone_id, rec.start_time, rec.end_time, rec.previous_risk,
                rec.final_risk, rec.stable_seconds, rec.status
            ))
            conn.commit()
            return cursor.lastrowid

    def update_recovery_record(self, record_id: int, status: str, end_time: str, stable_seconds: float, final_risk: str):
        with self.get_connection() as conn:
            conn.cursor().execute("""
                UPDATE recovery_records 
                SET status = ?, end_time = ?, stable_seconds = ?, final_risk = ?
                WHERE id = ?;
            """, (status, end_time, stable_seconds, final_risk, record_id))
            conn.commit()

    def get_recovery_records(self, limit: int = 50) -> List[RecoveryRecord]:
        with self.get_connection() as conn:
            rows = conn.cursor().execute("""
                SELECT * FROM recovery_records ORDER BY id DESC LIMIT ?;
            """, (limit,)).fetchall()
            return [
                RecoveryRecord(
                    id=r["id"], zone_id=r["zone_id"], start_time=r["start_time"],
                    end_time=r["end_time"], previous_risk=r["previous_risk"],
                    final_risk=r["final_risk"], stable_seconds=r["stable_seconds"],
                    status=r["status"]
                ) for r in rows
            ]

    # --- Video Deployment Sessions ---
    def create_video_deployment_session(
        self,
        session_id: str,
        video_source: str,
        total_available_guards: int,
        approved_guards: int,
        admin_id: str = "admin",
        status: str = "ACTIVE",
    ) -> Dict[str, Any]:
        now_iso = datetime.now().isoformat(timespec="seconds")
        total_avail = max(0, int(total_available_guards))
        approved = max(0, int(approved_guards))
        undeployed = max(0, total_avail - approved)
        with self.get_connection() as conn:
            cur = conn.cursor()
            if status == "ACTIVE":
                cur.execute(
                    "UPDATE video_deployment_sessions SET status = 'SUPERSEDED', updated_at = ? WHERE status = 'ACTIVE';",
                    (now_iso,),
                )
            cur.execute("""
                INSERT INTO video_deployment_sessions (
                    session_id, video_source, total_available_guards,
                    approved_guards, undeployed_guards, status, admin_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    video_source = excluded.video_source,
                    total_available_guards = excluded.total_available_guards,
                    approved_guards = excluded.approved_guards,
                    undeployed_guards = excluded.undeployed_guards,
                    status = excluded.status,
                    admin_id = excluded.admin_id,
                    updated_at = excluded.updated_at;
            """, (
                str(session_id), str(video_source or ""), total_avail,
                approved, undeployed, str(status or "ACTIVE"), str(admin_id or "admin"),
                now_iso, now_iso,
            ))
            conn.commit()
        return {
            "session_id": str(session_id),
            "video_source": str(video_source or ""),
            "total_available_guards": total_avail,
            "approved_guards": approved,
            "undeployed_guards": undeployed,
            "status": str(status or "ACTIVE"),
            "admin_id": str(admin_id or "admin"),
            "created_at": now_iso,
            "updated_at": now_iso,
        }

    def update_video_deployment_session(
        self,
        session_id: str,
        approved_guards: Optional[int] = None,
        total_available_guards: Optional[int] = None,
        status: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        now_iso = datetime.now().isoformat(timespec="seconds")
        with self.get_connection() as conn:
            cur = conn.cursor()
            row = cur.execute(
                "SELECT * FROM video_deployment_sessions WHERE session_id = ?;",
                (str(session_id),),
            ).fetchone()
            if not row:
                return None
            new_total = max(0, int(total_available_guards)) if total_available_guards is not None else int(row["total_available_guards"])
            new_approved = max(0, int(approved_guards)) if approved_guards is not None else int(row["approved_guards"])
            new_undeployed = max(0, new_total - new_approved)
            new_status = str(status) if status is not None else str(row["status"])
            cur.execute("""
                UPDATE video_deployment_sessions
                SET total_available_guards = ?, approved_guards = ?, undeployed_guards = ?,
                    status = ?, updated_at = ?
                WHERE session_id = ?;
            """, (new_total, new_approved, new_undeployed, new_status, now_iso, str(session_id)))
            conn.commit()
            updated = cur.execute(
                "SELECT * FROM video_deployment_sessions WHERE session_id = ?;",
                (str(session_id),),
            ).fetchone()
            return dict(updated) if updated else None

    def get_video_deployment_session(self, session_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self.get_connection() as conn:
            cur = conn.cursor()
            if session_id:
                row = cur.execute(
                    "SELECT * FROM video_deployment_sessions WHERE session_id = ?;",
                    (str(session_id),),
                ).fetchone()
                return dict(row) if row else None
            row = cur.execute(
                "SELECT * FROM video_deployment_sessions WHERE status = 'ACTIVE' ORDER BY updated_at DESC LIMIT 1;"
            ).fetchone()
            if not row:
                row = cur.execute(
                    "SELECT * FROM video_deployment_sessions ORDER BY updated_at DESC LIMIT 1;"
                ).fetchone()
            return dict(row) if row else None

    def list_video_deployment_sessions(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            rows = conn.cursor().execute(
                "SELECT * FROM video_deployment_sessions ORDER BY created_at DESC LIMIT ?;",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]
