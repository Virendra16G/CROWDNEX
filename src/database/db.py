import sqlite3
import os
import json
from typing import List, Optional, Dict, Any
from datetime import datetime
from src.database.models import (
    Facility, Zone, Guard, Observation, RiskRecord,
    Alert, Recommendation, RecoveryRecord, SystemEvent
)
from src.utils.logger import logger

class DatabaseManager:
    """SQLite Database Manager for CrowdNex persistence."""

    def __init__(self, db_path: str = "data/database/crowdnex.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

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
                manual_override INTEGER DEFAULT 0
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

            conn.commit()

        self._seed_default_data()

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

            zones_file = "config/zones.json"
            if os.path.exists(zones_file):
                with open(zones_file, "r") as f:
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
            
            # Seed 20 guards
            for i in range(1, 21):
                self.save_guard(Guard(
                    id=f"GUARD_{i:02d}",
                    name=f"Guard Unit {i:02d}",
                    status="AVAILABLE",
                    assigned_zone=None,
                    manual_override=False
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
                INSERT OR REPLACE INTO facility (id, name, facility_type, total_guards, created_at)
                VALUES (?, ?, ?, ?, ?);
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
                INSERT OR REPLACE INTO zones 
                (id, facility_id, name, area, capacity, expected_direction, minimum_guards, priority, x1, y1, x2, y2)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                zone.id, zone.facility_id, zone.name, zone.area, zone.capacity,
                zone.expected_direction, zone.minimum_guards, zone.priority,
                zone.x1, zone.y1, zone.x2, zone.y2
            ))
            conn.commit()

    def delete_zone(self, zone_id: str):
        with self.get_connection() as conn:
            conn.cursor().execute("DELETE FROM zones WHERE id = ?;", (zone_id,))
            conn.commit()

    # --- Guards CRUD ---
    def get_all_guards(self) -> List[Guard]:
        with self.get_connection() as conn:
            rows = conn.cursor().execute("SELECT * FROM guards ORDER BY id;").fetchall()
            return [
                Guard(
                    id=r["id"],
                    name=r["name"],
                    status=r["status"],
                    assigned_zone=r["assigned_zone"],
                    manual_override=bool(r["manual_override"])
                ) for r in rows
            ]

    def save_guard(self, guard: Guard):
        with self.get_connection() as conn:
            conn.cursor().execute("""
                INSERT OR REPLACE INTO guards (id, name, status, assigned_zone, manual_override)
                VALUES (?, ?, ?, ?, ?);
            """, (guard.id, guard.name, guard.status, guard.assigned_zone, int(guard.manual_override)))
            conn.commit()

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
    def add_risk_record(self, rr: RiskRecord):
        with self.get_connection() as conn:
            conn.cursor().execute("""
                INSERT INTO risk_records 
                (timestamp, zone_id, risk_score, risk_level, density_score, density_change_score, movement_score, counterflow_score, audio_score, primary_reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                rr.timestamp, rr.zone_id, rr.risk_score, rr.risk_level,
                rr.density_score, rr.density_change_score, rr.movement_score,
                rr.counterflow_score, rr.audio_score, rr.primary_reason
            ))
            conn.commit()

    def get_risk_records(self, zone_id: Optional[str] = None, limit: int = 100) -> List[RiskRecord]:
        with self.get_connection() as conn:
            if zone_id:
                rows = conn.cursor().execute("""
                    SELECT * FROM risk_records WHERE zone_id = ? ORDER BY id DESC LIMIT ?;
                """, (zone_id, limit)).fetchall()
            else:
                rows = conn.cursor().execute("""
                    SELECT * FROM risk_records ORDER BY id DESC LIMIT ?;
                """, (limit,)).fetchall()
            return [
                RiskRecord(
                    id=r["id"], timestamp=r["timestamp"], zone_id=r["zone_id"],
                    risk_score=r["risk_score"], risk_level=r["risk_level"],
                    density_score=r["density_score"], density_change_score=r["density_change_score"],
                    movement_score=r["movement_score"], counterflow_score=r["counterflow_score"],
                    audio_score=r["audio_score"], primary_reason=r["primary_reason"]
                ) for r in rows
            ]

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

    def update_alert_status(self, alert_id: int, status: str):
        with self.get_connection() as conn:
            conn.cursor().execute("UPDATE alerts SET status = ? WHERE id = ?;", (status, alert_id))
            conn.commit()

    def get_alerts(self, status: Optional[str] = None, limit: int = 50) -> List[Alert]:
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
    def add_recommendation(self, rec: Recommendation):
        with self.get_connection() as conn:
            conn.cursor().execute("""
                INSERT INTO recommendations (timestamp, zone_id, priority, action, reason, status)
                VALUES (?, ?, ?, ?, ?, ?);
            """, (
                rec.timestamp, rec.zone_id, rec.priority,
                rec.action, rec.reason, rec.status
            ))
            conn.commit()

    def get_recommendations(self, status: Optional[str] = None, limit: int = 50) -> List[Recommendation]:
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
