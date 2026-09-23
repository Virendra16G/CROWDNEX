from src.database.db import DatabaseManager
from src.database.models import Facility, Zone, Guard, Observation, RiskRecord, Alert, Recommendation

class LiveDatabase(DatabaseManager):
    """Extended DatabaseManager with live session recording methods."""

    def record_session(self, summary: dict):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO live_sessions (session_id, start_time, end_time, source, peak_people, peak_risk, total_alerts, critical_events)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                summary.get("session_id"),
                summary.get("start_time"),
                summary.get("end_time"),
                summary.get("source"),
                summary.get("peak_people", 0),
                summary.get("peak_risk", 0.0),
                summary.get("total_alerts", 0),
                summary.get("critical_events", 0)
            ))
            conn.commit()

    def get_all_sessions(self, limit: int = 50):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM live_sessions ORDER BY start_time DESC LIMIT ?", (limit,))
            return [dict(row) for row in cursor.fetchall()]
