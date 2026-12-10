from datetime import datetime
from typing import Optional
from src.database.db import DatabaseManager
from src.database.models import Facility, Zone, Guard, Observation, RiskRecord, Alert, Recommendation


class LiveDatabase(DatabaseManager):
    """Extended DatabaseManager with live session recording methods."""

    def __init__(self, db_path: Optional[str] = None):
        super().__init__(db_path=db_path)

    def record_session(self, summary: dict):
        if not summary or not summary.get("session_id"):
            return
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR REPLACE INTO live_sessions
                (session_id, start_time, end_time, source, peak_people, peak_risk, total_alerts, critical_events)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(summary.get("session_id")),
                    str(summary.get("start_time") or datetime.now().isoformat()),
                    summary.get("end_time"),
                    str(summary.get("source") or "UNKNOWN"),
                    int(summary.get("peak_people", 0) or 0),
                    float(summary.get("peak_risk", 0.0) or 0.0),
                    int(summary.get("total_alerts", 0) or 0),
                    int(summary.get("critical_events", 0) or 0),
                ),
            )
            conn.commit()

    def get_all_sessions(self, limit: int = 50):
        safe_limit = max(1, int(limit or 50))
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM live_sessions ORDER BY start_time DESC LIMIT ?",
                (safe_limit,),
            )
            return [dict(row) for row in cursor.fetchall()]
