import os
import time
import json
import csv
from datetime import datetime
from typing import List, Dict, Optional
from src.utils.logger import logger

class LiveMonitoringSession:
    def __init__(self, session_id: str, source: str, source_type: str):
        self.session_id: str = session_id
        self.source: str = source
        self.source_type: str = source_type
        self.start_time: float = time.time()
        self.start_iso: str = datetime.now().isoformat()
        self.end_time: Optional[float] = None
        self.end_iso: Optional[str] = None
        self.is_active: bool = True
        
        # Real-time peak & statistical metrics
        self.current_people: int = 0
        self.peak_people: int = 0
        self.min_people: Optional[int] = None
        self.people_counts: List[int] = []
        self.unique_track_ids: set = set()
        self.peak_risk: float = 0.0
        self.critical_events_count: int = 0
        self.total_alerts_count: int = 0
        self.counterflow_events_count: int = 0
        self.abnormal_events_count: int = 0
        
        # In-memory time-series buffer for charts & export
        self.timeline_records: List[Dict] = []  # capped at 1000 items
        self.zone_snapshots: List[Dict] = []

    @property
    def avg_people(self) -> float:
        if not self.people_counts:
            return float(self.current_people)
        return round(sum(self.people_counts) / len(self.people_counts), 1)

    @property
    def unique_people(self) -> int:
        return len(self.unique_track_ids) if self.unique_track_ids else self.peak_people

    def update_metrics(self, current_people: int, overall_risk: float, zone_data: List[Dict], alerts: List[Dict], tracked_ids: Optional[List[int]] = None):
        if not self.is_active:
            return

        now = time.time()
        self.current_people = current_people
        self.people_counts.append(current_people)
        if current_people > self.peak_people:
            self.peak_people = current_people
        if self.min_people is None or current_people < self.min_people:
            self.min_people = current_people

        if tracked_ids:
            self.unique_track_ids.update(tracked_ids)

        if overall_risk > self.peak_risk:
            self.peak_risk = overall_risk

        # Check critical event
        if overall_risk >= 75.0:
            self.critical_events_count += 1

        self.total_alerts_count = max(self.total_alerts_count, len(alerts))

        # Check counterflow & abnormal across zones
        for z in zone_data:
            if z.get("counterflow_score", 0) >= 40.0:
                self.counterflow_events_count += 1
            if z.get("abnormal_movement_score", 0) >= 50.0:
                self.abnormal_events_count += 1

            # Save snapshot for CSV export
            self.zone_snapshots.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "zone": z.get("zone_id", "ZONE"),
                "people_count": z.get("people_count", 0),
                "capacity": z.get("capacity", 100),
                "utilization": z.get("utilization", 0.0),
                "movement": z.get("movement_score", 0.0),
                "counterflow": z.get("counterflow_score", 0.0),
                "abnormal_movement": z.get("abnormal_movement_score", 0.0),
                "audio": z.get("audio_score", 0.0),
                "risk_score": z.get("risk_score", 0.0),
                "risk_level": z.get("risk_level", "SAFE")
            })

        # Record timeline point
        self.timeline_records.append({
            "timestamp": now,
            "time_str": datetime.now().strftime("%H:%M:%S"),
            "people": current_people,
            "risk": overall_risk
        })

        if len(self.timeline_records) > 600:
            self.timeline_records.pop(0)

        # Cap snapshots to prevent unbounded memory
        if len(self.zone_snapshots) > 5000:
            self.zone_snapshots = self.zone_snapshots[-4000:]

    def stop(self):
        self.is_active = False
        self.end_time = time.time()
        self.end_iso = datetime.now().isoformat()

    def get_duration_str(self) -> str:
        end = self.end_time or time.time()
        duration_sec = int(end - self.start_time)
        m = duration_sec // 60
        s = duration_sec % 60
        return f"{m}m {s}s"

    def get_summary(self) -> Dict:
        end = self.end_time or time.time()
        duration_sec = int(end - self.start_time)
        return {
            "session_id": self.session_id,
            "source": self.source,
            "source_type": self.source_type,
            "start_time": self.start_iso,
            "end_time": self.end_iso,
            "duration_str": self.get_duration_str(),
            "duration_seconds": duration_sec,
            "current_people": self.current_people,
            "peak_people": self.peak_people,
            "average_people": self.avg_people,
            "unique_people": self.unique_people,
            "min_people": self.min_people if self.min_people is not None else self.current_people,
            "peak_risk": round(self.peak_risk, 1),
            "critical_events": self.critical_events_count,
            "total_alerts": self.total_alerts_count,
            "counterflow_events": self.counterflow_events_count,
            "abnormal_events": self.abnormal_events_count
        }


class SessionManager:
    """
    Manages live monitoring sessions, persistence, and report exports.
    """

    def __init__(self, storage_dir: str = "data/sessions"):
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)
        self.current_session: Optional[LiveMonitoringSession] = None
        self.session_counter: int = 1

    def create_session(self, source: str = "0", source_type: str = "LIVE") -> LiveMonitoringSession:
        date_str = datetime.now().strftime("%Y%m%d")
        session_id = f"LIVE-{date_str}-{self.session_counter:03d}"
        self.session_counter += 1

        self.current_session = LiveMonitoringSession(session_id, source, source_type)
        logger.info(f"Created new monitoring session: {session_id}")
        return self.current_session

    def get_current_session(self) -> Optional[LiveMonitoringSession]:
        return self.current_session

    def end_current_session(self) -> Optional[Dict]:
        if not self.current_session:
            return None
        self.current_session.stop()
        summary = self.current_session.get_summary()

        # Save session summary to JSON
        try:
            filepath = os.path.join(self.storage_dir, f"{self.current_session.session_id}.json")
            with open(filepath, "w") as f:
                json.dump({
                    "summary": summary,
                    "timeline": self.current_session.timeline_records
                }, f, indent=2)
            logger.info(f"Saved session summary to {filepath}")
        except Exception as e:
            logger.error(f"Error saving session summary: {e}")

        return summary

    def export_csv(self) -> str:
        """Generates standard CSV content from the active or last session snapshots."""
        if not self.current_session or not self.current_session.zone_snapshots:
            return "timestamp,zone,people_count,capacity,utilization,movement,counterflow,abnormal_movement,audio,risk_score,risk_level\n"

        output_rows = ["timestamp,zone,people_count,capacity,utilization,movement,counterflow,abnormal_movement,audio,risk_score,risk_level"]
        for s in self.current_session.zone_snapshots:
            row = f"{s['timestamp']},{s['zone']},{s['people_count']},{s['capacity']},{s['utilization']},{s['movement']},{s['counterflow']},{s['abnormal_movement']},{s['audio']},{s['risk_score']},{s['risk_level']}"
            output_rows.append(row)

        return "\n".join(output_rows)
