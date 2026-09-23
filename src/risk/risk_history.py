from typing import List, Dict
from src.database.models import RiskRecord
from src.database.db import DatabaseManager

class RiskHistoryTracker:
    """Tracks time-series risk records per zone."""

    def __init__(self, db: DatabaseManager, max_window: int = 50):
        self.db = db
        self.max_window = max_window
        self._cache: Dict[str, List[RiskRecord]] = {}

    def record_risk(self, risk_record: RiskRecord):
        self.db.add_risk_record(risk_record)
        zone_id = risk_record.zone_id
        if zone_id not in self._cache:
            self._cache[zone_id] = []
        self._cache[zone_id].append(risk_record)
        if len(self._cache[zone_id]) > self.max_window:
            self._cache[zone_id].pop(0)

    def get_zone_history(self, zone_id: str, limit: int = 30) -> List[RiskRecord]:
        if zone_id in self._cache and self._cache[zone_id]:
            return self._cache[zone_id][-limit:]
        return self.db.get_risk_records(zone_id=zone_id, limit=limit)
