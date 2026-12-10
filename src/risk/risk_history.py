from typing import List, Dict
from src.database.models import RiskRecord
from src.database.db import DatabaseManager


class RiskHistoryTracker:
    """Tracks time-series risk records per zone. History is always returned
    in chronological (oldest -> newest) order."""

    def __init__(self, db: DatabaseManager, max_window: int = 50):
        self.db = db
        self.max_window = max_window
        self._cache: Dict[str, List[RiskRecord]] = {}

    def record_risk(self, risk_record: RiskRecord):
        self.db.add_risk_record(risk_record)
        zone_id = risk_record.zone_id
        self._cache.setdefault(zone_id, []).append(risk_record)
        if len(self._cache[zone_id]) > self.max_window:
            self._cache[zone_id].pop(0)

    def get_zone_history(self, zone_id: str, limit: int = 30) -> List[RiskRecord]:
        if limit <= 0:
            return []
        cached = list(self._cache.get(zone_id, []))
        db_hist = self.db.get_risk_records(
            zone_id=zone_id, limit=max(limit, self.max_window), ascending=True
        )
        if not db_hist:
            return cached[-limit:]

        merged: List[RiskRecord] = list(db_hist)
        seen_ids = {r.id for r in db_hist if getattr(r, "id", None) is not None}
        for r in cached:
            rid = getattr(r, "id", None)
            if rid is not None:
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                merged.append(r)
            else:
                if any(d.timestamp == r.timestamp and d.risk_score == r.risk_score for d in db_hist):
                    continue
                merged.append(r)

        # Ensure chronological oldest -> newest ordering
        if all(getattr(r, "id", None) is not None for r in merged):
            merged.sort(key=lambda r: (r.timestamp, r.id))
        else:
            merged.sort(key=lambda r: r.timestamp)
        return merged[-limit:]
