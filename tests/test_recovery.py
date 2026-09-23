import pytest
import time
from src.database.db import DatabaseManager
from src.database.models import RiskRecord
from src.recovery.recovery_monitor import RecoveryMonitor

def test_recovery_state_machine(tmp_path):
    db_file = str(tmp_path / "test_crowdnex.db")
    db = DatabaseManager(db_path=db_file)
    rec_mon = RecoveryMonitor(db, required_stable_seconds=2.0, recovery_threshold=25.0)

    # 1. Zone initially CRITICAL
    rr_crit = RiskRecord(zone_id="ZONE_A", risk_score=85.0, risk_level="CRITICAL")
    state, msg, progress = rec_mon.update_zone(rr_crit)
    assert state == "CRITICAL"

    # 2. Risk drops below 25 -> enters RECOVERY
    rr_safe = RiskRecord(zone_id="ZONE_A", risk_score=15.0, risk_level="SAFE")
    state, msg, progress = rec_mon.update_zone(rr_safe)
    assert state == "RECOVERY"

    # 3. Wait 2.1s stable -> RECOVERY VERIFIED -> SAFE
    time.sleep(2.1)
    state, msg, progress = rec_mon.update_zone(rr_safe)
    assert state == "SAFE"
