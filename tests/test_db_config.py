import sqlite3
import threading
import pytest

from core.config import load_settings, normalize_weights, save_settings
from src.database.db import DatabaseManager
from src.database.models import Facility, Guard, Observation, RiskRecord, Zone
from src.risk.risk_engine import RiskEngine
from src.risk.risk_history import RiskHistoryTracker
from src.utils.validation import validate_audio_file, validate_video_file


def test_sqlite_wal_fk_memory_and_bare_filename(tmp_path, monkeypatch):
    # 1. In-memory DB keeps schema & data across multiple queries
    mem_db = DatabaseManager(":memory:")
    zones = mem_db.get_all_zones()
    assert len(zones) >= 1

    # 2. File DB enables WAL & foreign_keys and closes connections cleanly
    db_file = str(tmp_path / "wal_test.db")
    fdb = DatabaseManager(db_file)
    with fdb.get_connection() as conn:
        jm = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert str(jm).lower() == "wal"
        assert int(fk) == 1

    # Verify connection wrapper closes underlying connection on exit
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1;")

    # 3. Bare filename (no directory prefix) must not crash os.makedirs("")
    monkeypatch.chdir(tmp_path)
    bare_db = DatabaseManager("bare_only.db")
    try:
        assert len(bare_db.get_all_zones()) >= 1
    finally:
        import os
        from core.paths import resolve_path
        for p in (resolve_path("bare_only.db"), resolve_path("bare_only.db-wal"), resolve_path("bare_only.db-shm")):
            if os.path.exists(p):
                os.remove(p)


def test_delete_zone_unassigns_guards(tmp_path):
    db = DatabaseManager(str(tmp_path / "fk_unassign.db"))
    zones = db.get_all_zones()
    target_zid = zones[0].id
    g = Guard(id="GUARD_01", name="Guard 01", status="ASSIGNED", assigned_zone=target_zid, manual_override=True)
    db.save_guard(g)

    db.delete_zone(target_zid)
    guards_after = {x.id: x for x in db.get_all_guards()}
    assert guards_after["GUARD_01"].status == "AVAILABLE"
    assert guards_after["GUARD_01"].assigned_zone is None
    assert guards_after["GUARD_01"].manual_override is False


def test_concurrent_sqlite_writes_no_lock_errors(tmp_path):
    db = DatabaseManager(str(tmp_path / "concurrent.db"))
    zid = db.get_all_zones()[0].id
    errors = []

    def writer(idx):
        try:
            for k in range(15):
                db.add_observation(Observation(zone_id=zid, people_count=idx + k, density=0.5))
                db.add_risk_record(RiskRecord(zone_id=zid, risk_score=20.0 + k, risk_level="SAFE"))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()
    assert not errors


def test_settings_preserve_thresholds_and_normalize_weights(tmp_path):
    cfg_path = str(tmp_path / "settings.yaml")
    initial = load_settings(cfg_path)
    assert "thresholds" in initial
    assert pytest.approx(sum(initial["weights"].values()), rel=1e-6) == 1.0

    saved = save_settings({"weights": {"density": 3.0, "density_change": 1.0, "movement": 1.0, "counterflow": 1.0, "audio": 0.0}}, path=cfg_path)
    assert pytest.approx(sum(saved["weights"].values()), rel=1e-6) == 1.0
    assert saved["thresholds"] == initial["thresholds"]

    re = RiskEngine(weights={"density": 2.0, "density_change": 2.0, "movement": 2.0, "counterflow": 2.0, "audio": 2.0})
    assert pytest.approx(sum(re.weights.values()), rel=1e-6) == 1.0


def test_risk_history_chronological_and_file_validation(tmp_path):
    db = DatabaseManager(str(tmp_path / "hist.db"))
    zid = db.get_all_zones()[0].id
    for score in (10.0, 20.0, 30.0):
        db.add_risk_record(RiskRecord(zone_id=zid, risk_score=score, risk_level="SAFE"))

    tracker = RiskHistoryTracker(db)
    hist_db = tracker.get_zone_history(zid, limit=10)
    assert [r.risk_score for r in hist_db] == [10.0, 20.0, 30.0]

    tracker.record_risk(RiskRecord(zone_id=zid, risk_score=45.0, risk_level="WARNING"))
    hist_merged = tracker.get_zone_history(zid, limit=10)
    assert [r.risk_score for r in hist_merged] == [10.0, 20.0, 30.0, 45.0]

    # Empty 0-byte file and directory must be rejected by validation
    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    ok_v, _ = validate_video_file(str(empty_mp4))
    assert ok_v is False
    ok_dir, _ = validate_audio_file(str(tmp_path))
    assert ok_dir is False
