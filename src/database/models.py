from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

@dataclass
class Facility:
    id: str
    name: str
    facility_type: str
    total_guards: int = 20
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

@dataclass
class Zone:
    id: str
    facility_id: str
    name: str
    area: float
    capacity: int
    expected_direction: str = "RIGHT"
    minimum_guards: int = 1
    priority: int = 1
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 640.0
    y2: float = 360.0

@dataclass
class Guard:
    id: str
    name: str
    status: str = "AVAILABLE"  # AVAILABLE, ASSIGNED, ON DUTY, OFFLINE, UNAVAILABLE
    assigned_zone: Optional[str] = None
    manual_override: bool = False
    allocation_type: str = "Automatic"  # Automatic, Manual
    assigned_at: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

@dataclass
class Observation:
    id: Optional[int] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    zone_id: str = "ZONE_A"
    people_count: int = 0
    density: float = 0.0
    density_change: float = 0.0
    movement_score: float = 0.0
    counterflow_ratio: float = 0.0
    abnormal_movement: bool = False
    sound_intensity: float = 0.0

@dataclass
class RiskRecord:
    id: Optional[int] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    zone_id: str = "ZONE_A"
    risk_score: float = 0.0
    risk_level: str = "SAFE"  # SAFE, WARNING, HIGH RISK, CRITICAL
    density_score: float = 0.0
    density_change_score: float = 0.0
    movement_score: float = 0.0
    counterflow_score: float = 0.0
    audio_score: float = 0.0
    primary_reason: str = "Normal conditions"

@dataclass
class Alert:
    id: Optional[int] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    zone_id: str = "ZONE_A"
    severity: str = "HIGH RISK"  # HIGH RISK, CRITICAL
    risk_score: float = 0.0
    message: str = ""
    status: str = "ACTIVE"  # ACTIVE, ACKNOWLEDGED, RESOLVED

@dataclass
class Recommendation:
    id: Optional[int] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    zone_id: str = "ZONE_A"
    priority: str = "MEDIUM"  # LOW, MEDIUM, HIGH, URGENT
    action: str = ""
    reason: str = ""
    status: str = "ACTIVE"  # ACTIVE, EXECUTED, DISMISSED

@dataclass
class RecoveryRecord:
    id: Optional[int] = None
    zone_id: str = "ZONE_A"
    start_time: str = field(default_factory=lambda: datetime.now().isoformat())
    end_time: Optional[str] = None
    previous_risk: str = "CRITICAL"
    final_risk: str = "SAFE"
    stable_seconds: float = 0.0
    status: str = "IN_PROGRESS"  # IN_PROGRESS, VERIFIED, CANCELLED

@dataclass
class SystemEvent:
    id: Optional[int] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    event_type: str = "INFO"  # INFO, ALERT, RECOVERY, GUARD_REALLOCATION, SYSTEM
    zone_id: Optional[str] = None
    message: str = ""
