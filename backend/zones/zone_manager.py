import json
import math
import os
import threading
from typing import List, Dict, Tuple, Optional
import numpy as np
from core.paths import ZONES_JSON, resolve_path
from src.utils.logger import logger

class FacilityZone:
    def __init__(
        self,
        zone_id: str,
        name: str,
        capacity: int = 100,
        area: float = 100.0,
        expected_direction: str = "RIGHT",
        minimum_guards: int = 1,
        priority: int = 2,
        polygon: Optional[List[List[float]]] = None,
        x1: float = 0.0,
        y1: float = 0.0,
        x2: float = 640.0,
        y2: float = 480.0
    ):
        self.id = zone_id
        self.name = name
        self.capacity = max(1, int(capacity))
        self.area = max(1.0, float(area))
        self.expected_direction = expected_direction.upper()
        self.minimum_guards = int(minimum_guards)
        self.priority = int(priority)
        
        # If polygon is provided, use it; otherwise use rectangle coordinates
        if polygon and len(polygon) >= 3:
            self.polygon = polygon
            xs = [p[0] for p in polygon]
            ys = [p[1] for p in polygon]
            self.x1, self.x2 = min(xs), max(xs)
            self.y1, self.y2 = min(ys), max(ys)
        else:
            self.x1, self.y1, self.x2, self.y2 = float(x1), float(y1), float(x2), float(y2)
            self.polygon = [
                [self.x1, self.y1],
                [self.x2, self.y1],
                [self.x2, self.y2],
                [self.x1, self.y2]
            ]

    def contains_point(self, px: float, py: float) -> bool:
        """
        Ray-casting algorithm to test whether point (px, py) is strictly inside the zone polygon.
        """
        n = len(self.polygon)
        inside = False
        p1x, p1y = self.polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = self.polygon[i % n]
            if py > min(p1y, p2y):
                if py <= max(p1y, p2y):
                    if px <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (py - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or px <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        return inside

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "name": self.name,
            "capacity": self.capacity,
            "area": self.area,
            "expected_direction": self.expected_direction,
            "minimum_guards": self.minimum_guards,
            "priority": self.priority,
            "polygon": self.polygon,
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2
        }


def _num(value, name: str, cast=float):
    """Strict numeric conversion: rejects NaN/inf/non-numeric input with ValueError."""
    if isinstance(value, bool):
        raise ValueError(f"'{name}' must be numeric, got {value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be numeric, got {value!r}")
    if math.isnan(f) or math.isinf(f):
        raise ValueError(f"'{name}' must be a finite number, got {value!r}")
    return cast(f)


def build_zone(item: Dict, fallback_index: Optional[int] = 1) -> FacilityZone:
    """Validates a raw zone dict and builds a FacilityZone (raises ValueError)."""
    if not isinstance(item, dict):
        raise ValueError("Zone must be an object")
    if "id" in item and item["id"] is not None:
        raw_id = item["id"]
        if not isinstance(raw_id, (str, int)) or isinstance(raw_id, bool):
            raise ValueError("Zone id must be a string")
        zid = str(raw_id).strip().upper()
        if not zid:
            raise ValueError("Zone id must not be empty or blank")
    elif "id" in item or fallback_index is None:
        raise ValueError("Zone id must not be empty or blank")
    else:
        zid = f"ZONE_{fallback_index}"
    name = item.get("name")
    name = str(name).strip() if name is not None else ""
    if not name:
        name = f"Zone {zid}"
    polygon = item.get("polygon")
    if polygon is not None:
        if not isinstance(polygon, list) or (len(polygon) > 0 and len(polygon) < 3):
            raise ValueError("polygon must be a list of at least 3 [x, y] numeric points")
        try:
            polygon = [[_num(p[0], "polygon x"), _num(p[1], "polygon y")] for p in polygon]
        except (TypeError, IndexError, KeyError):
            raise ValueError("polygon must be a list of [x, y] numeric points")

    raw_capacity = item["capacity"] if "capacity" in item else 100
    capacity = _num(raw_capacity, "capacity", int)
    if capacity <= 0:
        raise ValueError(f"'capacity' must be positive, got {raw_capacity!r}")

    raw_area = item["area"] if "area" in item else 100.0
    area = _num(raw_area, "area", float)
    if area <= 0.0:
        raise ValueError(f"'area' must be positive, got {raw_area!r}")

    raw_min_guards = item["minimum_guards"] if "minimum_guards" in item else 1
    minimum_guards = _num(raw_min_guards, "minimum_guards", int)
    if minimum_guards < 0:
        raise ValueError(f"'minimum_guards' must be >= 0, got {raw_min_guards!r}")

    raw_priority = item["priority"] if "priority" in item else 2
    priority = _num(raw_priority, "priority", int)
    if priority <= 0:
        raise ValueError(f"'priority' must be positive, got {raw_priority!r}")

    x1 = _num(item["x1"] if "x1" in item else 0.0, "x1")
    y1 = _num(item["y1"] if "y1" in item else 0.0, "y1")
    x2 = _num(item["x2"] if "x2" in item else 640.0, "x2")
    y2 = _num(item["y2"] if "y2" in item else 480.0, "y2")

    return FacilityZone(
        zone_id=zid,
        name=name,
        capacity=capacity,
        area=area,
        expected_direction=str(item.get("expected_direction", "RIGHT") or "RIGHT"),
        minimum_guards=minimum_guards,
        priority=priority,
        polygon=polygon,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


class ZoneManager:
    """
    Manages spatial facility zones, polygon containment, and zone configuration persistence.
    All mutations and reads go through an RLock; iteration is always over snapshot copies.
    """

    def __init__(self, config_file: Optional[str] = None):
        self.config_file = resolve_path(config_file) if config_file else ZONES_JSON
        self._lock = threading.RLock()
        self.zones: Dict[str, FacilityZone] = {}
        self.load_zones()

    def load_zones(self):
        """Loads zones from JSON config or initial default facility zones."""
        with self._lock:
            if os.path.exists(self.config_file):
                try:
                    with open(self.config_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    zones = {}
                    raw_list = data if isinstance(data, list) else data.get("zones", [])
                    for item in raw_list:
                        z = FacilityZone(
                            zone_id=item["id"],
                            name=item["name"],
                            capacity=item.get("capacity", 100),
                            area=item.get("area", 100.0),
                            expected_direction=item.get("expected_direction", "RIGHT"),
                            minimum_guards=item.get("minimum_guards", 1),
                            priority=item.get("priority", 2),
                            polygon=item.get("polygon"),
                            x1=item.get("x1", 0.0),
                            y1=item.get("y1", 0.0),
                            x2=item.get("x2", 640.0),
                            y2=item.get("y2", 480.0)
                        )
                        zones[z.id] = z
                    self.zones = zones
                    logger.info(f"Loaded {len(self.zones)} zones from {self.config_file}")
                    return
                except Exception as e:
                    logger.warning(f"Error reading zones config: {e}. Generating defaults.")

            # Default standard 3-zone layout
            self.zones = {
                "ZONE_A": FacilityZone("ZONE_A", "Main Entrance Corridor", capacity=150, area=120.0, expected_direction="RIGHT", minimum_guards=2, priority=3, x1=20, y1=40, x2=220, y2=440),
                "ZONE_B": FacilityZone("ZONE_B", "Central Stage Plaza", capacity=250, area=200.0, expected_direction="UP", minimum_guards=4, priority=4, x1=230, y1=40, x2=430, y2=440),
                "ZONE_C": FacilityZone("ZONE_C", "Food & Restway Exit", capacity=100, area=80.0, expected_direction="RIGHT", minimum_guards=1, priority=2, x1=440, y1=40, x2=620, y2=440)
            }
            self.save_zones()

    def save_zones(self):
        """Persists zone configuration to JSON (atomic write)."""
        with self._lock:
            try:
                d = os.path.dirname(self.config_file)
                if d:
                    os.makedirs(d, exist_ok=True)
                tmp = self.config_file + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump({"zones": [z.to_dict() for z in self.zones.values()]}, f, indent=2)
                os.replace(tmp, self.config_file)
                logger.info("Saved zones configuration.")
            except Exception as e:
                logger.error(f"Failed to save zones: {e}")

    def get_all_zones(self) -> List[FacilityZone]:
        with self._lock:
            return list(self.zones.values())

    def get_zone(self, zone_id: str) -> Optional[FacilityZone]:
        with self._lock:
            return self.zones.get(zone_id)

    def upsert_zone(self, zone_dict: Dict) -> FacilityZone:
        """Adds/updates a zone. Raises ValueError on blank id or non-numeric/non-positive values."""
        with self._lock:
            z = build_zone(zone_dict, fallback_index=None)
            self.zones[z.id] = z
            self.save_zones()
            return z

    def delete_zone(self, zone_id: str) -> bool:
        with self._lock:
            key = zone_id if zone_id in self.zones else str(zone_id).strip().upper()
            if key in self.zones:
                del self.zones[key]
                self.save_zones()
                return True
            return False

    def set_zones(self, zones_list: List[Dict]):
        """Completely replaces all existing zones with the provided zones list.
        Validates every entry first so a bad list never leaves a partial state."""
        new_zones = {}
        for idx, item in enumerate(zones_list):
            z = build_zone(item, fallback_index=idx + 1)
            new_zones[z.id] = z
        with self._lock:
            self.zones = new_zones
            self.save_zones()
            logger.info(f"Set and saved {len(self.zones)} active zones.")

    def assign_point_to_zone(self, px: float, py: float) -> Optional[str]:
        """Finds which zone contains the given (px, py) coordinate."""
        with self._lock:
            snapshot = list(self.zones.items())
        for zid, zone in snapshot:
            if zone.contains_point(px, py):
                return zid
        return None
