import json
import os
from typing import List, Dict, Tuple, Optional
import numpy as np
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


class ZoneManager:
    """
    Manages spatial facility zones, polygon containment, and zone configuration persistence.
    """

    def __init__(self, config_file: str = "config/zones.json"):
        self.config_file = config_file
        self.zones: Dict[str, FacilityZone] = {}
        self.load_zones()

    def load_zones(self):
        """Loads zones from JSON config or initial default facility zones."""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, "r") as f:
                    data = json.load(f)
                self.zones = {}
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
                    self.zones[z.id] = z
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
        """Persists zone configuration to JSON."""
        os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
        try:
            with open(self.config_file, "w") as f:
                json.dump({"zones": [z.to_dict() for z in self.zones.values()]}, f, indent=2)
            logger.info("Saved zones configuration.")
        except Exception as e:
            logger.error(f"Failed to save zones: {e}")

    def get_all_zones(self) -> List[FacilityZone]:
        return list(self.zones.values())

    def get_zone(self, zone_id: str) -> Optional[FacilityZone]:
        return self.zones.get(zone_id)

    def upsert_zone(self, zone_dict: Dict) -> FacilityZone:
        zid = zone_dict.get("id", f"ZONE_{len(self.zones)+1}").strip().upper()
        z = FacilityZone(
            zone_id=zid,
            name=zone_dict.get("name", f"Zone {zid}"),
            capacity=int(zone_dict.get("capacity", 100)),
            area=float(zone_dict.get("area", 100.0)),
            expected_direction=zone_dict.get("expected_direction", "RIGHT"),
            minimum_guards=int(zone_dict.get("minimum_guards", 1)),
            priority=int(zone_dict.get("priority", 2)),
            polygon=zone_dict.get("polygon"),
            x1=float(zone_dict.get("x1", 0)),
            y1=float(zone_dict.get("y1", 0)),
            x2=float(zone_dict.get("x2", 640)),
            y2=float(zone_dict.get("y2", 480))
        )
        self.zones[zid] = z
        self.save_zones()
        return z

    def delete_zone(self, zone_id: str) -> bool:
        if zone_id in self.zones:
            del self.zones[zone_id]
            self.save_zones()
            return True
        return False

    def set_zones(self, zones_list: List[Dict]):
        """Completely replaces all existing zones with the provided zones list."""
        new_zones = {}
        for idx, item in enumerate(zones_list):
            zid = item.get("id", f"ZONE_{idx+1}").strip().upper()
            z = FacilityZone(
                zone_id=zid,
                name=item.get("name", f"Zone {zid}"),
                capacity=int(item.get("capacity", 100)),
                area=float(item.get("area", 100.0)),
                expected_direction=item.get("expected_direction", "RIGHT"),
                minimum_guards=int(item.get("minimum_guards", 1)),
                priority=int(item.get("priority", 2)),
                polygon=item.get("polygon"),
                x1=float(item.get("x1", 0)),
                y1=float(item.get("y1", 0)),
                x2=float(item.get("x2", 640)),
                y2=float(item.get("y2", 480))
            )
            new_zones[zid] = z
        self.zones = new_zones
        self.save_zones()
        logger.info(f"Set and saved {len(self.zones)} active zones.")

    def assign_point_to_zone(self, px: float, py: float) -> Optional[str]:
        """Finds which zone contains the given (px, py) coordinate."""
        for zid, zone in self.zones.items():
            if zone.contains_point(px, py):
                return zid
        return None

