import time
import random
import numpy as np
from typing import Dict, List, Tuple
from core.tracking_math import direction_unit_vector, get_opposite_direction
from src.database.models import Zone, RiskRecord, Observation
from src.detection.person_detector import PersonDetection
from src.tracking.bytetrack_tracker import TrackedPerson, calculate_velocity, classify_direction

class DemoSimulationEngine:
    """
    Multi-Scenario Deterministic Crowd Simulation Engine for CrowdNex Demo Mode.
    Simulates realistic crowd telemetry, object tracks, and acoustic levels across 8 scenarios.
    """

    SCENARIOS = [
        "NORMAL CROWD",
        "RAPID CROWD INCREASE",
        "HIGH DENSITY",
        "COUNTER-FLOW",
        "ABNORMAL MOVEMENT",
        "ACOUSTIC CHANGE",
        "COMBINED CRITICAL SCENARIO",
        "RECOVERY SCENARIO"
    ]

    def __init__(self, zones: List[Zone]):
        self.zones = zones
        self.active_scenario = "NORMAL CROWD"
        self.playback_speed = 1.0
        self.step_index = 0
        self.start_time = time.time()

    def set_scenario(self, scenario_name: str):
        if scenario_name in self.SCENARIOS:
            self.active_scenario = scenario_name
            self.step_index = 0
            self.start_time = time.time()

    def set_speed(self, speed: float):
        self.playback_speed = max(0.1, min(10.0, speed))

    def step(self) -> Dict[str, Dict]:
        """
        Advances the simulation by 1 step and returns zone telemetry dictionary:
        {zone_id: {people_count, density, rate_of_change, abnormal_score, counterflow_ratio, audio_level, is_audio_spike, tracks, detections}}
        """
        self.step_index += 1
        results = {}
        now = time.time()

        for z in self.zones:
            telemetry = self._generate_zone_telemetry(z, self.step_index)
            results[z.id] = telemetry

        return results

    def _generate_zone_telemetry(self, zone: Zone, step: int) -> Dict:
        """Generates zone-specific simulated telemetry based on active scenario."""
        sc = self.active_scenario
        cap = zone.capacity
        area = zone.area

        # Default Normal parameters
        count = max(0, int(cap * 0.35) + random.randint(-5, 5))
        rate_of_change = random.uniform(0.0, 0.5)
        counterflow = random.uniform(0.05, 0.12)
        abnormal = random.uniform(5.0, 15.0)
        audio_level = random.uniform(0.25, 0.40)
        audio_spike = False

        if sc == "NORMAL CROWD":
            count = max(0, int(cap * 0.30) + random.randint(-3, 3))

        elif sc == "RAPID CROWD INCREASE":
            # Ramp count over steps: 250 -> 300 -> 370 -> 450 -> 520 -> 600
            ramp = min(1.0, step / 15.0)
            count = max(0, int(cap * (0.30 + 0.85 * ramp)))
            rate_of_change = 4.5 + ramp * 3.0

        elif sc == "HIGH DENSITY":
            count = max(0, int(cap * 0.92) + random.randint(-2, 5))
            rate_of_change = 1.2

        elif sc == "COUNTER-FLOW":
            count = max(0, int(cap * 0.55))
            counterflow = 0.48 + random.uniform(-0.05, 0.05)

        elif sc == "ABNORMAL MOVEMENT":
            count = max(0, int(cap * 0.50))
            abnormal = 85.0 + random.uniform(-5.0, 5.0)

        elif sc == "ACOUSTIC CHANGE":
            count = max(0, int(cap * 0.40))
            audio_level = 0.85 + random.uniform(-0.05, 0.05)
            audio_spike = True

        elif sc == "COMBINED CRITICAL SCENARIO":
            count = max(0, int(cap * 0.95))
            rate_of_change = 6.0
            counterflow = 0.52
            abnormal = 90.0
            audio_level = 0.90
            audio_spike = True

        elif sc == "RECOVERY SCENARIO":
            # Decay from critical down to safe
            decay = max(0.0, 1.0 - (step / 20.0))
            count = max(0, int(cap * (0.25 + 0.65 * decay)))
            rate_of_change = 0.0
            counterflow = 0.08 * decay
            abnormal = 10.0 * decay
            audio_level = 0.30

        count = max(0, count)

        density = count / area if area > 0 else 0.0

        # Generate synthetic detections & tracks for video rendering
        detections, tracks = self._synthesize_tracks(zone, count, counterflow, abnormal)

        return {
            "people_count": count,
            "density": density,
            "rate_of_change": rate_of_change,
            "abnormal_score": abnormal,
            "counterflow_ratio": counterflow,
            "audio_level": audio_level,
            "is_audio_spike": audio_spike,
            "detections": detections,
            "tracks": tracks
        }

    def _synthesize_tracks(self, zone: Zone, count: int, counterflow_ratio: float, abnormal_score: float) -> Tuple[List[PersonDetection], List[TrackedPerson]]:
        """Procedurally creates detections and tracks for rendering overlay bounding boxes."""
        num_render = min(25, max(5, count // 10))
        detections = []
        tracks = []

        w = zone.x2 - zone.x1
        h = zone.y2 - zone.y1

        for i in range(1, num_render + 1):
            cx = zone.x1 + random.uniform(20, max(30, w - 20))
            cy = zone.y1 + random.uniform(20, max(30, h - 20))
            bw, bh = 35.0, 80.0

            x1, y1 = max(0.0, cx - bw / 2.0), max(0.0, cy - bh / 2.0)
            x2, y2 = cx + bw / 2.0, cy + bh / 2.0

            det = PersonDetection(confidence=random.uniform(0.80, 0.95), x1=x1, y1=y1, x2=x2, y2=y2)
            detections.append(det)

            # Determine synthetic direction based on true opposite & 8-compass vectors
            if random.random() < counterflow_ratio:
                dir_str = get_opposite_direction(zone.expected_direction)
                ux, uy = direction_unit_vector(dir_str)
                dx, dy = ux * 15.0, uy * 15.0
            else:
                dir_str = (zone.expected_direction or "RIGHT").upper()
                ux, uy = direction_unit_vector(dir_str)
                dx, dy = ux * 12.0, uy * 12.0

            speed = float(np.sqrt(dx*dx + dy*dy)) if (dx or dy) else 0.0
            if abnormal_score > 50.0:
                speed *= random.uniform(1.5, 2.5)

            tp = TrackedPerson(
                track_id=i,
                current_position=(cx, cy),
                previous_position=(cx - dx, cy - dy),
                velocity=(dx, dy),
                speed=speed,
                direction=dir_str,
                zone_id=zone.id,
                bounding_box=(x1, y1, x2, y2)
            )
            tracks.append(tp)

        return detections, tracks
