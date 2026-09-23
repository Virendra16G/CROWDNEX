from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import random

@dataclass
class PersonDetection:
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def bounding_box(self) -> Tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2


class BasePersonDetector(ABC):
    """Abstract interface for Person Detector implementations."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[PersonDetection]:
        """Runs detection on an image frame and returns a list of PersonDetection objects."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if the detector weights/hardware are ready."""
        pass


class DemoDetector(BasePersonDetector):
    """
    Simulated person detector when YOLO model or video hardware is unavailable.
    Procedurally synthesizes bounding boxes across frame dimensions.
    """

    def __init__(self, target_count: int = 15):
        self.target_count = target_count

    def set_target_count(self, count: int):
        self.target_count = count

    def is_available(self) -> bool:
        return True

    def detect(self, frame: np.ndarray) -> List[PersonDetection]:
        h, w = frame.shape[:2] if frame is not None and frame.size > 0 else (720, 1280)
        detections = []
        
        # Deterministic generation based on random seed for smooth simulation
        for i in range(self.target_count):
            cx = (w * 0.1) + ((i * 73) % int(w * 0.8)) + random.uniform(-10, 10)
            cy = (h * 0.1) + ((i * 51) % int(h * 0.8)) + random.uniform(-10, 10)
            bw = random.uniform(30, 50)
            bh = random.uniform(70, 110)
            
            x1 = max(0.0, cx - bw / 2.0)
            y1 = max(0.0, cy - bh / 2.0)
            x2 = min(float(w), cx + bw / 2.0)
            y2 = min(float(h), cy + bh / 2.0)
            conf = random.uniform(0.70, 0.95)

            detections.append(PersonDetection(
                confidence=conf,
                x1=x1, y1=y1, x2=x2, y2=y2
            ))

        return detections
