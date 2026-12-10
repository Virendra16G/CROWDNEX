import os
from typing import List, Optional
import numpy as np
from core.paths import yolo_model_path, resolve_path
from src.detection.person_detector import BasePersonDetector, PersonDetection
from src.utils.logger import logger

class YOLODetector(BasePersonDetector):
    """
    YOLOv8 Person Detector wrapper.
    Attempts to load Ultralytics YOLO model. If unavailable, flags model as ready=False.
    """

    def __init__(self, model_path: Optional[str] = None, confidence_threshold: float = 0.40):
        if model_path is None or model_path == "models/yolov8n.pt":
            self.model_path = yolo_model_path()
        else:
            resolved = resolve_path(model_path)
            self.model_path = resolved if os.path.exists(resolved) else model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self._available = False
        self._init_model()

    def _init_model(self):
        try:
            from ultralytics import YOLO
            if os.path.exists(self.model_path) or self.model_path == "yolov8n.pt":
                logger.info(f"Loading YOLO model from {self.model_path}...")
                self.model = YOLO(self.model_path)
                self._available = True
                logger.info("YOLO model successfully loaded.")
            else:
                logger.warning(f"YOLO model file not found at {self.model_path}. YOLO Detector disabled.")
                self._available = False
        except ImportError:
            logger.warning("Ultralytics package not installed. YOLO Detector disabled.")
            self._available = False
        except Exception as e:
            logger.warning(f"Failed to initialize YOLO model: {e}")
            self._available = False

    def is_available(self) -> bool:
        return self._available

    def set_confidence(self, conf: float):
        self.confidence_threshold = conf

    def detect(self, frame: np.ndarray) -> List[PersonDetection]:
        if not self._available or self.model is None:
            return []

        try:
            results = self.model(frame, verbose=False, conf=self.confidence_threshold, classes=[0])  # Class 0 = Person
            detections = []

            for result in results:
                boxes = result.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    if cls_id == 0:  # Person
                        conf = float(box.conf[0])
                        xyxy = box.xyxy[0].tolist()
                        detections.append(PersonDetection(
                            confidence=conf,
                            x1=float(xyxy[0]),
                            y1=float(xyxy[1]),
                            x2=float(xyxy[2]),
                            y2=float(xyxy[3])
                        ))
            return detections
        except Exception as e:
            logger.error(f"YOLO detection error: {e}")
            return []
