import os
import time
import threading
from typing import List, Tuple, Dict, Optional
import numpy as np
from core.paths import yolo_model_path, resolve_path
from src.utils.logger import logger

class DetectionBox:
    def __init__(self, x1: float, y1: float, x2: float, y2: float, confidence: float, class_id: int = 0):
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.x2 = float(x2)
        self.y2 = float(y2)
        self.confidence = float(confidence)
        self.class_id = int(class_id)
        self.center_x = float((x1 + x2) / 2.0)
        self.center_y = float((y1 + y2) / 2.0)
        self.width = float(abs(x2 - x1))
        self.height = float(abs(y2 - y1))

    @property
    def bounding_box(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def to_dict(self) -> Dict:
        return {
            "x1": round(self.x1, 1),
            "y1": round(self.y1, 1),
            "x2": round(self.x2, 1),
            "y2": round(self.y2, 1),
            "confidence": round(self.confidence, 2),
            "center": [round(self.center_x, 1), round(self.center_y, 1)]
        }


class YOLOPersonDetector:
    """
    High-performance YOLOv8 Person Detector.
    - Caches model weights (loads once)
    - Auto-detects CUDA GPU vs CPU
    - Filters strictly for Class 0 (Person)
    - Calculates genuine inference time and Processing FPS
    - Clean error handling (never outputs fake detections on failure)
    """

    def __init__(self, model_name: Optional[str] = None, confidence: float = 0.40, load: bool = True):
        if not model_name or model_name == "yolov8n.pt":
            self.model_name = yolo_model_path()
        else:
            candidate = resolve_path(model_name)
            self.model_name = candidate if os.path.exists(candidate) else model_name
        # RLock: serialises inference and model loading across threads.
        self._lock = threading.RLock()
        self._load_attempted = False
        self.confidence = confidence
        self.model = None
        self.is_loaded = False
        self.device = "CPU"
        self.last_error: Optional[str] = None
        self.inference_fps: float = 0.0
        self.inference_time_ms: float = 0.0
        if load:
            self.load_model()

    def ensure_loaded(self) -> bool:
        """Loads the model once on first use (lazy init). Returns is_loaded."""
        with self._lock:
            if not self.is_loaded and not self._load_attempted:
                self.load_model()
            return self.is_loaded

    def load_model(self) -> Tuple[bool, str]:
        """Loads and caches the YOLO model onto the optimal available hardware device."""
        with self._lock:
            return self._load_model_locked()

    def _load_model_locked(self) -> Tuple[bool, str]:
        self._load_attempted = True
        try:
            import torch
            from ultralytics import YOLO

            if torch.cuda.is_available():
                self.device = "GPU"
                torch_device = "cuda:0"
            else:
                self.device = "CPU"
                torch_device = "cpu"

            logger.info(f"Loading YOLO model '{self.model_name}' on device '{self.device}'...")
            self.model = YOLO(self.model_name)
            # Warm up with dummy inference
            dummy = np.zeros((320, 320, 3), dtype=np.uint8)
            self.model(dummy, verbose=False, device=torch_device, conf=self.confidence, classes=[0])

            self.is_loaded = True
            self.last_error = None
            logger.info(f"YOLO detector successfully initialized on {self.device}.")
            return True, f"Loaded on {self.device}"

        except ImportError as e:
            self.is_loaded = False
            self.last_error = f"Ultralytics or PyTorch not available: {e}"
            logger.warning(self.last_error)
            return False, self.last_error
        except Exception as e:
            self.is_loaded = False
            self.last_error = f"Failed to initialize YOLO model: {e}"
            logger.error(self.last_error)
            return False, self.last_error

    def set_confidence(self, conf: float):
        with self._lock:
            self._set_conf(conf)

    def _set_conf(self, conf: float):
        self.confidence = max(0.05, min(0.95, float(conf)))

    def detect(self, frame: np.ndarray) -> List[DetectionBox]:
        """
        Runs person detection on a single frame.
        Returns strictly detections of class 0 (person).
        """
        if frame is None or getattr(frame, "size", 0) == 0:
            return []

        with self._lock:
            return self._detect_locked(frame)

    def _detect_locked(self, frame: np.ndarray) -> List[DetectionBox]:
        if not self.is_loaded and not self._load_attempted:
            self.load_model()
        if not self.is_loaded or self.model is None:
            return []

        start_time = time.time()
        try:
            # Inference strictly for class 0 (person)
            results = self.model(
                frame,
                verbose=False,
                conf=self.confidence,
                classes=[0],
                imgsz=640
            )

            detections: List[DetectionBox] = []
            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    if cls_id == 0:  # Strictly Person
                        conf = float(box.conf[0].item())
                        xyxy = box.xyxy[0].tolist()
                        detections.append(DetectionBox(
                            x1=xyxy[0],
                            y1=xyxy[1],
                            x2=xyxy[2],
                            y2=xyxy[3],
                            confidence=conf,
                            class_id=0
                        ))

            elapsed = time.time() - start_time
            self.inference_time_ms = elapsed * 1000.0
            if elapsed > 0:
                self.inference_fps = round(1.0 / elapsed, 1)

            return detections

        except Exception as e:
            self.last_error = str(e)
            logger.error(f"YOLO detection error: {e}")
            return []

    def get_status(self) -> Dict:
        with self._lock:
            return {
                "is_loaded": self.is_loaded,
                "device": self.device,
                "model_name": self.model_name,
                "confidence": self.confidence,
                "inference_fps": self.inference_fps,
                "inference_time_ms": round(self.inference_time_ms, 1),
                "error": self.last_error
            }
