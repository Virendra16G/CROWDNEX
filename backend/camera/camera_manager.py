import cv2
import time
import threading
import queue
from typing import Optional, Tuple, List, Dict
import numpy as np
from src.utils.logger import logger

class CameraManager:
    """
    Thread-safe Camera and Video Stream Manager.
    Features:
    - Bounded frame queue (drops stale frames for true real-time low latency)
    - Supports Physical Webcams (0, 1, 2...), IP Streams (RTSP/HTTP), and Video Files
    - Calculates true Camera Capture FPS and hardware latency
    - Graceful disconnect/reconnect and error handling
    """

    def __init__(self, max_queue_size: int = 2):
        self.cap: Optional[cv2.VideoCapture] = None
        self.source_type: str = "LIVE"  # "LIVE", "VIDEO", "DEMO"
        self.source_target: str = "0"
        self.is_running: bool = False
        self.is_paused: bool = False
        self.connection_status: str = "DISCONNECTED"  # CONNECTING, CONNECTED, DISCONNECTED, ERROR
        self.status_message: str = "Camera idle"
        
        self.frame_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self.capture_thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        
        # Performance telemetry
        self.camera_fps: float = 0.0
        self.frame_count: int = 0
        self.fps_start_time: float = time.time()
        self.last_frame_time: float = time.time()
        self.capture_latency_ms: float = 0.0
        self.raw_frame_shape: Tuple[int, int] = (0, 0)
        self.reconnect_attempts: int = 0

    @staticmethod
    def list_available_cameras(max_tested: int = 4) -> List[Dict]:
        """Probes system to discover connected physical webcam indices."""
        available = []
        for i in range(max_tested):
            try:
                cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if hasattr(cv2, 'CAP_DSHOW') else cv2.CAP_ANY)
                if cap is not None and cap.isOpened():
                    ret, _ = cap.read()
                    if ret:
                        available.append({"index": i, "name": f"Camera {i}"})
                    cap.release()
            except Exception as e:
                logger.debug(f"Camera index {i} check error: {e}")
        return available if available else [{"index": 0, "name": "Camera 0 (Default)"}]

    def start(self, source: str = "0", source_type: str = "LIVE") -> Tuple[bool, str]:
        """
        Starts the continuous frame capture thread.
        source: '0', '1', 'rtsp://...', 'http://...', or file path.
        source_type: 'LIVE' or 'VIDEO'.
        """
        with self.lock:
            if self.is_running:
                self.stop()

            self.connection_status = "CONNECTING"
            self.status_message = f"Connecting to {source}..."
            self.source_type = source_type
            self.source_target = str(source)
            self.reconnect_attempts = 0

        # Attempt to open video capture
        try:
            if source_type == "LIVE":
                if source.isdigit():
                    # Camera index on Windows works best with DirectShow (CAP_DSHOW) or default
                    backend = cv2.CAP_DSHOW if hasattr(cv2, 'CAP_DSHOW') else cv2.CAP_ANY
                    cap = cv2.VideoCapture(int(source), backend)
                else:
                    # RTSP or HTTP stream URL
                    cap = cv2.VideoCapture(source)
            elif source_type == "VIDEO":
                cap = cv2.VideoCapture(source)
            else:
                self.connection_status = "ERROR"
                self.status_message = "Invalid source type specified."
                return False, self.status_message

            if not cap.isOpened():
                cap.release()
                with self.lock:
                    self.connection_status = "ERROR"
                    self.status_message = f"Unable to access camera or stream ({source})."
                    self.is_running = False
                logger.error(self.status_message)
                return False, self.status_message

            # Camera opened successfully!
            # Optionally configure camera buffer size to 1 for lowest latency
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            # Read test frame
            ret, test_frame = cap.read()
            if not ret or test_frame is None:
                cap.release()
                with self.lock:
                    self.connection_status = "ERROR"
                    self.status_message = "Unable to read initial frame from camera."
                    self.is_running = False
                return False, self.status_message

            h, w = test_frame.shape[:2]
            with self.lock:
                self.cap = cap
                self.raw_frame_shape = (w, h)
                self.is_running = True
                self.is_paused = False
                self.connection_status = "CONNECTED"
                self.status_message = f"Connected ({w}x{h})"
                self.frame_count = 0
                self.fps_start_time = time.time()
                self.last_frame_time = time.time()
                # Empty any leftover frames
                while not self.frame_queue.empty():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        break

            # Launch capture worker thread
            self.capture_thread = threading.Thread(
                target=self._capture_worker,
                name="CameraCaptureWorker",
                daemon=True
            )
            self.capture_thread.start()
            logger.info(f"Camera successfully started on source: {source}")
            return True, "Connected successfully"

        except Exception as e:
            with self.lock:
                self.connection_status = "ERROR"
                self.status_message = f"Camera initialization failed: {str(e)}"
                self.is_running = False
            logger.error(f"Error starting camera: {e}")
            return False, self.status_message

    def _capture_worker(self):
        """Dedicated background thread reading frames at hardware rate."""
        fps_counter = 0
        fps_timer = time.time()
        
        # Pacing for video files to mimic real-time playback
        video_fps = 30.0
        if self.source_type == "VIDEO" and self.cap:
            v_fps = self.cap.get(cv2.CAP_PROP_FPS)
            if v_fps and v_fps > 0:
                video_fps = v_fps
        frame_interval = 1.0 / max(1.0, video_fps)

        while self.is_running:
            if self.is_paused:
                time.sleep(0.05)
                continue

            start_t = time.time()

            if self.cap is None or not self.cap.isOpened():
                time.sleep(0.1)
                continue

            ret, frame = self.cap.read()

            if not ret or frame is None:
                if self.source_type == "VIDEO":
                    # Loop video or notify end
                    logger.info("Video reached end of file. Rewinding...")
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.05)
                    continue
                else:
                    logger.warning("Camera frame read failed. Attempting reconnect...")
                    with self.lock:
                        self.connection_status = "DISCONNECTED"
                        self.status_message = "Camera disconnected."
                    time.sleep(0.5)
                    continue

            now = time.time()
            self.capture_latency_ms = (now - start_t) * 1000.0
            self.last_frame_time = now

            # FPS calculation
            fps_counter += 1
            if now - fps_timer >= 1.0:
                self.camera_fps = round(fps_counter / (now - fps_timer), 1)
                fps_counter = 0
                fps_timer = now

            # Put frame in bounded queue (drop oldest frame if full to prevent lag)
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass

            try:
                self.frame_queue.put_nowait((frame, now))
            except queue.Full:
                pass

            # Pacing for video file playback
            if self.source_type == "VIDEO":
                elapsed = time.time() - start_t
                sleep_t = frame_interval - elapsed
                if sleep_t > 0:
                    time.sleep(sleep_t)

    def get_latest_frame(self) -> Optional[Tuple[np.ndarray, float]]:
        """Retrieves the latest captured frame and timestamp, non-blocking."""
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None

    def pause(self):
        with self.lock:
            self.is_paused = True

    def resume(self):
        with self.lock:
            self.is_paused = False

    def stop(self):
        """Stops capture thread and cleanly releases hardware resources."""
        with self.lock:
            self.is_running = False
            self.is_paused = False
            self.connection_status = "STOPPED"
            self.status_message = "Camera stopped."

        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=1.5)

        with self.lock:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception as e:
                    logger.warning(f"Error releasing camera: {e}")
                self.cap = None

            # Empty queue
            while not self.frame_queue.empty():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    break

        logger.info("Camera successfully stopped and released.")

    def get_status(self) -> Dict:
        """Returns snapshot of current camera status."""
        return {
            "is_running": self.is_running,
            "is_paused": self.is_paused,
            "connection_status": self.connection_status,
            "status_message": self.status_message,
            "source_type": self.source_type,
            "source_target": self.source_target,
            "camera_fps": self.camera_fps,
            "latency_ms": round(self.capture_latency_ms, 1),
            "resolution": f"{self.raw_frame_shape[0]}x{self.raw_frame_shape[1]}" if self.raw_frame_shape[0] > 0 else "N/A"
        }
