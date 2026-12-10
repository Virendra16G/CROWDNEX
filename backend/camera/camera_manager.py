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
    - Graceful disconnect with real reconnect (exponential backoff)

    Locking model:
    - ``self.lock`` (RLock) guards short state updates only.
    - ``self._op_lock`` (RLock) serialises whole start()/stop() operations so
      start() while running can safely call stop() (no self-deadlock) and
      concurrent start/stop calls from several threads are serialised.
    - Blocking work (thread join, capture release) happens outside ``self.lock``.
    """

    RECONNECT_BACKOFF_START = 0.5
    RECONNECT_BACKOFF_MAX = 5.0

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
        self.lock = threading.RLock()
        self._op_lock = threading.RLock()
        self._stop_event = threading.Event()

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

    @staticmethod
    def _open_capture(source: str, source_type: str) -> Optional[cv2.VideoCapture]:
        """Opens a cv2.VideoCapture for the source; returns None if it cannot be opened."""
        source = str(source)
        try:
            if source_type == "LIVE" and source.isdigit():
                backend = cv2.CAP_DSHOW if hasattr(cv2, 'CAP_DSHOW') else cv2.CAP_ANY
                cap = cv2.VideoCapture(int(source), backend)
            else:
                cap = cv2.VideoCapture(source)
        except Exception as e:
            logger.error(f"VideoCapture open error for {source}: {e}")
            return None
        if cap is None:
            return None
        if not cap.isOpened():
            try:
                cap.release()
            except Exception:
                pass
            return None
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _set_error(self, message: str) -> Tuple[bool, str]:
        with self.lock:
            self.connection_status = "ERROR"
            self.status_message = message
            self.is_running = False
        logger.error(message)
        return False, message

    def start(self, source: str = "0", source_type: str = "LIVE") -> Tuple[bool, str]:
        """
        Starts the continuous frame capture thread.
        source: '0', '1', 'rtsp://...', 'http://...', or file path.
        source_type: 'LIVE' or 'VIDEO'.
        Safe to call repeatedly: a running stream is stopped first (outside the state lock).
        """
        source = str(source)
        with self._op_lock:
            # Stop any previous stream first -- no state lock held here.
            if self.is_running or self.cap is not None or (self.capture_thread and self.capture_thread.is_alive()):
                self.stop()

            if source_type not in ("LIVE", "VIDEO"):
                return self._set_error("Invalid source type specified.")

            with self.lock:
                self.connection_status = "CONNECTING"
                self.status_message = f"Connecting to {source}..."
                self.source_type = source_type
                self.source_target = source
                self.reconnect_attempts = 0

            try:
                cap = self._open_capture(source, source_type)
                if cap is None:
                    return self._set_error(f"Unable to access camera or stream ({source}).")

                ret, test_frame = cap.read()
                if not ret or test_frame is None:
                    cap.release()
                    return self._set_error("Unable to read initial frame from camera.")

                if source_type == "VIDEO":
                    # Rewind so the test read does not skip the first frame.
                    try:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    except Exception:
                        pass

                h, w = test_frame.shape[:2]
                stop_event = threading.Event()
                with self.lock:
                    self.cap = cap
                    self._stop_event = stop_event
                    self.raw_frame_shape = (w, h)
                    self.is_running = True
                    self.is_paused = False
                    self.connection_status = "CONNECTED"
                    self.status_message = f"Connected ({w}x{h})"
                    self.frame_count = 0
                    self.camera_fps = 0.0
                    self.fps_start_time = time.time()
                    self.last_frame_time = time.time()
                    self._drain_queue()

                self.capture_thread = threading.Thread(
                    target=self._capture_worker,
                    args=(stop_event, cap, source, source_type),
                    name="CameraCaptureWorker",
                    daemon=True
                )
                self.capture_thread.start()
                logger.info(f"Camera successfully started on source: {source}")
                return True, "Connected successfully"

            except Exception as e:
                logger.error(f"Error starting camera: {e}")
                return self._set_error(f"Camera initialization failed: {str(e)}")

    def _drain_queue(self):
        while True:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

    def _capture_worker(self, stop_event: threading.Event, cap: cv2.VideoCapture,
                        source: str, source_type: str):
        """Dedicated background thread reading frames at hardware rate (with reconnect)."""
        fps_counter = 0
        fps_timer = time.time()

        video_fps = 30.0
        if source_type == "VIDEO":
            try:
                v_fps = cap.get(cv2.CAP_PROP_FPS)
                if v_fps and v_fps > 0:
                    video_fps = v_fps
            except Exception:
                pass
        frame_interval = 1.0 / max(1.0, video_fps)
        failed_rewind = False

        while not stop_event.is_set():
            if self.is_paused:
                stop_event.wait(0.05)
                continue

            start_t = time.time()

            try:
                ret, frame = cap.read() if cap is not None and cap.isOpened() else (False, None)
            except Exception as e:
                logger.warning(f"Camera read error: {e}")
                ret, frame = False, None

            if not ret or frame is None:
                if source_type == "VIDEO" and not failed_rewind:
                    logger.info("Video reached end of file. Rewinding...")
                    try:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    except Exception:
                        pass
                    failed_rewind = True
                    stop_event.wait(0.05)
                    continue

                # Real reconnect with exponential backoff.
                cap = self._reconnect(stop_event, cap, source, source_type)
                failed_rewind = False
                if cap is None:  # stop requested
                    break
                continue

            failed_rewind = False
            now = time.time()
            with self.lock:
                self.capture_latency_ms = (now - start_t) * 1000.0
                self.last_frame_time = now
                self.frame_count += 1
                self.reconnect_attempts = 0
                if self.connection_status != "CONNECTED":
                    self.connection_status = "CONNECTED"

            fps_counter += 1
            if now - fps_timer >= 1.0:
                self.camera_fps = round(fps_counter / (now - fps_timer), 1)
                fps_counter = 0
                fps_timer = now

            # Bounded queue: drop oldest frame if full to prevent lag
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self.frame_queue.put_nowait((frame, now))
            except queue.Full:
                pass

            if source_type == "VIDEO":
                sleep_t = frame_interval - (time.time() - start_t)
                if sleep_t > 0:
                    stop_event.wait(sleep_t)

    def _reconnect(self, stop_event: threading.Event, old_cap, source: str, source_type: str):
        """Releases the dead capture and reopens it with backoff. Returns the new cap,
        or None if stop was requested."""
        with self.lock:
            self.connection_status = "DISCONNECTED"
            self.status_message = "Camera disconnected. Reconnecting..."
        logger.warning("Camera frame read failed. Attempting reconnect...")
        try:
            if old_cap is not None:
                old_cap.release()
        except Exception:
            pass

        backoff = self.RECONNECT_BACKOFF_START
        while not stop_event.is_set():
            with self.lock:
                self.reconnect_attempts += 1
                self.status_message = f"Reconnecting (attempt {self.reconnect_attempts})..."
            new_cap = self._open_capture(source, source_type)
            if new_cap is not None:
                if stop_event.is_set():
                    new_cap.release()
                    return None
                ok, probe_frame = False, None
                try:
                    ok, probe_frame = new_cap.read()
                except Exception:
                    ok, probe_frame = False, None
                if ok and probe_frame is not None:
                    if source_type == "VIDEO":
                        try:
                            new_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        except Exception:
                            pass
                    else:
                        if self.frame_queue.full():
                            try:
                                self.frame_queue.get_nowait()
                            except queue.Empty:
                                pass
                        try:
                            self.frame_queue.put_nowait((probe_frame, time.time()))
                        except queue.Full:
                            pass
                    with self.lock:
                        self.cap = new_cap
                        self.connection_status = "CONNECTED"
                        self.status_message = "Reconnected"
                    logger.info("Camera reconnected.")
                    return new_cap
                try:
                    new_cap.release()
                except Exception:
                    pass
            stop_event.wait(backoff)
            backoff = min(self.RECONNECT_BACKOFF_MAX, backoff * 2.0)
        return None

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
        with self._op_lock:
            with self.lock:
                self.is_running = False
                self.is_paused = False
                self.connection_status = "STOPPED"
                self.status_message = "Camera stopped."
                stop_event = self._stop_event
                thread = self.capture_thread
            stop_event.set()

            # Join outside the state lock.
            if thread and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=3.0)

            with self.lock:
                cap = self.cap
                self.cap = None
                self.capture_thread = None
                self._drain_queue()
                self.camera_fps = 0.0
            if cap is not None:
                try:
                    cap.release()
                except Exception as e:
                    logger.warning(f"Error releasing camera: {e}")

        logger.info("Camera successfully stopped and released.")

    def get_status(self) -> Dict:
        """Returns snapshot of current camera status."""
        with self.lock:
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
