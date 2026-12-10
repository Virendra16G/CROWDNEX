import threading
from typing import Any, Dict, Optional

from core.audio_utils import AdaptiveAudioTracker
from src.utils.logger import logger


class RealtimeAudioAnalyzer:
    """
    Continuous Real-Time Acoustic Analyzer.
    - Captures microphone input via sounddevice if available.
    - Uses overflow-safe float64 PCM normalization and adaptive rolling noise baseline.
    - Resets spike state cleanly on stop().
    - If microphone hardware is missing or disabled, strictly reports 'AUDIO: UNAVAILABLE'.
    """

    def __init__(self, spike_threshold: float = 0.35, baseline_level: float = 0.25):
        self.spike_threshold = float(spike_threshold)
        self.baseline = float(baseline_level)
        self.is_available = False
        self.is_running = False
        self.stream = None
        self.audio_thread = None
        self.lock = threading.RLock()

        self._tracker = AdaptiveAudioTracker(
            initial_baseline_level=self.baseline,
            spike_threshold=self.spike_threshold,
            level_gain=4.0,
        )

        self.current_rms: float = 0.0
        self.current_db: float = 0.0
        self.audio_level_pct: float = 0.0
        self.audio_score: float = 0.0
        self.is_spike: bool = False
        self.status_text: str = "AUDIO: UNAVAILABLE"

        self._check_hardware()

    def _check_hardware(self):
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            input_devs = [d for d in devices if d.get("max_input_channels", 0) > 0]
            if input_devs:
                self.is_available = True
                self.status_text = "Microphone Ready"
                logger.info("Microphone hardware detected.")
            else:
                self.is_available = False
                self.status_text = "AUDIO: UNAVAILABLE (No Input Device)"
        except Exception as e:
            self.is_available = False
            self.status_text = "AUDIO: UNAVAILABLE"
            logger.info(f"Microphone unavailable: {e}")

    def process_chunk(self, indata: Any) -> Dict[str, Any]:
        """Processes a single PCM audio buffer (thread-safe, testable without hardware)."""
        res = self._tracker.update(indata, audio_available=True)
        with self.lock:
            self.current_rms = float(res["rms"])
            self.current_db = float(res["decibels"])
            self.audio_level_pct = round(min(100.0, float(res["current_level"]) * 100.0), 1)
            self.audio_score = float(res["audio_score"])
            self.is_spike = bool(res["is_spike"])
            self.baseline = float(res["baseline_level"])
            self.status_text = "SUDDEN SOUND SPIKE" if self.is_spike else "NORMAL"
        return res

    def start(self):
        if not self.is_available:
            with self.lock:
                self.status_text = "AUDIO: UNAVAILABLE"
            return

        with self.lock:
            if self.is_running:
                return
            self._tracker.reset()
            self.current_rms = 0.0
            self.current_db = 0.0
            self.audio_level_pct = 0.0
            self.audio_score = 0.0
            self.is_spike = False
            self.is_running = True

        try:
            import sounddevice as sd

            def audio_callback(indata, frames, time_info, status):
                if not self.is_running:
                    return
                self.process_chunk(indata)

            self.stream = sd.InputStream(
                channels=1,
                samplerate=16000,
                callback=audio_callback,
                blocksize=2048,
            )
            self.stream.start()
            logger.info("Microphone stream started.")
        except Exception as e:
            with self.lock:
                self.is_running = False
                self.is_available = False
                self.status_text = f"AUDIO: UNAVAILABLE ({e})"
            logger.warning(f"Failed to start audio stream: {e}")

    def stop(self):
        with self.lock:
            self.is_running = False
            stream = self.stream
            self.stream = None
            # Reset live telemetry & spike flags cleanly on stop
            self.current_rms = 0.0
            self.current_db = 0.0
            self.audio_level_pct = 0.0
            self.audio_score = 0.0
            self.is_spike = False
            self._tracker.reset()
            self.status_text = "STOPPED" if self.is_available else "AUDIO: UNAVAILABLE"

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def get_metrics(self) -> Dict:
        with self.lock:
            if not self.is_available:
                return {
                    "available": False,
                    "audio_available": False,
                    "audio_level": 0.0,
                    "audio_level_pct": 0.0,
                    "decibels": 0.0,
                    "is_spike": False,
                    "score": 0.0,
                    "audio_score": 0.0,
                    "baseline_level": round(self.baseline, 4),
                    "status": "AUDIO: UNAVAILABLE",
                }

            score = min(100.0, max(self.audio_score, self.audio_level_pct))
            if self.is_spike:
                score = max(score, 75.0)

            return {
                "available": True,
                "audio_available": True,
                "audio_level": round(self.current_rms, 4),
                "audio_level_pct": self.audio_level_pct,
                "decibels": self.current_db,
                "is_spike": self.is_spike,
                "score": round(score, 1),
                "audio_score": round(score, 1),
                "baseline_level": round(self.baseline, 4),
                "status": self.status_text,
            }
