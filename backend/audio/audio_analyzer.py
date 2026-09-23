import math
import time
import threading
from typing import Dict, Optional
import numpy as np
from src.utils.logger import logger

class RealtimeAudioAnalyzer:
    """
    Continuous Real-Time Acoustic Analyzer.
    - Captures microphone input via sounddevice if available.
    - Computes RMS energy, decibels, and short-term sudden spike anomalies.
    - If microphone hardware is missing or disabled, strictly reports 'AUDIO: UNAVAILABLE'.
    - NEVER produces synthetic/fake audio data in live mode.
    """

    def __init__(self, spike_threshold: float = 0.35, baseline_level: float = 0.25):
        self.spike_threshold = spike_threshold
        self.baseline = baseline_level
        self.is_available = False
        self.is_running = False
        self.stream = None
        self.audio_thread = None
        self.lock = threading.Lock()
        
        self.current_rms: float = 0.0
        self.current_db: float = 0.0
        self.audio_level_pct: float = 0.0
        self.is_spike: bool = False
        self.status_text: str = "AUDIO: UNAVAILABLE"
        
        self._check_hardware()

    def _check_hardware(self):
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            input_devs = [d for d in devices if d.get('max_input_channels', 0) > 0]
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

    def start(self):
        if not self.is_available:
            self.status_text = "AUDIO: UNAVAILABLE"
            return

        with self.lock:
            if self.is_running:
                return
            self.is_running = True

        try:
            import sounddevice as sd
            def audio_callback(indata, frames, time_info, status):
                if not self.is_running:
                    return
                # Calculate RMS
                rms = float(np.sqrt(np.mean(indata ** 2)))
                level_pct = min(100.0, rms * 400.0)
                db = max(0.0, 20 * math.log10(max(1e-5, rms)) + 90.0)
                
                spike = (level_pct / 100.0) - self.baseline >= self.spike_threshold

                with self.lock:
                    self.current_rms = rms
                    self.current_db = round(db, 1)
                    self.audio_level_pct = round(level_pct, 1)
                    self.is_spike = spike
                    if spike:
                        self.status_text = "SUDDEN SOUND SPIKE"
                    else:
                        self.status_text = "NORMAL"

            self.stream = sd.InputStream(channels=1, samplerate=16000, callback=audio_callback, blocksize=2048)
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
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def get_metrics(self) -> Dict:
        with self.lock:
            if not self.is_available:
                return {
                    "available": False,
                    "audio_level": 0.0,
                    "audio_level_pct": 0.0,
                    "decibels": 0.0,
                    "is_spike": False,
                    "score": 0.0,
                    "status": "AUDIO: UNAVAILABLE"
                }

            score = min(100.0, self.audio_level_pct)
            if self.is_spike:
                score = max(score, 75.0)

            return {
                "available": True,
                "audio_level": round(self.current_rms, 3),
                "audio_level_pct": self.audio_level_pct,
                "decibels": self.current_db,
                "is_spike": self.is_spike,
                "score": round(score, 1),
                "status": self.status_text
            }
