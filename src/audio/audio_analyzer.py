from typing import Dict
from core.audio_utils import AdaptiveAudioTracker, compute_rms
from src.audio.sound_features import extract_rms_energy, extract_decibel_level, extract_librosa_features


class AudioAnalyzer:
    """
    Acoustic & sound-intensity analyzer for CrowdNex.
    Monitors acoustic energy levels with adaptive rolling noise baseline and
    overflow-safe PCM normalization to detect sudden sound spikes.
    """

    def __init__(self, baseline_audio_level: float = 0.40, spike_threshold: float = 0.35):
        self.baseline = baseline_audio_level
        self.spike_threshold = spike_threshold
        self._tracker = AdaptiveAudioTracker(
            initial_baseline_level=baseline_audio_level,
            spike_threshold=spike_threshold,
            level_gain=5.0,
        )

    def analyze_buffer(self, raw_audio_data) -> Dict:
        """Analyzes a chunk of raw audio array (supports float32/float64 and int16/int32 PCM)."""
        res = self._tracker.update(raw_audio_data, audio_available=True)
        rms = res["rms"]
        db = extract_decibel_level(rms)
        current_level = res["current_level"]
        baseline_lvl = res["baseline_level"]
        audio_change = res["level_change"]
        change_pct = (audio_change / baseline_lvl * 100.0) if baseline_lvl > 0 else 0.0
        is_spike = res["is_spike"]

        return {
            "rms": rms,
            "current_audio_level": current_level,
            "baseline_audio_level": baseline_lvl,
            "audio_change": audio_change,
            "change_percentage": change_pct,
            "decibels": db,
            "is_spike": is_spike,
            "audio_score": res["audio_score"],
            "audio_available": True,
            "status": "SUDDEN ACOUSTIC CHANGE" if is_spike else "NORMAL",
        }

    def analyze_file(self, audio_file_path: str) -> Dict:
        """Analyzes an uploaded audio file."""
        features = extract_librosa_features(audio_file_path)
        rms = features.get("rms", 0.0)
        res = self._tracker.update_from_rms(rms, audio_available=True)
        current_level = res["current_level"]
        baseline_lvl = res["baseline_level"]
        audio_change = res["level_change"]
        change_pct = (audio_change / baseline_lvl * 100.0) if baseline_lvl > 0 else 0.0
        is_spike = res["is_spike"]

        return {
            "rms": rms,
            "current_audio_level": current_level,
            "baseline_audio_level": baseline_lvl,
            "audio_change": audio_change,
            "change_percentage": change_pct,
            "decibels": features.get("decibels", 0.0),
            "spectral_centroid": features.get("spectral_centroid", 0.0),
            "is_spike": is_spike,
            "audio_score": res["audio_score"],
            "audio_available": True,
            "status": "SUDDEN ACOUSTIC CHANGE" if is_spike else "NORMAL",
        }
