from typing import Dict
from src.audio.sound_features import extract_rms_energy, extract_decibel_level, extract_librosa_features

class AudioAnalyzer:
    """
    Acoustic & sound-intensity analyzer for CrowdNex.
    Monitors acoustic energy levels and detects sudden noise/sound intensity spikes.
    """

    def __init__(self, baseline_audio_level: float = 0.40, spike_threshold: float = 0.35):
        self.baseline = baseline_audio_level
        self.spike_threshold = spike_threshold

    def analyze_buffer(self, raw_audio_data) -> Dict:
        """Analyzes a chunk of raw audio array."""
        rms = extract_rms_energy(raw_audio_data)
        db = extract_decibel_level(rms)
        current_level = min(1.0, rms * 5.0)  # Normalized 0-1 scale

        audio_change = current_level - self.baseline
        change_pct = (audio_change / self.baseline * 100.0) if self.baseline > 0 else 0.0

        is_spike = audio_change >= self.spike_threshold

        return {
            "current_audio_level": current_level,
            "baseline_audio_level": self.baseline,
            "audio_change": audio_change,
            "change_percentage": change_pct,
            "decibels": db,
            "is_spike": is_spike,
            "status": "SUDDEN ACOUSTIC CHANGE" if is_spike else "NORMAL"
        }

    def analyze_file(self, audio_file_path: str) -> Dict:
        """Analyzes an uploaded audio file."""
        features = extract_librosa_features(audio_file_path)
        rms = features.get("rms", 0.0)
        current_level = min(1.0, rms * 5.0)

        audio_change = current_level - self.baseline
        change_pct = (audio_change / self.baseline * 100.0) if self.baseline > 0 else 0.0
        is_spike = audio_change >= self.spike_threshold

        return {
            "current_audio_level": current_level,
            "baseline_audio_level": self.baseline,
            "audio_change": audio_change,
            "change_percentage": change_pct,
            "decibels": features.get("decibels", 0.0),
            "spectral_centroid": features.get("spectral_centroid", 0.0),
            "is_spike": is_spike,
            "status": "SUDDEN ACOUSTIC CHANGE" if is_spike else "NORMAL"
        }
