import numpy as np
from src.utils.logger import logger

def extract_rms_energy(audio_data: np.ndarray) -> float:
    """Calculates Root-Mean-Square (RMS) energy of an audio buffer."""
    if audio_data is None or len(audio_data) == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio_data ** 2)))

def extract_decibel_level(rms: float) -> float:
    """Converts RMS energy value to dB scale relative to 1.0 peak."""
    if rms <= 0:
        return 0.0
    db = 20 * np.log10(rms) + 100  # Shifted dB scale (0 to ~100 dB)
    return max(0.0, float(db))

def extract_librosa_features(file_path: str) -> dict:
    """Extracts acoustic features from an audio file using Librosa."""
    try:
        import librosa
        y, sr = librosa.load(file_path, sr=None, duration=30)
        rms = float(np.mean(librosa.feature.rms(y=y)))
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
        return {
            "rms": rms,
            "decibels": extract_decibel_level(rms),
            "spectral_centroid": centroid,
            "spectral_bandwidth": bandwidth
        }
    except Exception as e:
        logger.warning(f"Librosa audio feature extraction error: {e}")
        return {
            "rms": 0.0,
            "decibels": 0.0,
            "spectral_centroid": 0.0,
            "spectral_bandwidth": 0.0
        }
