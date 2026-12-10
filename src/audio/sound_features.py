import numpy as np
from core.audio_utils import compute_rms, rms_to_decibels
from src.utils.logger import logger


def extract_rms_energy(audio_data: np.ndarray) -> float:
    """Calculates overflow-safe Root-Mean-Square (RMS) energy of an audio buffer."""
    return compute_rms(audio_data)


def extract_decibel_level(rms: float) -> float:
    """Converts RMS energy value to dB scale relative to 1.0 peak."""
    return rms_to_decibels(rms, ref_offset_db=100.0)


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
            "spectral_bandwidth": bandwidth,
        }
    except Exception as e:
        logger.warning(f"Librosa audio feature extraction error: {e}")
        return {
            "rms": 0.0,
            "decibels": 0.0,
            "spectral_centroid": 0.0,
            "spectral_bandwidth": 0.0,
        }
