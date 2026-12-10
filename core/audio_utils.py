"""Shared PCM audio normalization, adaptive noise baseline, spike detection, and video audio extraction."""
from collections import deque
import math
import os
import subprocess
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple
import wave

import numpy as np


def normalize_pcm_array(audio_data: Any) -> np.ndarray:
    """
    Converts raw audio samples into normalized float64 in [-1.0, 1.0].
    Integer PCM arrays (e.g. int16, int32, uint8) are cast to float64 and scaled
    by their integer range BEFORE squaring so int16 never overflows to negative/NaN.
    """
    if audio_data is None:
        return np.empty((0,), dtype=np.float64)

    arr = np.asarray(audio_data)
    if arr.size == 0:
        return np.empty((0,), dtype=np.float64)

    if np.issubdtype(arr.dtype, np.signedinteger):
        info = np.iinfo(arr.dtype)
        # Use float(info.max) or 32768.0 full-scale magnitude so -32768 maps to -1.0
        scale = float(max(abs(info.min), info.max))
        arr_f = arr.astype(np.float64) / max(1.0, scale)
    elif np.issubdtype(arr.dtype, np.unsignedinteger):
        info = np.iinfo(arr.dtype)
        mid = (float(info.max) + 1.0) / 2.0
        arr_f = (arr.astype(np.float64) - mid) / max(1.0, mid)
    else:
        arr_f = arr.astype(np.float64)
        arr_f = np.nan_to_num(arr_f, nan=0.0, posinf=1.0, neginf=-1.0)

    return arr_f


def compute_rms(audio_data: Any) -> float:
    """Computes overflow-safe Root-Mean-Square (RMS) energy in [0.0, 1.0+]."""
    arr_f = normalize_pcm_array(audio_data)
    if arr_f.size == 0:
        return 0.0
    mean_sq = float(np.mean(np.square(arr_f)))
    if not math.isfinite(mean_sq) or mean_sq <= 0.0:
        return 0.0
    rms = math.sqrt(mean_sq)
    return float(rms) if math.isfinite(rms) else 0.0


def rms_to_decibels(rms: float, ref_offset_db: float = 100.0) -> float:
    """Converts normalized RMS energy to a shifted non-negative dB scale."""
    if not math.isfinite(rms) or rms <= 1e-9:
        return 0.0
    db = 20.0 * math.log10(rms) + float(ref_offset_db)
    return max(0.0, float(db))


class AdaptiveAudioTracker:
    """
    Adaptive rolling noise baseline & sudden acoustic spike detector.
    Maintains a rolling deque of non-spike RMS samples combined with an EMA
    baseline so ambient noise drift does not cause false positives, while sudden
    screams/impacts trigger `is_spike = True` and elevated `audio_score` (0-100).
    """

    def __init__(
        self,
        initial_baseline_level: float = 0.25,
        spike_threshold: float = 0.35,
        level_gain: float = 4.0,
        window_size: int = 40,
        ema_alpha: float = 0.25,
        spike_ratio_threshold: float = 3.0,
        min_spike_rms: float = 0.08,
    ):
        self.initial_baseline_level = max(0.01, float(initial_baseline_level))
        self.spike_threshold = max(0.05, float(spike_threshold))
        self.level_gain = max(0.5, float(level_gain))
        self.window_size = max(5, int(window_size))
        self.ema_alpha = max(0.01, min(1.0, float(ema_alpha)))
        self.spike_ratio_threshold = max(1.5, float(spike_ratio_threshold))
        self.min_spike_rms = max(0.01, float(min_spike_rms))

        self._non_spike_rms: Deque[float] = deque(maxlen=self.window_size)
        self._ema_rms: Optional[float] = None

    def reset(self) -> None:
        self._non_spike_rms.clear()
        self._ema_rms = None

    @property
    def baseline_rms(self) -> float:
        if not self._non_spike_rms:
            return self.initial_baseline_level / self.level_gain
        med = float(np.median(self._non_spike_rms))
        if self._ema_rms is None:
            return med
        return 0.6 * med + 0.4 * self._ema_rms

    @property
    def baseline_level(self) -> float:
        return min(1.0, self.baseline_rms * self.level_gain)

    def update(self, audio_data: Any, audio_available: bool = True) -> Dict[str, Any]:
        if not audio_available or audio_data is None:
            return {
                "audio_available": False,
                "rms": 0.0,
                "decibels": 0.0,
                "current_level": 0.0,
                "baseline_level": round(self.baseline_level, 4),
                "baseline_rms": round(self.baseline_rms, 5),
                "level_change": 0.0,
                "is_spike": False,
                "audio_score": 0.0,
            }

        rms = compute_rms(audio_data)
        return self.update_from_rms(rms, audio_available=True)

    def update_from_rms(self, rms: float, audio_available: bool = True) -> Dict[str, Any]:
        if not audio_available or not math.isfinite(rms):
            return {
                "audio_available": False,
                "rms": 0.0,
                "decibels": 0.0,
                "current_level": 0.0,
                "baseline_level": round(self.baseline_level, 4),
                "baseline_rms": round(self.baseline_rms, 5),
                "level_change": 0.0,
                "is_spike": False,
                "audio_score": 0.0,
            }

        rms = max(0.0, float(rms))
        base_rms = self.baseline_rms
        base_lvl = min(1.0, base_rms * self.level_gain)
        curr_lvl = min(1.0, rms * self.level_gain)
        lvl_delta = curr_lvl - base_lvl
        rms_delta = rms - base_rms
        rms_ratio = rms / max(1e-5, base_rms)

        has_history = len(self._non_spike_rms) >= 3
        is_spike = bool(
            (lvl_delta >= self.spike_threshold)
            or (
                has_history
                and rms >= self.min_spike_rms
                and rms_ratio >= self.spike_ratio_threshold
                and rms_delta >= 0.05
            )
        )

        # Update rolling baseline ONLY on non-spike samples so spikes don't poison baseline
        if not is_spike:
            self._non_spike_rms.append(rms)
            if self._ema_rms is None:
                self._ema_rms = rms
            else:
                self._ema_rms = self.ema_alpha * rms + (1.0 - self.ema_alpha) * self._ema_rms

        db = rms_to_decibels(rms, ref_offset_db=95.0)
        if is_spike:
            excess = max(lvl_delta, min(1.0, (rms_ratio - 1.0) / 6.0))
            score = max(75.0, min(100.0, 75.0 + excess * 30.0))
        else:
            score = min(74.0, max(0.0, curr_lvl * 55.0 + max(0.0, lvl_delta) * 40.0))

        return {
            "audio_available": True,
            "rms": round(rms, 6),
            "decibels": round(db, 1),
            "current_level": round(curr_lvl, 4),
            "baseline_level": round(base_lvl, 4),
            "baseline_rms": round(base_rms, 6),
            "level_change": round(lvl_delta, 4),
            "is_spike": is_spike,
            "audio_score": round(score, 1),
        }


def _decode_audio_samples(file_path: str, target_sr: int = 16000) -> Optional[Tuple[np.ndarray, int]]:
    """
    Attempts to decode mono audio samples from an audio or video container.
    Tries soundfile, stdlib wave, and bundled ffmpeg (via imageio_ffmpeg or PATH).
    Returns (float64_mono_samples, sample_rate) or None if no audio track exists.
    """
    if not file_path or not os.path.exists(file_path):
        return None

    ext = os.path.splitext(file_path)[1].lower()

    # 1. Direct audio containers via soundfile
    if ext in {".wav", ".flac", ".ogg"}:
        try:
            import soundfile as sf
            data, sr = sf.read(file_path, always_2d=False)
            arr = normalize_pcm_array(data)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=1)
            if arr.size > 0:
                return arr, int(sr)
        except Exception:
            pass

    # 2. Stdlib wave fallback for PCM .wav
    if ext == ".wav":
        try:
            with wave.open(file_path, "rb") as wf:
                sr = wf.getframerate()
                n_ch = max(1, wf.getnchannels())
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
                dtype_map = {1: np.uint8, 2: np.int16, 4: np.int32}
                if sw in dtype_map and len(raw) >= sw:
                    arr = normalize_pcm_array(np.frombuffer(raw, dtype=dtype_map[sw]))
                    if n_ch > 1:
                        arr = arr.reshape(-1, n_ch).mean(axis=1)
                    if arr.size > 0:
                        return arr, int(sr)
        except Exception:
            pass

    # 3. Video / general container extraction via ffmpeg (imageio_ffmpeg or system PATH)
    ffmpeg_exe: Optional[str] = None
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_exe = "ffmpeg"

    if ffmpeg_exe:
        try:
            cmd = [
                ffmpeg_exe,
                "-nostdin",
                "-v",
                "error",
                "-i",
                file_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(target_sr),
                "-f",
                "s16le",
                "-",
            ]
            proc = subprocess.run(cmd, capture_output=True, timeout=6, check=False)
            if proc.returncode == 0 and len(proc.stdout) >= 320:
                pcm = np.frombuffer(proc.stdout, dtype=np.int16)
                arr = normalize_pcm_array(pcm)
                if arr.size > 0:
                    return arr, target_sr
        except Exception:
            pass

    return None


def extract_video_audio_timeline(
    video_path: str,
    sample_timestamps: Sequence[float],
    window_sec: float = 0.5,
) -> Dict[str, Any]:
    """
    Extracts real audio RMS & adaptive spike scores aligned to video sample timestamps.
    If the video has no decodable audio track, returns audio_available=False and
    audio_scores=[None, ...] so downstream risk evaluation re-normalizes active weights.
    """
    decoded = _decode_audio_samples(video_path)
    if decoded is None:
        return {
            "audio_available": False,
            "audio_scores": [None for _ in sample_timestamps],
            "spike_flags": [False for _ in sample_timestamps],
            "peak_audio_score": None,
            "mean_audio_score": None,
            "has_spike": False,
        }

    samples, sr = decoded
    if samples.size == 0 or sr <= 0:
        return {
            "audio_available": False,
            "audio_scores": [None for _ in sample_timestamps],
            "spike_flags": [False for _ in sample_timestamps],
            "peak_audio_score": None,
            "mean_audio_score": None,
            "has_spike": False,
        }

    tracker = AdaptiveAudioTracker()
    half_win = max(int(0.05 * sr), int((window_sec * sr) / 2.0))
    scores: List[Optional[float]] = []
    spikes: List[bool] = []

    for t_sec in sample_timestamps:
        center_idx = int(max(0.0, float(t_sec)) * sr)
        start_idx = max(0, center_idx - half_win)
        end_idx = min(samples.size, center_idx + half_win)
        if end_idx <= start_idx:
            start_idx = max(0, min(samples.size - 1, center_idx))
            end_idx = min(samples.size, start_idx + half_win)
        chunk = samples[start_idx:end_idx]
        res = tracker.update(chunk, audio_available=True)
        scores.append(float(res["audio_score"]))
        spikes.append(bool(res["is_spike"]))

    valid_scores = [s for s in scores if s is not None]
    return {
        "audio_available": True,
        "audio_scores": scores,
        "spike_flags": spikes,
        "peak_audio_score": round(max(valid_scores), 1) if valid_scores else 0.0,
        "mean_audio_score": round(float(np.mean(valid_scores)), 1) if valid_scores else 0.0,
        "has_spike": any(spikes),
    }
