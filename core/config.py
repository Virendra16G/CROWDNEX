"""Shared settings loader/saver for Streamlit and FastAPI.

Canonical settings schema is config/settings.yaml. Risk weights are always
normalised to sum to 1.0; saving preserves every section not being edited
(e.g. `thresholds`)."""
import copy
import os
import threading
from typing import Any, Dict

import yaml

from core.paths import SETTINGS_YAML

DEFAULTS: Dict[str, Any] = {
    "facility": {"name": "College Festival Ground", "type": "Event Ground", "total_guards": 20},
    "video": {"processing_fps": 10, "confidence_threshold": 0.40, "default_source": "demo"},
    "risk": {"safe_threshold": 25, "warning_threshold": 50, "high_risk_threshold": 75, "critical_threshold": 100},
    "weights": {"density": 0.30, "density_change": 0.20, "movement": 0.20, "counterflow": 0.20, "audio": 0.10},
    "thresholds": {
        "density_safe": 0.50, "density_warning": 0.70, "density_high": 0.90,
        "counterflow_ratio": 0.25, "abnormal_movement_speed": 15.0, "audio_spike_threshold": 0.35,
    },
    "recovery": {"threshold": 25, "verification_seconds": 30},
    "guard": {"minimum_per_zone": 1, "priority_weight": 1.5},
    "demo": {"default_speed": 1.0},
}

_lock = threading.RLock()


def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """Return weights scaled to sum to exactly 1.0 (negatives clamped to 0).
    Falls back to defaults if everything is zero."""
    clean = {k: max(0.0, float(v)) for k, v in weights.items()}
    total = sum(clean.values())
    if total <= 0:
        clean = dict(DEFAULTS["weights"])
        total = sum(clean.values())
    return {k: v / total for k, v in clean.items()}


def _deep_merge(base: Dict, override: Dict) -> Dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_settings(path: str = SETTINGS_YAML) -> Dict[str, Any]:
    """Load settings.yaml merged over defaults; weights normalised."""
    with _lock:
        data: Dict[str, Any] = {}
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            except Exception:
                data = {}
        cfg = _deep_merge(DEFAULTS, data)
        cfg["weights"] = normalize_weights(cfg["weights"])
        return cfg


def save_settings(updates: Dict[str, Any], path: str = SETTINGS_YAML) -> Dict[str, Any]:
    """Merge `updates` into the existing file (preserving untouched sections
    such as `thresholds`), normalise weights, write atomically."""
    with _lock:
        cfg = _deep_merge(load_settings(path), updates or {})
        cfg["weights"] = normalize_weights(cfg["weights"])
        tmp = path + ".tmp"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        os.replace(tmp, path)
        return cfg
