import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

# Exact 4-tier density classification palette (Green -> Yellow -> Orange -> Red)
DENSITY_TIERS = {
    "LOW": {
        "level": "LOW",
        "label": "Low Density",
        "color_name": "Green",
        "hex": "#10B981",
        "rgb": (16, 185, 129),
        "bgr": (129, 185, 16),
    },
    "MODERATE": {
        "level": "MODERATE",
        "label": "Moderate Density",
        "color_name": "Yellow",
        "hex": "#FACC15",
        "rgb": (250, 204, 21),
        "bgr": (21, 204, 250),
    },
    "HIGH": {
        "level": "HIGH",
        "label": "High Density",
        "color_name": "Orange",
        "hex": "#F97316",
        "rgb": (249, 115, 22),
        "bgr": (22, 115, 249),
    },
    "CRITICAL": {
        "level": "CRITICAL",
        "label": "Critical Density",
        "color_name": "Red",
        "hex": "#EF4444",
        "rgb": (239, 68, 68),
        "bgr": (68, 68, 239),
    },
}


def classify_density_tier(
    utilization_pct: float,
    density_score: Optional[float] = None,
) -> Dict[str, Any]:
    """Maps zone utilization / density score to Green (Low), Yellow (Moderate), Orange (High), Red (Critical)."""
    util = max(0.0, float(utilization_pct or 0.0))
    dscore = max(0.0, float(density_score if density_score is not None else util))
    eff = max(util, dscore)

    if eff >= 85.0:
        return dict(DENSITY_TIERS["CRITICAL"])
    if eff >= 60.0:
        return dict(DENSITY_TIERS["HIGH"])
    if eff >= 35.0:
        return dict(DENSITY_TIERS["MODERATE"])
    return dict(DENSITY_TIERS["LOW"])


def _extract_xy_zone(track: Any) -> Tuple[float, float, Optional[str]]:
    if isinstance(track, dict):
        pos = track.get("current_position") or track.get("position")
        if pos is not None and len(pos) >= 2:
            return float(pos[0]), float(pos[1]), track.get("zone_id")
        return float(track.get("x", 0.0)), float(track.get("y", 0.0)), track.get("zone_id")
    pos = getattr(track, "current_position", None)
    if pos is not None and len(pos) >= 2:
        return float(pos[0]), float(pos[1]), getattr(track, "zone_id", None)
    return 0.0, 0.0, getattr(track, "zone_id", None)


def _zone_bounds(z: Any) -> Tuple[str, str, float, float, float, float, int]:
    if isinstance(z, dict):
        return (
            str(z.get("zone_id") or z.get("id") or "ZONE"),
            str(z.get("zone_name") or z.get("name") or z.get("id") or "Zone"),
            float(z.get("x1", 0.0)),
            float(z.get("y1", 0.0)),
            float(z.get("x2", 640.0)),
            float(z.get("y2", 480.0)),
            int(z.get("capacity", 100) or 100),
        )
    return (
        str(getattr(z, "id", "ZONE")),
        str(getattr(z, "name", "Zone")),
        float(getattr(z, "x1", 0.0)),
        float(getattr(z, "y1", 0.0)),
        float(getattr(z, "x2", 640.0)),
        float(getattr(z, "y2", 480.0)),
        int(getattr(z, "capacity", 100) or 100),
    )


def build_heatmap_payload(
    tracks: Sequence[Any],
    zones: Sequence[Any],
    zone_evals: Optional[Dict[str, Dict[str, Any]]] = None,
    frame_w: int = 640,
    frame_h: int = 480,
    grid_cols: int = 32,
    grid_rows: int = 24,
) -> Dict[str, Any]:
    """
    Computes a lightweight, real-time 2D crowd concentration grid and zone density tier map
    for streaming over WebSocket/REST without altering any existing telemetry fields.
    """
    fw = max(64, int(frame_w or 640))
    fh = max(64, int(frame_h or 480))
    cols = max(8, int(grid_cols))
    rows = max(8, int(grid_rows))
    zmap = zone_evals or {}

    grid = np.zeros((rows, cols), dtype=np.float32)

    # 1. Zone summaries & baseline concentration field
    zone_items: List[Dict[str, Any]] = []
    for z in zones or []:
        zid, zname, x1, y1, x2, y2, cap = _zone_bounds(z)
        ze = zmap.get(zid, {})
        util = float(ze.get("utilization", 0.0) or 0.0)
        dscore = float(ze.get("density_score", util) or 0.0)
        pcnt = int(ze.get("people_count", 0) or 0)
        tier = classify_density_tier(util, dscore)

        # Zone spatial bounds mapped onto heatmap grid
        c1 = max(0, min(cols - 1, int((min(x1, x2) / fw) * cols)))
        c2 = max(c1 + 1, min(cols, int(math.ceil((max(x1, x2) / fw) * cols))))
        r1 = max(0, min(rows - 1, int((min(y1, y2) / fh) * rows)))
        r2 = max(r1 + 1, min(rows, int(math.ceil((max(y1, y2) / fh) * rows))))

        # Subtle zone ambient contribution (capped at utilization scale) so dense zones always tint accurately
        if pcnt > 0 or util > 0.0:
            zone_floor = min(0.95, max(0.08, max(util, dscore) / 100.0))
            grid[r1:r2, c1:c2] = np.maximum(grid[r1:r2, c1:c2], zone_floor * 0.72)

        zone_items.append({
            "zone_id": zid,
            "zone_name": zname,
            "x1": round(x1, 1),
            "y1": round(y1, 1),
            "x2": round(x2, 1),
            "y2": round(y2, 1),
            "people_count": pcnt,
            "capacity": cap,
            "utilization": round(util, 1),
            "density_level": tier["level"],
            "color_name": tier["color_name"],
            "color_hex": tier["hex"],
        })

    # 2. Person-level spatial Gaussian hotspot accumulation
    points: List[Dict[str, Any]] = []
    yy, xx = np.mgrid[0:rows, 0:cols]
    sigma2 = 2.4 * 2.4  # ~2.4 cells radius

    for t in tracks or []:
        px, py, zid = _extract_xy_zone(t)
        nx = max(0.0, min(1.0, px / fw))
        ny = max(0.0, min(1.0, py / fh))
        gx = nx * (cols - 1)
        gy = ny * (rows - 1)

        ze = zmap.get(zid, {}) if zid else {}
        util = float(ze.get("utilization", 20.0) or 20.0)
        # Weight by zone density pressure (0.35 base .. 1.0 critical) so dense clusters heat to Orange/Red
        weight = min(1.0, max(0.32, 0.30 + (util / 110.0)))

        dist2 = (xx - gx) ** 2 + (yy - gy) ** 2
        kernel = weight * np.exp(-dist2 / (2.0 * sigma2))
        grid += kernel * 0.45

        tier = classify_density_tier(util)
        points.append({
            "x": round(px, 1),
            "y": round(py, 1),
            "nx": round(nx, 4),
            "ny": round(ny, 4),
            "intensity": round(weight, 2),
            "zone_id": zid,
            "color_hex": tier["hex"],
        })

    grid = np.clip(grid, 0.0, 1.0)
    return {
        "frame_width": fw,
        "frame_height": fh,
        "grid_cols": cols,
        "grid_rows": rows,
        "grid": [[round(float(v), 3) for v in row] for row in grid],
        "points": points,
        "zones": zone_items,
        "legend": [
            {"level": "LOW", "color": "Green", "hex": "#10B981", "label": "Low density (<35%)"},
            {"level": "MODERATE", "color": "Yellow", "hex": "#FACC15", "label": "Moderate density (35-59%)"},
            {"level": "HIGH", "color": "Orange", "hex": "#F97316", "label": "High density (60-84%)"},
            {"level": "CRITICAL", "color": "Red", "hex": "#EF4444", "label": "Critical density (>=85%)"},
        ],
    }


def _colorize_density_norm(norm_map: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Maps a 0..1 scalar field to BGR colors following:
    0.05..0.35 -> Green, 0.35..0.60 -> Yellow, 0.60..0.85 -> Orange, 0.85..1.0 -> Red.
    Returns (bgr_image, alpha_mask).
    """
    h, w = norm_map.shape
    bgr = np.zeros((h, w, 3), dtype=np.float32)

    stops = [
        (0.00, np.array([129.0, 185.0, 16.0])),   # Green
        (0.35, np.array([129.0, 185.0, 16.0])),   # Green
        (0.55, np.array([21.0, 204.0, 250.0])),   # Yellow
        (0.78, np.array([22.0, 115.0, 249.0])),   # Orange
        (1.00, np.array([68.0, 68.0, 239.0])),    # Red
    ]

    v = np.clip(norm_map, 0.0, 1.0)
    for idx in range(len(stops) - 1):
        t0, c0 = stops[idx]
        t1, c1 = stops[idx + 1]
        mask = (v >= t0) & (v <= t1 if idx == len(stops) - 2 else v < t1)
        if np.any(mask):
            frac = (v[mask] - t0) / max(1e-6, (t1 - t0))
            bgr[mask] = c0 + frac[:, None] * (c1 - c0)

    alpha = np.clip((v - 0.04) / 0.96, 0.0, 1.0)
    return bgr.astype(np.uint8), alpha


def render_heatmap_frame_overlay(
    frame: np.ndarray,
    tracks: Sequence[Any],
    zones: Sequence[Any] = (),
    zone_evals: Optional[Dict[str, Dict[str, Any]]] = None,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blends a Gaussian crowd density heatmap onto a video frame (Green/Yellow/Orange/Red)."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return frame
    h, w = frame.shape[:2]
    payload = build_heatmap_payload(
        tracks=tracks,
        zones=zones,
        zone_evals=zone_evals,
        frame_w=w,
        frame_h=h,
        grid_cols=40,
        grid_rows=30,
    )
    small_grid = np.array(payload["grid"], dtype=np.float32)
    smooth = cv2.resize(small_grid, (w, h), interpolation=cv2.INTER_CUBIC)
    smooth = np.clip(smooth, 0.0, 1.0)

    heat_bgr, mask = _colorize_density_norm(smooth)
    blend_alpha = (mask * float(alpha))[:, :, None]
    out = (frame.astype(np.float32) * (1.0 - blend_alpha) + heat_bgr.astype(np.float32) * blend_alpha)
    return np.clip(out, 0, 255).astype(np.uint8)
