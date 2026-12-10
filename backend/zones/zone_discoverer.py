import cv2
import math
import base64
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.cluster import KMeans
from backend.detection.yolo_detector import YOLOPersonDetector
from src.utils.logger import logger

class ZoneDiscoverer:
    """
    AI-Powered Dynamic Zone Discovery & Crowd Spatial Distribution Engine.
    - Samples video frames or live camera feed
    - Runs YOLOv8 person detection to count total visible people
    - Performs spatial clustering (K-Means) to identify natural crowd concentrations
    - Synthesizes semantically meaningful zone names based on spatial location (North, South, Central, etc.)
    - Estimates realistic zone capacities proportional to spatial dimensions
    """

    def __init__(self, detector: Optional[YOLOPersonDetector] = None):
        self.detector = detector or YOLOPersonDetector(model_name="yolov8n.pt", confidence=0.35)

    def analyze_source(
        self,
        source: str,
        source_type: str = "VIDEO",
        sample_count: int = 6
    ) -> Dict:
        """
        Reads sample frames from video file or camera, counts people,
        and generates natural crowd zones.
        """
        logger.info(f"Analyzing source for dynamic zone discovery: {source} ({source_type})")
        
        if source_type == "LIVE" and source.isdigit():
            cap = cv2.VideoCapture(int(source))
        else:
            cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            logger.error(f"Cannot open source for analysis: {source}")
            return {
                "success": False,
                "error": f"Unable to open video source: {source}",
                "detected_people": 0,
                "zones": []
            }

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if source_type == "VIDEO" else 30
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

        # Sample frames
        sampled_frames = []
        if total_frames > 1 and source_type == "VIDEO":
            intervals = np.linspace(0, max(1, total_frames - 2), min(sample_count, max(2, total_frames // 10)), dtype=int)
            for idx in intervals:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if ret and frame is not None:
                    sampled_frames.append(frame)
        else:
            for _ in range(sample_count):
                ret, frame = cap.read()
                if ret and frame is not None:
                    sampled_frames.append(frame)

        cap.release()

        if not sampled_frames:
            return {
                "success": False,
                "error": "No frames could be read from the source.",
                "detected_people": 0,
                "zones": []
            }

        # Run person detection across sampled frames
        all_centers = []
        frame_people_counts = []
        best_frame = sampled_frames[0]
        max_people_in_frame = 0

        for frame in sampled_frames:
            dets = self.detector.detect(frame)
            frame_people_counts.append(len(dets))
            if len(dets) > max_people_in_frame:
                max_people_in_frame = len(dets)
                best_frame = frame

            for d in dets:
                all_centers.append([d.center_x, d.center_y])

        # Representative visible people count
        median_people = int(np.median(frame_people_counts)) if frame_people_counts else 0
        detected_people_count = max(max_people_in_frame, median_people)
        logger.info(f"Analysis complete: {detected_people_count} visible people detected across {len(sampled_frames)} frames.")

        # Generate Dynamic Zones from Crowd Distribution
        suggested_zones = self._cluster_and_generate_zones(
            centers=all_centers,
            frame_w=frame_w,
            frame_h=frame_h,
            total_people=detected_people_count,
            num_samples=max(1, len(sampled_frames)),
        )

        # Encode snapshot of best frame with zone overlays as preview
        preview_base64 = self._generate_preview_base64(best_frame, suggested_zones)

        return {
            "success": True,
            "detected_people": detected_people_count,
            "frame_width": frame_w,
            "frame_height": frame_h,
            "zones_count": len(suggested_zones),
            "zones": suggested_zones,
            "preview_image": preview_base64
        }

    def _cluster_and_generate_zones(
        self,
        centers: List[List[float]],
        frame_w: int,
        frame_h: int,
        total_people: int,
        num_samples: int = 1,
    ) -> List[Dict]:
        """
        Dynamically clusters detected person coordinates into non-overlapping natural crowd zones.
        Determines the appropriate number of zones (2 to 5) based on crowd size and spatial spread.
        """
        points = np.array(centers) if centers else np.empty((0, 2))
        n_frames = max(1, int(num_samples))

        # Case 1: If zero or very few people detected (< 6), generate standard natural spatial sectors
        if len(points) < 6:
            # 2 to 3 spatial sectors based on aspect ratio
            return self._generate_spatial_grid_zones(frame_w, frame_h, total_people)

        # Case 2: Natural Crowd Clustering
        # Choose K dynamically between 2 and 5
        if total_people < 15:
            k = 2
        elif total_people < 40:
            k = 3
        elif total_people < 80:
            k = 4
        else:
            k = 5

        # Limit K to unique points count
        k = min(k, len(np.unique(points, axis=0)))
        if k < 2:
            k = 2

        try:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(points)
            centroids = kmeans.cluster_centers_

            raw_boxes: List[Dict] = []
            for i in range(k):
                cluster_pts = points[labels == i]
                if len(cluster_pts) == 0:
                    continue

                min_x = max(0.0, float(np.min(cluster_pts[:, 0]) - 40))
                max_x = min(float(frame_w), float(np.max(cluster_pts[:, 0]) + 40))
                min_y = max(0.0, float(np.min(cluster_pts[:, 1]) - 40))
                max_y = min(float(frame_h), float(np.max(cluster_pts[:, 1]) + 40))

                # Ensure minimum zone footprint
                if max_x - min_x < 120:
                    cx = (min_x + max_x) / 2.0
                    min_x = max(0.0, cx - 70)
                    max_x = min(float(frame_w), cx + 70)
                if max_y - min_y < 120:
                    cy = (min_y + max_y) / 2.0
                    min_y = max(0.0, cy - 70)
                    max_y = min(float(frame_h), cy + 70)

                raw_boxes.append({
                    "cluster_idx": i,
                    "cluster_pts": cluster_pts,
                    "cx": float(centroids[i][0]),
                    "cy": float(centroids[i][1]),
                    "x1": min_x,
                    "y1": min_y,
                    "x2": max_x,
                    "y2": max_y,
                })

            if len(raw_boxes) < 2:
                return self._generate_spatial_grid_zones(frame_w, frame_h, total_people)

            # Resolve all pairwise box overlaps cleanly along the dominant separation axis
            self._resolve_box_overlaps(raw_boxes, float(frame_w), float(frame_h))

            used_names: Dict[str, int] = {}
            zones: List[Dict] = []
            for out_idx, b in enumerate(raw_boxes):
                min_x, min_y, max_x, max_y = b["x1"], b["y1"], b["x2"], b["y2"]
                if max_x - min_x < 10.0 or max_y - min_y < 10.0:
                    continue

                name, exp_dir = self._synthesize_semantic_name(
                    b["cx"], b["cy"], frame_w, frame_h, out_idx, len(raw_boxes)
                )
                base_name = name
                if base_name in used_names:
                    used_names[base_name] += 1
                    suffix = chr(64 + used_names[base_name]) if used_names[base_name] <= 26 else str(used_names[base_name])
                    name = f"{base_name} ({suffix})"
                else:
                    used_names[base_name] = 1

                cluster_pts = b["cluster_pts"]
                zone_area_px = (max_x - min_x) * (max_y - min_y)
                total_frame_area = max(1.0, float(frame_w * frame_h))
                area_ratio = zone_area_px / total_frame_area
                estimated_cap = int(max(25, min(350, round(area_ratio * 400))))

                zones.append({
                    "id": f"ZONE_{out_idx + 1}",
                    "name": name,
                    "capacity": estimated_cap,
                    "area": round(area_ratio * 200.0, 1),
                    "expected_direction": exp_dir,
                    "minimum_guards": 1,
                    "priority": 2 if (len(cluster_pts) / n_frames) < 15 else 3,
                    "polygon": [
                        [round(min_x, 1), round(min_y, 1)],
                        [round(max_x, 1), round(min_y, 1)],
                        [round(max_x, 1), round(max_y, 1)],
                        [round(min_x, 1), round(max_y, 1)]
                    ],
                    "x1": round(min_x, 1),
                    "y1": round(min_y, 1),
                    "x2": round(max_x, 1),
                    "y2": round(max_y, 1),
                    "detected_people": int(round(len(cluster_pts) / float(n_frames))),
                })

            return zones if len(zones) >= 2 else self._generate_spatial_grid_zones(frame_w, frame_h, total_people)

        except Exception as e:
            logger.warning(f"KMeans clustering failed: {e}. Falling back to spatial sectors.")
            return self._generate_spatial_grid_zones(frame_w, frame_h, total_people)

    @staticmethod
    def _resolve_box_overlaps(boxes: List[Dict], frame_w: float, frame_h: float) -> None:
        """Clips overlapping bounding boxes along centroid midpoints so pairwise overlap area is 0."""
        n = len(boxes)
        for _ in range(3):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = boxes[i], boxes[j]
                    ox = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])
                    oy = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
                    if ox <= 0.5 or oy <= 0.5:
                        continue
                    changed = True
                    dx = abs(a["cx"] - b["cx"])
                    dy = abs(a["cy"] - b["cy"])
                    if dx >= dy:
                        mid_x = max(20.0, min(frame_w - 20.0, (a["cx"] + b["cx"]) / 2.0))
                        if a["cx"] <= b["cx"]:
                            a["x2"] = min(a["x2"], mid_x)
                            b["x1"] = max(b["x1"], mid_x)
                        else:
                            b["x2"] = min(b["x2"], mid_x)
                            a["x1"] = max(a["x1"], mid_x)
                    else:
                        mid_y = max(20.0, min(frame_h - 20.0, (a["cy"] + b["cy"]) / 2.0))
                        if a["cy"] <= b["cy"]:
                            a["y2"] = min(a["y2"], mid_y)
                            b["y1"] = max(b["y1"], mid_y)
                        else:
                            b["y2"] = min(b["y2"], mid_y)
                            a["y1"] = max(a["y1"], mid_y)
            if not changed:
                break

    def _synthesize_semantic_name(
        self,
        cx: float,
        cy: float,
        fw: int,
        fh: int,
        idx: int,
        total_clusters: int
    ) -> Tuple[str, str]:
        """
        Synthesizes a meaningful, unique zone name and expected direction
        from cluster centroid coordinates relative to frame geometry.
        """
        rel_x = cx / max(1.0, float(fw))  # 0.0 (left) to 1.0 (right)
        rel_y = cy / max(1.0, float(fh))  # 0.0 (top) to 1.0 (bottom)
        sector_tag = f"S{idx + 1}"

        # Center cluster
        if 0.30 <= rel_x <= 0.70 and 0.25 <= rel_y <= 0.75:
            return f"Central Gathering Atrium ({sector_tag})", "RIGHT"

        # Horizontal classification
        if rel_x < 0.35:
            h_name = "West"
            exp_dir = "RIGHT"
        elif rel_x > 0.65:
            h_name = "East"
            exp_dir = "LEFT"
        else:
            h_name = "Central"
            exp_dir = "UP"

        # Vertical classification
        if rel_y < 0.35:
            v_name = "North Entry"
            exp_dir = "DOWN"
        elif rel_y > 0.65:
            v_name = "South Exit"
            exp_dir = "UP"
        else:
            v_name = "Concourse"

        # Combine meaningfully with unique sector tag
        if v_name in ["North Entry", "South Exit"]:
            base = f"{h_name} {v_name} Corridor" if h_name != "Central" else f"{v_name} Pathway"
        else:
            base = f"{h_name} Walkway Sector"

        return f"{base} ({sector_tag})", exp_dir

    def _generate_spatial_grid_zones(self, fw: int, fh: int, total_people: int) -> List[Dict]:
        """Fallback natural spatial division (e.g. 3 logical corridors)."""
        w3 = fw / 3.0
        return [
            {
                "id": "ZONE_1",
                "name": "West Entrance Corridor",
                "capacity": 60,
                "area": 80.0,
                "expected_direction": "RIGHT",
                "minimum_guards": 1,
                "priority": 2,
                "polygon": [[10, 20], [round(w3 - 10, 1), 20], [round(w3 - 10, 1), fh - 20], [10, fh - 20]],
                "x1": 10, "y1": 20, "x2": round(w3 - 10, 1), "y2": fh - 20,
                "detected_people": total_people // 3
            },
            {
                "id": "ZONE_2",
                "name": "Central Gathering Hall",
                "capacity": 150,
                "area": 140.0,
                "expected_direction": "RIGHT",
                "minimum_guards": 2,
                "priority": 3,
                "polygon": [[round(w3 + 10, 1), 20], [round(2*w3 - 10, 1), 20], [round(2*w3 - 10, 1), fh - 20], [round(w3 + 10, 1), fh - 20]],
                "x1": round(w3 + 10, 1), "y1": 20, "x2": round(2*w3 - 10, 1), "y2": fh - 20,
                "detected_people": total_people // 3
            },
            {
                "id": "ZONE_3",
                "name": "East Exit Pathway",
                "capacity": 75,
                "area": 90.0,
                "expected_direction": "RIGHT",
                "minimum_guards": 1,
                "priority": 2,
                "polygon": [[round(2*w3 + 10, 1), 20], [fw - 10, 20], [fw - 10, fh - 20], [round(2*w3 + 10, 1), fh - 20]],
                "x1": round(2*w3 + 10, 1), "y1": 20, "x2": fw - 10, "y2": fh - 20,
                "detected_people": total_people - (2 * (total_people // 3))
            }
        ]

    def _generate_preview_base64(self, frame: np.ndarray, zones: List[Dict]) -> str:
        """Draws zone boundaries on the snapshot and returns base64 image."""
        try:
            preview = frame.copy()
            colors = [(0, 255, 120), (255, 180, 20), (240, 50, 200), (50, 200, 255), (100, 100, 255)]
            for idx, z in enumerate(zones):
                color = colors[idx % len(colors)]
                pts = np.array(z["polygon"], np.int32).reshape((-1, 1, 2))
                cv2.polylines(preview, [pts], isClosed=True, color=color, thickness=2)
                
                # Header label
                lx = int(z["x1"]) + 10
                ly = int(z["y1"]) + 25
                label = f"{z['name']} (Cap: {z['capacity']})"
                cv2.putText(preview, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            ret, buf = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ret:
                return "data:image/jpeg;base64," + base64.b64encode(buf).decode('utf-8')
        except Exception as e:
            logger.warning(f"Failed to generate preview base64: {e}")
        return ""
