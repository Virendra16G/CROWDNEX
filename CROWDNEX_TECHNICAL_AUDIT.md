# CROWDNEX — Complete Technical Audit Report

**Audit Date:** 2026-12-09  
**Scope:** Full-codebase read-only architectural, AI/ML, backend, database, security, and testing audit (`src/`, `backend/`, `core/`, `frontend/`, `pages/`, `config/`, `tests/`, root scripts).  
**Constraint:** Zero source files were modified during this audit.

---

## 1. Executive Summary

**CrowdNex** is a multimodal crowd monitoring and decision-support platform featuring two active user interfaces:
1. **FastAPI + Web Control Center** (`backend/main.py` + `frontend/index.html`, `style.css`, `app.js`) providing live camera/video/demo processing, 10 Hz WebSocket telemetry, MJPEG streaming, complete video analysis, spatial heatmap, and Smart Guard Dispatch.
2. **Streamlit Command Center** (`app.py` + `pages/*.py`) providing multi-page analytics, facility/zone configuration, recovery verification, and guard overrides backed by SQLite (`src/database/db.py`).

While major shared primitives (`core/config.py`, `core/guard_math.py`, `core/tracking_math.py`, `core/audio_utils.py`, `core/paths.py`) have already been extracted, the codebase still operates **two parallel runtime stacks (`src/` vs. `backend/`)** with divergent risk models, disconnected recovery state machines, inconsistent movement/counterflow thresholds, zero API authentication, unrestricted local file-path inputs, and mutable repository config files (`config/zones.json`) that cause live sessions and tests to interfere with one another.

---

## 2. Existing Architecture

```text
+----------------------------------+       +----------------------------------+
|   Web Control Center (Port 8000) |       |  Streamlit Dashboard (Port 8501) |
|  frontend/{index.html,app.js}    |       |       app.py + pages/*.py        |
+----------------+-----------------+       +-----------------+----------------+
                 | REST + 10Hz WS + MJPEG                    | Direct Python Imports
                 v                                           v
+----------------------------------+       +----------------------------------+
|        FastAPI Backend           |       |       Legacy/Streamlit Stack     |
|        backend/main.py           |       |   src/{detection,tracking,crowd, |
|  backend/{camera,detection,      |       |   risk,recovery,decision,audio}  |
|  tracking,zones,analytics,risk,  |       +-----------------+----------------+
|  alerts,recommendations,guards,  |                         |
|  streaming,video,websocket}      |                         |
+----------------+-----------------+                         |
                 |                                           |
                 +-------------------+-----------------------+
                                     |
                                     v
             +-----------------------------------------------+
             |   Shared Core & Persistence Layer             |
             |   core/{paths,config,guard_math,              |
             |         tracking_math,audio_utils}.py         |
             |   src/database/db.py + SQLite (crowdnex.db)   |
             |   config/{settings.yaml, zones.json}          |
             +-----------------------------------------------+
```

- **Note on `models/` directory:** No `models/` folder exists in the repository; the YOLOv8 weights file `yolov8n.pt` sits at the repository root and is resolved via `core/paths.py:yolo_model_path()`.

---

## 3. Complete Module Inventory

### Root & Configuration
| Path | Responsibility | Key Dependencies |
|---|---|---|
| `app.py` | Streamlit entry point, CSS theme, session state initialization, page routing | `streamlit`, `core.config`, `src.database.db`, `src.risk.risk_engine`, `src.recovery.recovery_monitor` |
| `requirements.txt` | Dependency pins (`streamlit`, `opencv-python`, `ultralytics`, `torch`, `fastapi`, `uvicorn`, `librosa`, `sounddevice`, etc.) | — |
| `config/settings.yaml` | Facility defaults, risk thresholds, 5-component weights, detection & audio thresholds | `core.config` |
| `config/zones.json` | Default/last-saved zone polygons and capacities | `backend.zones.zone_manager` |
| `yolov8n.pt` | Pretrained YOLOv8 nano model weights | `ultralytics` |

### `core/` (Shared Primitives)
| Path | Responsibility |
|---|---|
| `core/paths.py` | Project-root-anchored path constants (`ROOT_DIR`, `UPLOADS_DIR`, `ZONES_JSON`, `SETTINGS_YAML`, `yolo_model_path()`) |
| `core/config.py` | Thread-safe `load_settings()` / `save_settings()` and `normalize_weights()` |
| `core/guard_math.py` | `standardize_zone_telemetry()`, `compute_operational_weight()`, `largest_remainder_distribute()`, `compute_guard_distribution()` |
| `core/tracking_math.py` | Dynamic distance gating, Hungarian/cost matching helpers, resolution-normalized speed scoring, `aggregate_abnormal_components()` |
| `core/audio_utils.py` | Overflow-safe PCM normalization, `compute_rms()`, `AdaptiveAudioTracker`, `extract_video_audio_timeline()` |

### `backend/` (FastAPI Real-Time & Video Analysis Stack)
| Path | Responsibility |
|---|---|
| `backend/main.py` | FastAPI lifespan, camera/AI worker thread, 10 Hz WebSocket broadcaster, REST APIs, static UI serving |
| `backend/camera/camera_manager.py` | Thread-safe OpenCV capture (`LIVE`, `VIDEO`), bounded frame queue, exponential-backoff reconnect |
| `backend/detection/yolo_detector.py` | `YOLOPersonDetector` (thread-safe lazy load, CUDA/CPU detection, class-0 filtering) |
| `backend/tracking/tracker.py` | `RealtimeTracker` (IoU + distance cost Hungarian matching, timestamped velocity, disappeared track retention) |
| `backend/zones/zone_manager.py` | `FacilityZone`, `ZoneManager` (polygon containment via `cv2.pointPolygonTest`, JSON persistence) |
| `backend/zones/zone_discoverer.py` | Pre-monitoring K-Means crowd clustering + clipped non-overlapping sector generation |
| `backend/analytics/{density,movement,counterflow,abnormal,heatmap}.py` | Density ppm2/utilization/rate, movement vectors, counterflow ratio, abnormal turbulence, 4-tier spatial heatmap |
| `backend/audio/audio_analyzer.py` | `RealtimeAudioAnalyzer` (sounddevice stream + `AdaptiveAudioTracker`) |
| `backend/risk/risk_engine.py` | `RealtimeRiskEngine` (6-component risk engine with audio-unavailable weight renormalization) |
| `backend/alerts/alert_manager.py` | `RealtimeAlertManager` (hysteresis/debounced active & resolved alert lifecycle) |
| `backend/recommendations/recommendation_engine.py` | `RealtimeRecommendationEngine` & `ActionChangeTracker` (4-tier categorized plans) |
| `backend/guards/guard_allocator.py` | `RealtimeGuardAllocator` (quota distribution + `Pending`/`Accepted`/`On Duty`/`Completed` dispatch lifecycle) |
| `backend/sessions/session_manager.py` | `SessionManager` & `MonitoringSession` (metrics tracking, JSON/CSV export) |
| `backend/streaming/stream_manager.py` | `StreamManager` (zone/bbox/heatmap CV overlays, JPEG encode, optional MP4 VideoWriter) |
| `backend/video/video_analyzer.py` | `VideoAnalyzer` (multi-stage full-video evaluation, audio extraction, timeline, deduplicated incidents) |
| `backend/websocket/live_socket.py` | `LiveSocketManager` (async WebSocket connection pool & timeout-protected broadcast) |
| `backend/database/database.py` | `LiveDatabase` (extends `DatabaseManager` with `live_sessions` table) |

### `src/` (Streamlit Domain Stack)
| Path | Responsibility |
|---|---|
| `src/database/{models,db}.py` | Dataclasses (`Facility`, `Zone`, `Guard`, `Observation`, `RiskRecord`, `Alert`, `Recommendation`, `RecoveryRecord`, `SystemEvent`) & `DatabaseManager` (SQLite WAL + FK) |
| `src/detection/{person_detector,yolo_detector}.py` | `BasePersonDetector`, `PersonDetection`, `YOLODetector` |
| `src/tracking/bytetrack_tracker.py` | `ByteTrackTracker` (Hungarian centroid assignment + rectangle zone check) |
| `src/crowd/{density,movement,counterflow,abnormal_behavior}.py` | Legacy crowd analytics functions |
| `src/audio/{audio_analyzer,sound_features}.py` | Buffer/file audio analyzer + Librosa wrapper |
| `src/risk/{risk_engine,risk_rules,risk_history}.py` | `RiskEngine` (5-component scoring), scoring curves, in-memory history |
| `src/recovery/recovery_monitor.py` | `RecoveryMonitor` (`latched_high_risk` + 30s stability verification state machine) |
| `src/decision/{guard_allocator,recommendations}.py` | `allocate_guards()` wrapper over `core.guard_math`, `generate_action_recommendations()` |
| `src/simulation/demo_engine.py` | `DemoSimulationEngine` (used by both FastAPI and Streamlit) |
| `src/utils/{calculations,guard_ops,logger,validation}.py` | Geometry/velocity math, pure guard roster helpers, logger, validation |

### `frontend/`, `pages/`, and `tests/`
- **`frontend/`**: `index.html`, `style.css`, `app.js` (9-tab SPA, White/Dark theme toggle, WebSocket telemetry, Canvas chart & heatmap, Setup Wizard, Guard Dispatch UI).
- **`pages/`**: 10 Streamlit page modules (`dashboard`, `live_monitoring`, `facility_setup`, `zones`, `alerts`, `recommendations`, `guards`, `analytics`, `settings`, `system_overview`).
- **`tests/`**: 16 test files (`64` total collected test functions across unit, API, DB, and Streamlit AppTest suites).

---

## 4. Implemented vs Partially Implemented vs Missing Features

| Feature | Status | Details |
|---|---|---|
| YOLOv8 Person Detection & Hungarian Tracking | **Implemented** | Working in `backend/` and `src/` with class-0 filtering and `disappeared_count == 0` active counts. |
| Crowd Density, Movement, Counterflow, Abnormal | **Implemented** | Implemented in both stacks, but with inconsistent rules/thresholds between `src/` and `backend/`. |
| Real-Time Spatial Crowd Heatmap | **Implemented** | `backend/analytics/heatmap.py` + WebSocket/REST + `<canvas id="crowdHeatmapCanvas">` + optional video overlay. |
| Smart Guard Allocation & Dispatch Lifecycle | **Implemented** | `core/guard_math.py` + `RealtimeGuardAllocator` (`Pending` -> `Accepted` -> `On Duty` -> `Completed`) + Web UI & Streamlit UI. |
| 30s Recovery State Machine | **Partially Implemented** | Fully implemented in `src/recovery/recovery_monitor.py` (used by Streamlit), **missing from FastAPI `backend/main.py`**. |
| Multimodal Risk Engine | **Partially Implemented** | Works in both stacks, but `src/risk/risk_engine.py` (5 weights, no audio-drop renormalization) differs from `backend/risk/risk_engine.py` (6 weights, renormalizes without audio). |
| Streamlit vs FastAPI Sync | **Partially Implemented** | FastAPI uses `ZoneManager` (`config/zones.json`) and in-memory `RealtimeAlertManager`; Streamlit uses SQLite (`crowdnex.db`). Changes in one UI do not reflect in the other. |
| Authentication & Authorization | **Missing** | Zero auth/RBAC on all FastAPI REST and WebSocket endpoints. |
| Path Access Controls / Rate Limiting | **Missing** | `/api/video/metadata`, `/api/video/analyze`, `/api/video/analyze_complete`, `/api/camera/start` accept arbitrary local filesystem paths. |
| Web Control Center Recovery Countdown UI | **Missing** | `frontend/` has no recovery state indicator or 30s countdown bar because FastAPI doesn't run `RecoveryMonitor`. |

---

## 5. Duplicate Module Analysis

| Capability | `src/` Implementation (Streamlit) | `backend/` Implementation (FastAPI) | Shared (`core/`) & Verdict |
|---|---|---|---|
| **Detection** | `YOLODetector` (`src/detection/yolo_detector.py`) returns `PersonDetection` | `YOLOPersonDetector` (`backend/detection/yolo_detector.py`) returns `DetectionBox`, `RLock`, CUDA auto-detect | **No shared wrapper.** `pages/live_monitoring.py` imports `backend.detection.yolo_detector` directly while other paths use `src/detection`. |
| **Tracking** | `ByteTrackTracker` (`src/tracking/bytetrack_tracker.py`), centroid-only Hungarian, rect zones only | `RealtimeTracker` (`backend/tracking/tracker.py`), IoU + centroid Hungarian, EMA velocity smoothing | **Duplicated.** Both call `scipy.optimize.linear_sum_assignment` independently; `core/tracking_math.py` is only partially used by `backend/analytics/abnormal.py`. |
| **Crowd Analytics** | `src/crowd/{density,movement,counterflow,abnormal_behavior}.py` | `backend/analytics/{density,movement,counterflow,abnormal}.py` | **Duplicated with divergent math:** `src` abnormal uses `np.mean` & `15.0 px/s`; `backend` abnormal uses `aggregate_abnormal_components` & `60.0 px/s`. `src` counterflow uses `0.25` & `135 deg`; `backend` uses `0.20` & `110 deg`. |
| **Risk Engine** | `RiskEngine` (`src/risk/risk_engine.py`), 5 weights, returns `RiskRecord` | `RealtimeRiskEngine` (`backend/risk/risk_engine.py`), 6 weights (`DEFAULT_WEIGHTS` includes `"abnormal"`), returns `dict` | **Duplicated & incompatible schemas.** |
| **Audio** | `AudioAnalyzer` (`src/audio/audio_analyzer.py`) | `RealtimeAudioAnalyzer` (`backend/audio/audio_analyzer.py`) | Both delegate core math to `core/audio_utils.py:AdaptiveAudioTracker`. |
| **Recommendations** | `generate_action_recommendations()` (`src/decision/recommendations.py`) | `RealtimeRecommendationEngine` (`backend/recommendations/recommendation_engine.py`) | **Duplicated** with different priority enums (`URGENT/HIGH/MEDIUM/LOW` vs `IMMEDIATE/HIGH PRIORITY/MONITORING/PREVENTIVE`). |
| **Guard Allocation** | `allocate_guards()` (`src/decision/guard_allocator.py`) | `RealtimeGuardAllocator` (`backend/guards/guard_allocator.py`) | Both share `core/guard_math.py`, but dispatch lifecycle lives only in `backend/guards/guard_allocator.py`. |
| **Config & DB** | `core/config.py`, `src/database/db.py` | `core/config.py`, `backend/database/database.py` (`LiveDatabase`) | **Shared cleanly**, though FastAPI uses JSON (`config/zones.json`) for zones while Streamlit uses SQLite `zones` table. |

---

## 6. Data Flow Problems

### DF-01: `RecoveryMonitor` Disconnected from FastAPI Real-Time & Demo Pipelines
- **File path:** `backend/main.py` (`background_ai_pipeline`, `_step_demo_simulation_once`) vs `src/recovery/recovery_monitor.py` (`RecoveryMonitor`)
- **Existing behavior:** FastAPI computes `risk_engine.evaluate_zone_risk(...)` and passes `r_eval["risk_level"]` directly to `alert_mgr`, `guard_allocator`, and WebSocket clients.
- **Problem:** `RecoveryMonitor` is never instantiated or called in `backend/main.py`. Consequently, the Web Control Center bypasses the mandatory 30-second `RECOVERY` stability gate whenever crowd risk drops from `CRITICAL`/`HIGH RISK` to `SAFE`.
- **Recommended solution:** Integrate a shared `RecoveryMonitor` (or state-machine service in `core/`) into both `background_ai_pipeline()` and `_step_demo_simulation_once()`, and include `recovery_status` and `recovery_progress_pct` in each zone payload.
- **Priority:** **Critical**

### DF-02: Split Zone & Alert Persistence Between FastAPI and Streamlit
- **File path:** `backend/zones/zone_manager.py` (`ZoneManager`) & `backend/alerts/alert_manager.py` (`RealtimeAlertManager`) vs `src/database/db.py` (`DatabaseManager`)
- **Existing behavior:** FastAPI persists zones in `config/zones.json` and keeps active alerts/risk records in memory (only writing session summaries to `live_sessions` on stop), while Streamlit reads/writes `zones`, `alerts`, `risk_records`, and `observations` in SQLite.
- **Problem:** Zones created or alerts triggered in FastAPI are invisible in Streamlit pages (and vice versa). Additionally, `config/zones.json` is mutated during live `/api/session/start_configured` calls, breaking `tests/test_core_improvements.py::test_zone_geometry_non_overlapping_and_unique_names` whenever live sessions save != 4 zones.
- **Recommended solution:** Use SQLite (`DatabaseManager`) as the single source of truth for zones, alerts, and guard assignments across both apps, and separate runtime session state from static seed config (`config/zones.json`).
- **Priority:** **High**

### DF-03: In-Memory Guard Dispatch State Diverges from SQLite Roster
- **File path:** `backend/guards/guard_allocator.py` (`RealtimeGuardAllocator`) & `backend/main.py` vs `src/utils/guard_ops.py` & `pages/guards.py`
- **Existing behavior:** FastAPI `RealtimeGuardAllocator` maintains `self._guards` and `self._active_assignments` in RAM and writes `guard_assignments` rows only on explicit `/api/guards/*` calls, while Streamlit `pages/guards.py` mutates the `guards` table via `src/utils/guard_ops.py`.
- **Problem:** Auto-dispatches generated during live video frames are not persisted to `guard_assignments`, and manual overrides in Streamlit (`guards.manual_override`) are not read by FastAPI.
- **Recommended solution:** Consolidate guard roster & dispatch persistence behind a unified repository method used by both `RealtimeGuardAllocator` and Streamlit.
- **Priority:** **Medium**

### DF-04: Video Mode Resolution vs Static Zone Coordinate Mismatch
- **File path:** `backend/main.py` (`start_camera`, `background_ai_pipeline`)
- **Existing behavior:** When starting `VIDEO` mode directly via `/api/camera/start`, `zone_mgr` uses fixed pixel coordinates from `config/zones.json` (e.g., `640x480`), even if the uploaded video is `1280x720` or `320x240`.
- **Problem:** Detections outside `(0..640, 0..480)` are unassigned (`zone_id=None`), skewing per-zone counts, density, and guard allocations unless the user runs Setup Wizard discovery first.
- **Recommended solution:** Store zone coordinates normalized `[0.0, 1.0]` relative to frame dimensions (or dynamically scale zone polygons to `(frame_w, frame_h)` in memory on stream start).
- **Priority:** **High**

---

## 7. Risk Engine Problems

### RE-01: Schema & Weight Mismatch Between `settings.yaml`, `src/risk/risk_engine.py`, and `backend/risk/risk_engine.py`
- **File path:** `config/settings.yaml`, `core/config.py`, `src/risk/risk_engine.py` (`RiskEngine`), `backend/risk/risk_engine.py` (`RealtimeRiskEngine`)
- **Existing behavior:**
  - `config/settings.yaml` defines 5 weights (`density: 0.30, density_change: 0.20, movement: 0.20, counterflow: 0.20, audio: 0.10`).
  - `RealtimeRiskEngine.DEFAULT_WEIGHTS` defines 6 weights including `"abnormal": 0.15`.
  - `_apply_settings_config()` in `backend/main.py` merges the 5 keys from `settings.yaml` into `RealtimeRiskEngine` (retaining `"abnormal": 0.15` and normalizing across all 6), whereas `src/risk/risk_engine.py` drops `"abnormal"` entirely and feeds `abnormal_score` into the `"movement"` slot.
- **Problem:** The same crowd scene receives different risk scores in Streamlit vs. FastAPI, and `settings.yaml` cannot configure the `"abnormal"` weight cleanly.
- **Recommended solution:** Standardize a single canonical `RiskEngine` in `core/risk.py` with an explicit 6-weight schema in `config/settings.yaml` (`density`, `density_change`, `movement`, `counterflow`, `abnormal`, `audio`).
- **Priority:** **High**

### RE-02: `src/risk/risk_engine.py` Does Not Renormalize When Audio Is Unavailable
- **File path:** `src/risk/risk_engine.py` (`RiskEngine.evaluate_zone_risk`)
- **Existing behavior:** Multiplies `w["audio"] * s_audio` even when no microphone/audio exists (`s_audio == 0.0`).
- **Problem:** Caps maximum reachable risk score at `90.0` (or lower if audio weight increases) when audio hardware is absent, unlike `backend/risk/risk_engine.py` which drops `"audio"` and renormalizes remaining weights.
- **Recommended solution:** Port the `audio_available` weight renormalization logic into the unified `core` risk engine.
- **Priority:** **High**

### RE-03: `backend/main.py` Ignores `settings.yaml` Risk Thresholds on Startup & Update
- **File path:** `backend/main.py` (`_apply_settings_config`)
- **Existing behavior:** `_apply_settings_config()` applies `total_guards`, `confidence_threshold`, and `weights`, but reads `risk_cfg = cfg.get("risk", {})` (line 113) without ever passing it to `risk_engine.update_thresholds(...)` or `video_analyzer.risk_engine.update_thresholds(...)`!
- **Problem:** Custom `safe_threshold`, `warning_threshold`, and `high_risk_threshold` values saved in `config/settings.yaml` are silently ignored by the FastAPI backend on startup.
- **Recommended solution:** Call `risk_engine.update_thresholds(...)` and `video_analyzer.risk_engine.update_thresholds(...)` inside `_apply_settings_config()` using `_parse_thresholds` key mapping.
- **Priority:** **High**

---

## 8. AI/ML Accuracy Limitations

### AI-01: Abnormal Movement Speed Threshold Is Unnormalized Raw Pixels/Sec
- **File path:** `backend/analytics/abnormal.py` (`detect_realtime_abnormal_movement`) and `src/crowd/abnormal_behavior.py` (`detect_abnormal_behavior`)
- **Existing behavior:** Compares `avg_speed` directly against raw `speed_threshold = 60.0` px/s (`backend`) or `15.0` px/s (`src`).
- **Problem:** Pixel speed varies drastically with camera resolution (`320x240` vs `1920x1080`) and camera distance (foreground vs far background). While `_normalize_movement_score()` in `backend/main.py` normalizes by median bbox height for `movement_score`, `detect_realtime_abnormal_movement()` still uses raw `px/s`.
- **Recommended solution:** Normalize `t.speed` by median bounding-box height (body-heights/sec) inside `detect_realtime_abnormal_movement()` just like `core/tracking_math.py:normalize_speed_score()`.
- **Priority:** **High**

### AI-02: `src/crowd/abnormal_behavior.py` Uses Mean Aggregation (Non-Monotonic)
- **File path:** `src/crowd/abnormal_behavior.py` (`detect_abnormal_behavior`, line 69)
- **Existing behavior:** Computes `abnormal_score = min(100.0, float(np.mean(score_components)))`.
- **Problem:** Triggering a second moderate anomaly component (e.g., `60.0`) dilutes a severe speed spike (`90.0`) down to `75.0`. (`backend/analytics/abnormal.py` already fixed this via `aggregate_abnormal_components`).
- **Recommended solution:** Replace `np.mean(score_components)` with `core.tracking_math.aggregate_abnormal_components()`.
- **Priority:** **Medium**

### AI-03: `ByteTrackTracker` Ignores Zone Polygons & IoU Matching
- **File path:** `src/tracking/bytetrack_tracker.py` (`ByteTrackTracker.update`, `_assign_zone`)
- **Existing behavior:** Uses centroid Euclidean distance only (no bounding-box IoU cost) and checks rectangular `point_in_rectangle(cx, cy, x1, y1, x2, y2)` rather than polygon geometry.
- **Problem:** Prone to ID switches during dense occlusions/crossings and inaccurate zone assignment for non-rectangular polygons.
- **Recommended solution:** Retire `ByteTrackTracker` in favor of `backend/tracking/tracker.py:RealtimeTracker` + `ZoneManager.assign_point_to_zone()`.
- **Priority:** **Medium**

### AI-04: Single Shared `YOLOPersonDetector._lock` Serializes Live Pipeline & Video Analysis
- **File path:** `backend/detection/yolo_detector.py` (`YOLOPersonDetector.detect`, `_lock`) & `backend/main.py` (`background_ai_pipeline`, `start_complete_video_analysis`)
- **Existing behavior:** `backend/main.py` shares one `detector` instance between live camera/stream processing and background `VideoAnalyzer` jobs, guarded by a coarse `RLock`.
- **Problem:** Running Complete Video Analysis while a live stream or concurrent CPU test runs stalls inference threads behind `_lock` (observed in `tests/test_web_backend.py::test_yolo_detector_thread_safety` timing out at 15s under CPU load).
- **Recommended solution:** Use batch inference or a dedicated bounded inference worker queue, and avoid running live camera inference simultaneously with heavy offline video analysis on CPU.
- **Priority:** **Medium**

### AI-05: Track-to-Zone Assignment Uses BBox Center Instead of Footpoint
- **File path:** `backend/main.py` (line 569), `backend/video/video_analyzer.py`
- **Existing behavior:** Uses `person.current_position` (bounding box center `(cx, cy)`) to test zone polygon containment.
- **Problem:** In angled CCTV views, a person's torso center can project into an adjacent/upper zone even though their feet (`(cx, y2)`) stand inside the foreground zone.
- **Recommended solution:** Use bottom-center footpoint `(cx, y2)` (with fallback to `(cx, cy)` when bbox is unavailable) for perspective CCTV zone membership.
- **Priority:** **Medium**

---

## 9. Backend and Database Problems

### BD-01: Heavy Synchronous Work Inside `backend/main.py` & Global Mutable Singletons
- **File path:** `backend/main.py` (module globals lines 56–105, `start_camera`, `start_configured_session`, `reallocate_video_guards`)
- **Existing behavior:** Stores `current_mode`, `total_facility_guards`, `latest_state_payload`, `video_analysis_job`, and `zone_count_histories` as module-level globals mutated across threads.
- **Problem:** Makes horizontal scaling impossible, causes cross-test state pollution (e.g., `total_facility_guards` mutated across tests), and lacks separation between session state and service singletons.
- **Recommended solution:** Encapsulate runtime state inside an explicit `AppState` / `MonitoringController` attached to `app.state`.
- **Priority:** **Medium**

### BD-02: `config/zones.json` Overwritten by Runtime Session Setup
- **File path:** `backend/zones/zone_manager.py` (`ZoneManager.set_zones`, `save_zones`)
- **Existing behavior:** `set_zones()` immediately writes directly to `config/zones.json`.
- **Problem:** Any live session or test calling `/api/session/start_configured` overwrites the repository's default 4-zone config file, breaking `test_zone_geometry_non_overlapping_and_unique_names` on subsequent runs.
- **Recommended solution:** Persist active session zones in SQLite (`zones` table) and treat `config/zones.json` as read-only initial seed data.
- **Priority:** **High**

### BD-03: `guard_allocator` Active Dispatches Lost on Process Restart
- **File path:** `backend/guards/guard_allocator.py` (`RealtimeGuardAllocator`) & `backend/main.py` (`lifespan`)
- **Existing behavior:** `guard_allocator` initializes an empty dispatch map on startup without loading non-completed rows from `guard_assignments` in SQLite.
- **Problem:** `Pending`/`Accepted`/`On Duty` guard dispatches disappear from `/api/guards/status` if the FastAPI server restarts.
- **Recommended solution:** Hydrate active `guard_assignments` from `LiveDatabase` during FastAPI `lifespan` startup.
- **Priority:** **Medium**

---

## 10. Security Issues

### SEC-01: Zero Authentication or Authorization on All Control Endpoints
- **File path:** `backend/main.py` (all `/api/*` and `/ws/live` routes)
- **Existing behavior:** Every control endpoint (`POST /api/camera/start`, `POST /api/camera/stop`, `POST /api/settings`, `POST /api/zones`, `DELETE /api/zones/{zone_id}`, `POST /api/guards/dispatch`, `POST /api/video/upload`) is publicly accessible with no token, API key, or session auth.
- **Problem:** Any network-reachable client can reconfigure thresholds, delete zones, stop surveillance, overwrite `settings.yaml`, or dispatch/complete guards.
- **Recommended solution:** Add API key / Bearer JWT authentication middleware and role checks (`admin` vs `guard` vs `viewer`) for mutating endpoints and WebSocket connections.
- **Priority:** **Critical**

### SEC-02: Arbitrary Local File Path Read / Video Probing via `source` Parameter
- **File path:** `backend/main.py` (`analyze_video`, `get_video_metadata_endpoint`, `start_complete_video_analysis`, `start_camera`, `start_configured_session`)
- **Existing behavior:** Accepts arbitrary filesystem paths in `req.source` (e.g., `C:\...` or `/etc/...`) and passes them to `os.path.exists()`, `os.path.getsize()`, `cv2.VideoCapture()`, and `ffmpeg`/Librosa audio extraction.
- **Problem:** Exposes local filesystem existence/size probing (e.g., `/api/video/metadata` returns exact file size/existence for arbitrary paths) and allows reading files outside `UPLOADS_DIR`.
- **Recommended solution:** Restrict `VIDEO` file sources to `UPLOADS_DIR` (using `os.path.commonpath` validation) and strictly allowlist `rtsp://`/`http(s)://` URLs or integer camera indices for `LIVE` streams.
- **Priority:** **Critical**

### SEC-03: Invalid / Permissive CORS Configuration (`allow_origins=["*"]` + `allow_credentials=True`)
- **File path:** `backend/main.py` (lines 517–523)
- **Existing behavior:** Configures `CORSMiddleware` with `allow_origins=["*"]` and `allow_credentials=True`.
- **Problem:** Allows any third-party origin to invoke state-changing endpoints; also violates CORS specification when combined with credentials.
- **Recommended solution:** Restrict `allow_origins` via environment variable (`CROWDNEX_ALLOWED_ORIGINS`, defaulting to `http://localhost:8000`, `http://127.0.0.1:8000`) and disable `allow_credentials` unless cookie auth is explicitly configured.
- **Priority:** **High**

### SEC-04: Unbounded File Upload Size in `/api/video/upload`
- **File path:** `backend/main.py` (`upload_video`, lines 955–995)
- **Existing behavior:** Streams `shutil.copyfileobj(file.file, buffer)` to disk with filename/extension sanitization, but no maximum file size check.
- **Problem:** A single multi-gigabyte upload can exhaust server disk space (Denial of Service).
- **Recommended solution:** Enforce a configurable max upload size (e.g., 500 MB) while streaming chunks and delete partial files if exceeded.
- **Priority:** **High**

---

## 11. Testing Results

Executed `python -m pytest tests/ -v --tb=short` across the full suite (`64` collected tests) on 2026-12-09 while the live FastAPI server (`backend.main`) was running:

- **Result:** **`61 passed, 3 failed`** in `236.41s` (`0:03:56`).
- **Observed Failures & Root Causes:**
  1. `tests/test_complete_video_analysis.py::test_api_video_metadata_and_status` — **FAILED** (`assert completed is True` -> `False` after 15s poll timeout): CPU YOLO initialization + complete video analysis took >15s under concurrent CPU load.
  2. `tests/test_core_improvements.py::test_zone_geometry_non_overlapping_and_unique_names` — **FAILED** (`assert 3 == 4`): `config/zones.json` on disk was overwritten with 3 zones by a prior live session (`/api/session/start_configured`).
  3. `tests/test_web_backend.py::test_yolo_detector_thread_safety` — **FAILED** (`assert not t.is_alive()`): 4 concurrent threads queued behind `YOLOPersonDetector._lock` exceeded the 15s `thread.join(timeout=15.0)` limit during CPU contention.
- **Testing Gaps Identified:**
  - **No `pytest` isolation fixtures** for `config/zones.json`, `config/settings.yaml`, or `backend.main` globals (`total_facility_guards`, `current_mode`), causing order-dependent and live-server interference.
  - **No automated test verifies `RecoveryMonitor` inside `backend/main.py`** (because `RecoveryMonitor` is not integrated into FastAPI).
  - **No automated tests for Web UI browser rendering/DOM interactions** (only static DOM ID contract check in `test_frontend_backend_dom_and_json_contract`).
  - **No security tests** for auth enforcement or arbitrary `req.source` path rejection.

---

## 12. Prioritized Improvement Roadmap

| Phase | Priority | Focus Area | Key Deliverables |
|---|---|---|---|
| **Phase A** | **Critical** | Security & File Boundary Hardening | Add API key / JWT auth on mutating endpoints; restrict `VIDEO` paths to `UPLOADS_DIR`; add upload size limit; tighten CORS origins. |
| **Phase B** | **Critical** | Unify Risk & Recovery Pipeline | Integrate `RecoveryMonitor` into `backend/main.py` + `frontend/`; unify `RiskEngine` in `core/` (6 weights + audio renormalization + `settings.yaml` threshold loading on startup). |
| **Phase C** | **High** | State & Config Separation | Move live session zones/alerts/guards persistence into SQLite; make `config/zones.json` read-only seed config; encapsulate `backend/main.py` globals into `app.state`; scale zones proportionally to video resolution. |
| **Phase D** | **High / Medium** | AI/ML & Analytics Consolidation | Normalize speeds in `abnormal.py` by bbox height; deprecate duplicate `src/crowd/`, `src/detection/`, `src/tracking/`, `src/decision/recommendations.py` in favor of unified `core/` + `backend/` services; use footpoint `(cx, y2)` for zone assignment. |
| **Phase E** | **Medium** | Test Isolation & Coverage | Add `tmp_path`/monkeypatch fixtures for `ZONES_JSON`/`SETTINGS_YAML`; mock YOLO in concurrency/API tests for deterministic <30s CI runs; add FastAPI recovery & path-security tests. |

---

## 13. Recommended Target Architecture

1. **`core/` (Single Source of Truth for Algorithms & Persistence):**
   - Consolidate detection interface, tracking (`RealtimeTracker`), normalized crowd analytics (`density`, `movement`, `counterflow`, `abnormal`, `heatmap`), unified 6-factor `RiskEngine`, `RecoveryMonitor`, `GuardAllocator`, and `DatabaseManager` (SQLite).
2. **`backend/` (Thin FastAPI + Worker Runtime):**
   - `AppState` container on `app.state` (zero module-level mutable globals), auth dependency (`Depends(require_auth)`), path-sandboxed video ingestion, and 10 Hz WebSocket broadcaster.
3. **`pages/` + `app.py` (Streamlit Client):**
   - Consumes the exact same `core/` engines and SQLite tables (or FastAPI REST endpoints) as `frontend/`, eliminating all behavioral drift between Streamlit and the Web Control Center.
4. **`frontend/` (Static Web Control Center):**
   - Displays unified risk scores, 30s `RECOVERY` countdown badges, spatial heatmap, and guard dispatch controls.

---

## 14. Exact Files Requiring Modification per Phase

| Phase | Files to Modify |
|---|---|
| **Phase A (Security)** | `backend/main.py`, `core/paths.py`, `core/config.py`, `.env.example` |
| **Phase B (Risk & Recovery)** | `backend/risk/risk_engine.py`, `src/risk/risk_engine.py`, `src/recovery/recovery_monitor.py`, `backend/main.py`, `config/settings.yaml`, `frontend/index.html`, `frontend/app.js` |
| **Phase C (State & Persistence)** | `backend/zones/zone_manager.py`, `backend/guards/guard_allocator.py`, `src/database/db.py`, `backend/database/database.py`, `backend/main.py` |
| **Phase D (AI/ML Consolidation)** | `backend/analytics/abnormal.py`, `src/crowd/abnormal_behavior.py`, `src/crowd/counterflow.py`, `src/tracking/bytetrack_tracker.py`, `backend/main.py`, `pages/live_monitoring.py` |
| **Phase E (Tests & CI)** | `tests/conftest.py` (new), `tests/test_core_improvements.py`, `tests/test_complete_video_analysis.py`, `tests/test_web_backend.py`, `tests/test_guard_dispatch.py` |
