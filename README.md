# CROWDNEX: Intelligent Crowd Management System

![CrowdNex Banner](https://img.shields.io/badge/CrowdNex-v1.0.0-blue?style=for-the-badge&logo=shield)
![Python](https://img.shields.io/badge/Python-3.13-green?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red?style=for-the-badge&logo=streamlit)
![YOLO](https://img.shields.io/badge/Object_Detection-YOLOv8-yellow?style=for-the-badge)

An AI-assisted multimodal crowd monitoring, early warning, risk assessment, and decision support platform for authorities managing high-density public facilities.

---

## 📌 Executive Summary & Problem Statement

High-density gatherings—such as concerts, sports arenas, religious festivals, and transit hubs—present complex crowd management challenges. Early detection of elevated crowd density, rapid influx, opposite-direction counter-flow, and panic acoustic surges is essential for preventing dangerous crowd compression.

**CrowdNex** acts as an intelligent command center platform supporting human decision-making. It integrates real-time computer vision (YOLO + ByteTrack), acoustic sound intensity processing (Librosa), rule-based decision support, dynamic security guard allocation, and state machine recovery verification.

> [!IMPORTANT]
> **Academic Scope Notice**: CrowdNex is a **decision-support software system** that alerts human authorities and recommends tactical guard re-allocations. It strictly does **not** claim to predict stampedes perfectly and does **not** physically trigger barriers or gates.

---

## 🌟 Key Features

1. **Multimodal Early Warning System**: Fuses video person tracking with sound-intensity acoustic energy spikes.
2. **Zone-Wise Occupancy & Density Analysis**: Tracks zone-level count, density ($\text{ppl}/m^2$), capacity utilization (%), and derivative concentration rates.
3. **Counter-Flow & Opposite Direction Detection**: Flags dangerous counter-flow ratio against expected zone movement vectors.
4. **Abnormal Motion Turbulence Classifier**: Measures velocity variance, rapid direction changes ($>60^\circ$), and sudden dispersal/clustering.
5. **Multimodal Risk Engine**: Calculates a normalized explainable risk score ($0-100$) across 4 classification levels (`SAFE`, `WARNING`, `HIGH RISK`, `CRITICAL`).
6. **5-State Machine & Recovery Verification**: Prevents state flickering by enforcing a 30-second continuous stability hysteresis countdown before returning zones to `SAFE`.
7. **Dynamic Security Guard Allocation**: Proportional algorithm distributing security personnel based on zone risk score, priority, and minimum allocation requirements, with full support for manual override toggles.
8. **3 Operating Modes**: Supports **LIVE AI Mode**, **VIDEO Analysis Mode**, and **DEMO Simulation Mode** (100% standalone, zero hardware requirements).
9. **Interactive Command Center UI**: Dark glassmorphic command center with interactive Plotly zone maps, live metrics, alerts queue, and CSV/PDF report downloads.

---

## 📐 System Architecture & Data Flow

```
VIDEO + AUDIO INPUT SOURCES
      │
      ▼
CROWD ANALYSIS (YOLOv8 + ByteTrack + Librosa)
      │
      ▼
ZONE-WISE TELEMETRY EXTRACTION
      │
      ▼
MULTIMODAL RISK ENGINE (Weighted Multi-Factor Scoring)
      │
      ▼
RISK CLASSIFICATION (SAFE / WARNING / HIGH RISK / CRITICAL)
      │
      ├───────────────────────────────┐
      ▼                               ▼
ALERTS ENGINE                   ACTION RECOMMENDATION ENGINE
      │                               │
      └───────────────┬───────────────┘
                      │
                      ▼
        DYNAMIC SECURITY GUARD ALLOCATION
                      │
                      ▼
        5-STATE RECOVERY MONITOR (30s Hysteresis)
                      │
                      ▼
        SAFE STATE VERIFIED
```

---

## 🛠️ Technology Stack

| Layer | Component / Framework |
| :--- | :--- |
| **Programming Language** | Python 3.10+ |
| **Web Dashboard** | Streamlit |
| **Computer Vision** | OpenCV |
| **Object Detection** | YOLOv8 (Ultralytics / cv2.dnn) |
| **Object Tracking** | ByteTrack / IoU Centroid Tracker |
| **Audio Processing** | Librosa / NumPy RMS Energy |
| **Data Processing** | NumPy, Pandas, Scikit-learn |
| **Database** | SQLite3 (Persistent storage) |
| **Data Visualization** | Plotly Express & Plotly Graph Objects |
| **PDF Reporting** | ReportLab |
| **Unit Testing** | Pytest |

---

## 📁 Directory Structure

```
crowdnex/
├── app.py                      # Main Streamlit entrance & router
├── requirements.txt            # Project dependencies
├── README.md                   # Project documentation
├── .env.example                # Environment settings template
├── .gitignore                  # Git exclusions
├── config/
│   ├── settings.yaml           # Global default thresholds & weights
│   └── zones.json              # Facility fallback zone templates
├── data/
│   ├── database/               # SQLite db storage (crowdnex.db)
│   ├── demo/                   # Demo video/audio samples
│   ├── processed/              # Export files & cached graphs
│   └── uploads/                # Uploaded video & audio files
├── models/
│   └── README.md               # Instructions for YOLO model weights
├── src/
│   ├── detection/             # BaseDetector & YOLODetector wrapper
│   ├── tracking/              # ByteTrackTracker multi-object tracker
│   ├── crowd/                 # Density, Movement, Counterflow, Abnormal Behavior
│   ├── audio/                 # Sound feature extractor & AudioAnalyzer
│   ├── risk/                  # Risk rules, RiskEngine, RiskHistoryTracker
│   ├── decision/              # Action recommendations & GuardAllocator
│   ├── recovery/              # 5-State RecoveryMonitor
│   ├── database/              # SQLite models & DatabaseManager CRUD
│   ├── simulation/            # 8-scenario DemoSimulationEngine
│   └── utils/                 # Logger, Calculations math, Validation
├── pages/                     # Streamlit multi-page views
│   ├── dashboard.py           # Command Center overview & zone map
│   ├── live_monitoring.py     # Processed video stream & CV pipeline
│   ├── facility_setup.py      # Facility & Zone layout manager
│   ├── zones.py               # Detailed zone diagnostic inspector
│   ├── alerts.py              # Alert queue & acknowledgement actions
│   ├── recommendations.py     # Action recommendation engine panel
│   ├── guards.py              # Security guard allocation table & overrides
│   ├── analytics.py           # Plotly analytics & CSV/PDF exporter
│   ├── system_overview.py     # Academic architecture diagram & viva prep
│   └── settings.py            # Global YAML configuration editor
└── tests/                     # Pytest suite
    ├── test_density.py
    ├── test_movement.py
    ├── test_counterflow.py
    ├── test_risk.py
    ├── test_guard_allocation.py
    ├── test_recovery.py
    └── test_demo.py
```

---

## ⚡ Quick Start & Installation

### 1. Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13 installed.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Note: CrowdNex uses `opencv-python` alongside `ultralytics`; avoid installing `opencv-python-headless` concurrently in the same virtual environment to prevent `cv2` namespace conflicts. Copy `.env.example` to `.env` if customizing environment paths.)*

### 3. Launch Application

#### Option A — Streamlit Command Center
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`.

#### Option B — FastAPI + WebSocket Real-Time Control Center
```bash
python -m backend.main
```
Opens the real-time HTML/WebSocket control center at `http://localhost:8000` (OpenAPI docs at `http://localhost:8000/docs`).

### 4. Production Deployment Recommendations
- Run FastAPI behind a reverse proxy (Nginx/Caddy with WebSocket upgrade support) and single-worker Uvicorn (`uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1`) since camera/tracker state is in-process, or externalize state to Redis if scaling horizontally.
- Use GPU acceleration (`CUDA`) for YOLOv8 when monitoring high-FPS HD streams, and calibrate zone polygons/capacities per camera angle.
- Keep `DATABASE_PATH` on persistent local storage (SQLite WAL mode is enabled automatically).

---

## 🎮 Demo Simulation Scenarios

CrowdNex includes **8 pre-configured deterministic simulation scenarios** accessible directly from the Command Dashboard without needing external video files or camera hardware:

1. **NORMAL CROWD**: Safe operating parameters.
2. **RAPID CROWD INCREASE**: Simulated rapid crowd influx.
3. **HIGH DENSITY**: Elevated capacity utilization ($>90\%$).
4. **COUNTER-FLOW**: High opposite-direction movement ratio ($>45\%$).
5. **ABNORMAL MOVEMENT**: Turbulent speed variance and directional chaos.
6. **ACOUSTIC CHANGE**: Sudden acoustic energy spike.
7. **COMBINED CRITICAL SCENARIO**: Multi-factor escalation triggering `CRITICAL` risk alerts, recommendations, and guard reallocation.
8. **RECOVERY SCENARIO**: Demonstrates the 30-second stability verification countdown before returning to `SAFE`.

---

## 🧪 Running Automated Unit Tests

Execute the Pytest test suite:

```bash
pytest tests/
```

All 11 unit tests covering math calculations, counterflow detection, risk scoring, state transitions, guard allocations, and demo scenarios will execute.

---

## 📄 License & Academic Attribution

Created for Academic Demonstration. Software released under the MIT License.
