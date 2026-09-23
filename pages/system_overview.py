import streamlit as st

def render_system_overview():
    st.title("🏛️ CrowdNex System Overview & Architecture")
    st.caption("Academic pipeline architecture, algorithmic design, decision support logic, and viva presentation guide.")

    st.markdown(r"""
    ### System Architecture & Pipeline Flow

    ```
         ┌─────────────────────────────────────────────────────────────┐
         │                    MULTIMODAL INPUT SOURCES                 │
         │          CCTV Video Feed  +  Acoustic Microphone Stream     │
         └──────────────────────────────┬──────────────────────────────┘
                                        │
                                        ▼
         ┌─────────────────────────────────────────────────────────────┐
         │                    COMPUTER VISION PIPELINE                 │
         │  YOLO Person Detection  ──►  ByteTrack Centroid Tracker     │
         └──────────────────────────────┬──────────────────────────────┘
                                        │
                                        ▼
         ┌─────────────────────────────────────────────────────────────┐
         │                    MULTIMODAL FEATURE EXTRACTION            │
         │  - Zone Assignment  - Occupancy & Capacity Utilization      │
         │  - Density Change   - Direction Vector & Counter-Flow       │
         │  - Movement Abnormality  - Acoustic RMS Energy & Spikes    │
         └──────────────────────────────┬──────────────────────────────┘
                                        │
                                        ▼
         ┌─────────────────────────────────────────────────────────────┐
         │                    MULTIMODAL RISK ENGINE                   │
         │   RiskScore = 0.30(Density) + 0.20(ΔDensity) + 0.20(Motion) │
         │               + 0.20(Counterflow) + 0.10(Audio)            │
         └──────────────────────────────┬──────────────────────────────┘
                                        │
                                        ▼
         ┌─────────────────────────────────────────────────────────────┐
         │             5-STATE MACHINE & RECOVERY MONITOR              │
         │  SAFE ──► WARNING ──► HIGH RISK ──► CRITICAL ──► RECOVERY    │
         │  (Enforces 30s continuous stability hysteresis buffer)     │
         └──────────────────────────────┬──────────────────────────────┘
                                        │
                                        ▼
         ┌─────────────────────────────────────────────────────────────┐
         │              DECISION SUPPORT & RE-ALLOCATION              │
         │  - Automated Real-time Alerts & Risk Explainability         │
         │  - Dynamic Security Guard Proportional Allocator            │
         │  - Tactical Action Recommendations Generator                │
         └─────────────────────────────────────────────────────────────┘
    ```

    ---

    ### Detailed Component Specifications

    #### 1. Computer Vision & Object Tracking (`src/detection`, `src/tracking`)
    - **YOLO Person Detection**: Uses YOLOv8 configured with class filter `person (cls=0)` and configurable confidence threshold (default 0.40). Extract bounding boxes $(x_1, y_1, x_2, y_2)$ and centroids.
    - **ByteTrack Tracker**: Maintains persistent `track_id` assignments, short position history buffers, velocity vectors $(\Delta x, \Delta y)$, and speed metrics.
    - **Model Fallback**: If GPU or YOLO weights are absent, gracefully engages `DemoDetector` to procedurally synthesize bounding boxes without crashing.

    #### 2. Crowd Density & Inflow Dynamics (`src/crowd/density.py`)
    - **Density**: $\text{Density} = \frac{\text{People Count}}{\text{Zone Area } (m^2)}$
    - **Capacity Utilization**: $\text{Utilization} = \frac{\text{People Count}}{\text{Zone Capacity}} \times 100\%$
    - **Inflow Rate**: Derivative $\frac{d\text{Count}}{dt}$ calculated over sliding observation time windows.

    #### 3. Directional Motion & Counter-Flow (`src/crowd/counterflow.py`)
    - Classifies motion into 8 cardinal directions (`UP`, `DOWN`, `LEFT`, `RIGHT`, diagonals) or `STATIONARY`.
    - Compares movement vector against `expected_direction`.
    - **Counter-Flow Ratio**: $\frac{\text{Opposite Moving Tracks}}{\text{Total Moving Tracks}}$. Flags counterflow if ratio $\ge 25\%$.

    #### 4. Acoustic Energy & Spike Analyzer (`src/audio`)
    - Uses `Librosa` to compute Root-Mean-Square (RMS) acoustic energy and decibel levels.
    - Compares current audio level against historical baseline. Detects sudden acoustic spikes indicative of crowd disturbances.

    #### 5. Multimodal Risk Score & Explainability (`src/risk`)
    - Weighted multi-factor risk scoring formula combining all 5 normalized sub-scores (0-100).
    - Classifies score into `SAFE` ($<25$), `WARNING` ($25-49$), `HIGH RISK` ($50-74$), `CRITICAL` ($\ge 75$).
    - Natural language explainability generator isolates primary risk factors for human authorities.

    #### 6. Recovery Monitor State Machine (`src/recovery`)
    - Implements hysteresis to prevent state flickering.
    - When elevated zones drop below threshold, requires 30 seconds of continuous stable low risk before returning to `SAFE`.

    ---

    ### Academic System Limitations & Future Scope

    #### Limitations:
    - Camera angle & perspective distortion affect bounding box size.
    - Severe crowd occlusion can degrade individual track consistency.
    - Software provides decision support recommendations only; it does not trigger automated physical barriers.

    #### Future Work:
    - Integration of multi-camera RTSP CCTV video streams.
    - IoT environmental sensor integration.
    - Deep learning spatial density heatmap estimation (e.g. CSRNet).
    """)
