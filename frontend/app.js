// CrowdNex Real-Time Control Center WebSocket & UI Client

let socket = null;
let currentMode = "LIVE CAMERA";
let isRecording = false;
let timelineData = []; // [{time, people, risk}]
let activeTab = "dashboard";

// Video File Analysis & Stable State Controls
let videoAnalysisActive = false;
let videoAnalysisFrozen = false;
let videoAnalysisPollTimer = null;
let currentAlertFilter = "ALL";
let lastIncidentsData = [];
let lastCompletedVideoResult = null;

// Canvas Chart State
let chartCanvas = null;
let chartCtx = null;

// Initialize on DOM load
document.addEventListener("DOMContentLoaded", () => {
    initClock();
    initNavigation();
    initModeSelector();
    initChart();
    loadCameraDevices();
    loadZonesList();
    loadSettings();
    connectWebSocket();
});

// Real-Time System Clock
function initClock() {
    const clockEl = document.getElementById("systemClock");
    setInterval(() => {
        const now = new Date();
        clockEl.innerText = now.toTimeString().split(" ")[0] + " UTC";
    }, 1000);
}

// Navigation Tabs
function initNavigation() {
    const navItems = document.querySelectorAll(".nav-item");
    navItems.forEach(item => {
        item.addEventListener("click", () => {
            navItems.forEach(n => n.classList.remove("active"));
            item.classList.add("active");
            const targetTab = item.dataset.tab;
            activeTab = targetTab;
            
            document.querySelectorAll(".tab-content").forEach(tc => tc.classList.remove("active"));
            const targetEl = document.getElementById(`tab_${targetTab}`);
            if (targetEl) targetEl.classList.add("active");

            if (targetTab === "analytics") {
                loadSessionReport();
            }
        });
    });
}

// Operating Mode Selector
function initModeSelector() {
    const pills = document.querySelectorAll(".mode-pill");
    pills.forEach(pill => {
        pill.addEventListener("click", () => {
            pills.forEach(p => p.classList.remove("active"));
            pill.classList.add("active");
            const selectedMode = pill.dataset.mode;
            currentMode = selectedMode;
            
            const badge = document.getElementById("activeModeBadge");
            badge.innerText = `● ${selectedMode}`;

            const liveControls = document.getElementById("liveControlsRow");
            const videoControls = document.getElementById("videoFileControlsRow");
            
            if (selectedMode === "LIVE CAMERA") {
                liveControls.style.display = "flex";
                videoControls.style.display = "none";
            } else if (selectedMode === "VIDEO FILE") {
                liveControls.style.display = "none";
                videoControls.style.display = "flex";
            } else {
                liveControls.style.display = "none";
                videoControls.style.display = "none";
                // Activate Demo mode directly
                fetch("/api/camera/start", {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({ source: "DEMO", source_type: "DEMO" })
                });
            }
        });
    });
}

// WebSocket Connection & Real-Time Handler
function connectWebSocket() {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/live`;

    socket = new WebSocket(wsUrl);

    socket.onopen = () => {
        console.log("Connected to CrowdNex Live WebSocket.");
        updateConnectionBadge("LIVE");
    };

    socket.onmessage = (event) => {
        try {
            const data = JSON.parse(event.data);
            handleLiveStateUpdate(data);
        } catch (e) {
            console.error("Error parsing live state update:", e);
        }
    };

    socket.onclose = () => {
        console.warn("WebSocket disconnected. Retrying in 2 seconds...");
        updateConnectionBadge("DISCONNECTED");
        setTimeout(connectWebSocket, 2000);
    };

    socket.onerror = (err) => {
        console.error("WebSocket error:", err);
        updateConnectionBadge("ERROR");
    };
}

function updateConnectionBadge(status) {
    const badge = document.getElementById("systemStatusBadge");
    if (!badge) return;

    badge.className = "live-badge";
    if (status === "LIVE") {
        badge.classList.add("badge-live");
        badge.innerHTML = "● LIVE";
    } else if (status === "PAUSED") {
        badge.classList.add("badge-paused");
        badge.innerHTML = "Ⅱ PAUSED";
    } else if (status === "STOPPED") {
        badge.classList.add("badge-stopped");
        badge.innerHTML = "■ STOPPED";
    } else {
        badge.classList.add("badge-connecting");
        badge.innerHTML = "◌ CONNECTING";
    }
}

// Main State Update Handler (Called on every WebSocket frame)
function handleLiveStateUpdate(data) {
    if (!data) return;

    // If complete video analysis has finalized, freeze the view unless stream is actively restarted
    if (videoAnalysisFrozen && data.status === "STOPPED") {
        updateConnectionBadge("COMPLETED");
        return;
    }

    // 1. Update Connection Status Badge
    updateConnectionBadge(data.status || "LIVE");

    // 2. Update 5 People Metrics & KPI Cards
    const curPeople = data.current_people ?? data.total_people ?? 0;
    const peakPeople = data.peak_people ?? curPeople;
    const avgPeople = data.average_people !== undefined ? data.average_people : curPeople;
    const uniquePeople = data.unique_people !== undefined ? data.unique_people : curPeople;
    const minPeople = data.min_people !== undefined ? data.min_people : curPeople;

    const kpiTot = document.getElementById("kpiTotalPeople");
    if (kpiTot) kpiTot.innerText = curPeople;
    const kpiPeak = document.getElementById("kpiPeakPeople");
    if (kpiPeak) kpiPeak.innerText = peakPeople;
    const avgEl = document.getElementById("kpiAvgPeople");
    if (avgEl) avgEl.innerText = typeof avgPeople === 'number' ? avgPeople.toFixed(1) : avgPeople;
    const unqEl = document.getElementById("kpiUniquePeople");
    if (unqEl) unqEl.innerText = uniquePeople;
    const minEl = document.getElementById("kpiMinPeople");
    if (minEl) minEl.innerText = minPeople;

    const riskEl = document.getElementById("kpiOverallRisk");
    if (riskEl) {
        const rVal = (data.overall_risk !== undefined) ? Number(data.overall_risk).toFixed(1) : "0.0";
        riskEl.innerText = rVal;
        let rColor = "var(--color-safe)";
        if (data.overall_risk >= 75) rColor = "var(--color-critical)";
        else if (data.overall_risk >= 50) rColor = "var(--color-high)";
        else if (data.overall_risk >= 25) rColor = "var(--color-warning)";
        riskEl.style.color = rColor;
    }
    const riskSub = document.getElementById("kpiOverallRiskSub");
    if (riskSub) {
        riskSub.innerText = data.risk_level || "SAFE";
    }

    if (data.guard_allocation) {
        const ga = data.guard_allocation;
        const totalGuards = ga.total_available_guards ?? ga.total_guards ?? 12;
        const assignedGuards = ga.allocated_guards ?? ga.assigned_guards ?? 0;
        const unallocatedGuards = ga.unallocated_guards ?? ga.unassigned_guards ?? Math.max(0, totalGuards - assignedGuards);

        const kpiG = document.getElementById("kpiGuards");
        if (kpiG) kpiG.innerText = `${assignedGuards} / ${totalGuards}`;
        const kpiGSub = document.getElementById("kpiGuardsSub");
        if (kpiGSub) kpiGSub.innerText = `${unallocatedGuards} Available Reserve`;

        const tabTot = document.getElementById("tabGuardsTotal");
        if (tabTot) tabTot.innerText = totalGuards;
        const tabAlloc = document.getElementById("tabGuardsAllocated");
        if (tabAlloc) tabAlloc.innerText = assignedGuards;
        const tabUnalloc = document.getElementById("tabGuardsUnallocated");
        if (tabUnalloc) tabUnalloc.innerText = unallocatedGuards;

        const reasonEl = document.getElementById("reallocationReasonText");
        if (reasonEl && ga.reallocation_reason) {
            reasonEl.innerText = ga.reallocation_reason;
        }
    }

    // 3. Update Stream Telemetry Overlay
    if (data.fps) {
        document.getElementById("statCamFps").innerText = `${data.fps.camera.toFixed(1)} FPS`;
        document.getElementById("statProcFps").innerText = `${data.fps.processing.toFixed(1)} FPS`;
        document.getElementById("statLatency").innerText = `${data.fps.latency_ms} ms`;
    }
    if (data.device) {
        document.getElementById("statDevice").innerText = data.device;
    }

    // 4. Update Audio Status
    if (data.audio) {
        const audioBadge = document.getElementById("audioStatusTag");
        if (audioBadge) {
            audioBadge.innerText = data.audio.status;
            audioBadge.style.color = data.audio.available ? "var(--color-safe)" : "var(--text-sub)";
        }
    }

    // 5. Update Zone Telemetry Cards
    renderZoneCards(data.zones || []);

    // 6. Update Live Density & Timeline Chart
    if (data.total_people !== undefined && data.overall_risk !== undefined) {
        appendTimelinePoint(data.total_people, data.overall_risk);
    }

    // 7. Update Live Alerts List
    renderAlerts(data.alerts || []);
    if (!videoAnalysisFrozen && data.alerts) {
        renderLiveAlertsIntoFullTable(data.alerts);
    }

    // 8. Update Recommendations List & Stable Action
    renderRecommendations(data.recommendations || []);
    renderStableAction(data.stable_action);
    renderCategorizedRecommendations(data.categorized_actions);
    renderActionChangeHistory(data.action_change_history || []);

    // 9. Update Guard Allocations Table
    if (data.guard_allocation) {
        renderGuardAllocations(data.guard_allocation.allocations || []);
    }
}

// Render Zone Cards
function renderZoneCards(zones) {
    const container = document.getElementById("zonesTelemetryContainer");
    if (!container) return;

    if (!zones || zones.length === 0) {
        container.innerHTML = `<div style="color:var(--text-muted); font-size:0.85rem; padding:10px;">No zones active. Define zones in Facility Setup.</div>`;
        return;
    }

    let html = "";
    zones.forEach(z => {
        let riskClass = "risk-safe";
        if (z.risk_level === "WARNING") riskClass = "risk-warning";
        else if (z.risk_level === "HIGH RISK") riskClass = "risk-high";
        else if (z.risk_level === "CRITICAL") riskClass = "risk-critical";

        let barColor = "var(--color-safe)";
        if (z.utilization > 50) barColor = "var(--color-warning)";
        if (z.utilization > 80) barColor = "var(--color-critical)";

        html += `
        <div class="zone-card">
            <div class="zone-card-header">
                <h4>${z.zone_name} (${z.zone_id})</h4>
                <span class="risk-tag ${riskClass}">${z.risk_level}</span>
            </div>
            <div class="utilization-bar-bg">
                <div class="utilization-bar-fill" style="width: ${Math.min(100, z.utilization)}%; background: ${barColor};"></div>
            </div>
            <div class="zone-details-grid">
                <div>People: <strong>${z.people_count} / ${z.capacity}</strong></div>
                <div>Utilization: <strong>${z.utilization}%</strong></div>
                <div>Density Score: <strong>${z.density_score}/100</strong></div>
                <div>Speed: <strong>${z.movement_score} px/s</strong></div>
                <div>Counter-Flow: <strong>${Math.round(z.counterflow_ratio * 100)}%</strong></div>
                <div>Risk Score: <strong>${z.risk_score}/100</strong></div>
            </div>
            <div style="font-size:0.75rem; color:var(--text-muted); margin-top:6px; font-style:italic;">
                ${z.primary_reason}
            </div>
        </div>
        `;
    });
    container.innerHTML = html;
}

// Render Live Alerts List
function renderAlerts(alerts) {
    const container = document.getElementById("liveAlertsList");
    if (!container) return;

    if (!alerts || alerts.length === 0) {
        container.innerHTML = `<div style="color:var(--color-safe); font-size:0.85rem; padding:10px;">✅ No active safety alerts. All zones operating within normal limits.</div>`;
        return;
    }

    let html = "";
    alerts.forEach(a => {
        let typeClass = "warn";
        if (a.severity === "CRITICAL") typeClass = "crit";
        else if (a.severity === "HIGH RISK") typeClass = "high";

        html += `
        <div class="alert-item ${typeClass}">
            <div class="alert-text">
                <h5>[${a.severity}] ${a.zone_id}: ${a.alert_type}</h5>
                <p>${a.message}</p>
            </div>
            <div style="text-align:right;">
                <span class="alert-badge">${a.duration_str} active</span>
                <div style="font-size:0.7rem; color:var(--text-sub); margin-top:4px;">${a.time_str}</div>
            </div>
        </div>
        `;
    });
    container.innerHTML = html;
}

// Render Action Recommendations
function renderRecommendations(recs) {
    const container = document.getElementById("liveRecommendationsList");
    if (!container) return;

    if (!recs || recs.length === 0) {
        container.innerHTML = `<div style="color:var(--text-muted); font-size:0.85rem; padding:10px;">No operational recommendations required.</div>`;
        return;
    }

    let html = "";
    recs.forEach(r => {
        let pColor = "var(--color-blue)";
        if (r.priority === "URGENT") pColor = "var(--color-critical)";
        else if (r.priority === "HIGH") pColor = "var(--color-high)";

        html += `
        <div style="background:#111827; border-left:4px solid ${pColor}; padding:10px 12px; border-radius:6px; margin-bottom:8px;">
            <div style="font-weight:700; font-size:0.85rem; color:var(--text-main);">${r.action}</div>
            <div style="font-size:0.75rem; color:var(--text-muted); margin-top:2px;">${r.reason}</div>
        </div>
        `;
    });
    container.innerHTML = html;
}

// Render Stable Action Hero Card (Debounced, no jitter)
function renderStableAction(action) {
    const box = document.getElementById("stableActionHighlightBox");
    if (!box) return;

    if (!action) {
        document.getElementById("stableActionTitle").innerText = "Maintain Normal Facility Flow & Standard Patrols";
        document.getElementById("stableActionDetail").innerText = "Facility sectors operating within normal safety limits. No active emergency intervention required.";
        document.getElementById("stableActionPriority").innerText = "NORMAL";
        document.getElementById("stableActionPriority").style.color = "var(--color-safe)";
        document.getElementById("stableActionZone").innerText = "ALL SECTORS";
        document.getElementById("stableActionActiveTime").innerText = "Active";
        box.style.borderLeftColor = "var(--color-safe)";
        return;
    }

    document.getElementById("stableActionTitle").innerText = action.action || "Active Incident Response";
    document.getElementById("stableActionDetail").innerText = action.reason || "Operational mitigation active.";
    
    const prioEl = document.getElementById("stableActionPriority");
    prioEl.innerText = action.priority || "NORMAL";
    let pColor = "#3B82F6";
    if (action.priority === "URGENT") pColor = "var(--color-critical)";
    else if (action.priority === "HIGH") pColor = "var(--color-high)";
    else if (action.priority === "NORMAL") pColor = "var(--color-safe)";
    prioEl.style.color = pColor;
    box.style.borderLeftColor = pColor;

    document.getElementById("stableActionZone").innerText = action.zone_id || "FACILITY";
    document.getElementById("stableActionActiveTime").innerText = action.duration_str ? `${action.duration_str} (Since ${action.start_time_str})` : "Active";
}

// Render 4-Categorized Recommendations Plan
function renderCategorizedRecommendations(cats) {
    if (!cats) return;

    const renderTier = (containerId, items, emptyText) => {
        const el = document.getElementById(containerId);
        if (!el) return;
        if (!items || items.length === 0) {
            el.innerHTML = `<div style="font-size:0.8rem; color:var(--text-muted); padding:6px 12px;">${emptyText}</div>`;
            return;
        }
        let html = "";
        items.forEach(item => {
            html += `
            <div class="rec-tier-card">
                <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                    <div style="font-weight:700; font-size:0.85rem; color:var(--text-main);">${item.action}</div>
                    <span style="font-size:0.7rem; background:#1F2937; border:1px solid #374151; padding:2px 6px; border-radius:4px; color:var(--color-blue-glow);">${item.zone_id}</span>
                </div>
                <div style="font-size:0.75rem; color:var(--text-muted); margin-top:4px;">${item.reason}</div>
            </div>
            `;
        });
        el.innerHTML = html;
    };

    renderTier("recsImmediateContainer", cats.immediate || [], "No immediate critical interventions required.");
    renderTier("recsHighContainer", cats.high_priority || [], "No high-priority mitigations required.");
    renderTier("recsMonitoringContainer", cats.monitoring || [], "Standard surveillance active across all sectors.");
    renderTier("recsPreventiveContainer", cats.preventive || [], "Maintain unobstructed passageways and buffer zones.");
}

// Render Action Change History Audit Table
function renderActionChangeHistory(history) {
    const tbody = document.getElementById("actionChangeHistoryTbody");
    if (!tbody) return;

    if (!history || history.length === 0) {
        tbody.innerHTML = `<tr><td colspan="4" style="text-align:center; color:var(--text-muted); padding:12px;">No action transitions recorded yet in this session.</td></tr>`;
        return;
    }

    let html = "";
    const reversed = [...history].reverse();
    reversed.forEach(h => {
        html += `
        <tr>
            <td style="font-family:monospace; color:var(--color-blue-glow);">${h.timestamp}</td>
            <td style="color:var(--text-muted);">${h.previous_action}</td>
            <td style="font-weight:700; color:var(--text-main);">${h.new_action}</td>
            <td style="font-size:0.75rem; color:var(--text-sub);">${h.reason}</td>
        </tr>
        `;
    });
    tbody.innerHTML = html;
}

// Render Live Alerts Into Full Alerts Table (Tab 5)
function renderLiveAlertsIntoFullTable(alerts) {
    const incidents = alerts.map(a => ({
        id: a.id,
        severity: a.severity,
        zone_id: a.zone_id,
        title: a.alert_type,
        message: a.message,
        duration_seconds: a.duration_seconds,
        duration_str: a.duration_str,
        start_time_str: a.time_str,
        end_time_str: "Ongoing",
        peak_value: a.peak_val || `Risk ${Math.round(a.risk_score)}/100`,
        status: "ACTIVE"
    }));
    lastIncidentsData = incidents;
    renderFullAlertsTable(incidents);
}

// Filter and Render Full Incidents Table
function filterAlerts(severity) {
    currentAlertFilter = severity;
    document.querySelectorAll(".alert-filter-btn").forEach(btn => {
        btn.classList.toggle("active", btn.dataset.filter === severity);
    });
    renderFullAlertsTable(lastIncidentsData);
}

function renderFullAlertsTable(incidents) {
    const tbody = document.getElementById("fullAlertsQueueTbody");
    if (!tbody) return;

    if (!incidents || incidents.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; color:var(--color-safe); padding:16px;">✅ No safety incidents recorded. System operating normally.</td></tr>`;
        updateIncidentCounts([]);
        return;
    }

    updateIncidentCounts(incidents);

    const filtered = (currentAlertFilter === "ALL")
        ? incidents
        : incidents.filter(inc => (inc.severity || "").toUpperCase() === currentAlertFilter.toUpperCase());

    if (filtered.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; color:var(--text-muted); padding:16px;">No incidents matching filter [${currentAlertFilter}].</td></tr>`;
        return;
    }

    let html = "";
    filtered.forEach(inc => {
        let rClass = "risk-safe";
        if (inc.severity === "CRITICAL") rClass = "risk-critical";
        else if (inc.severity === "HIGH RISK") rClass = "risk-high";
        else if (inc.severity === "WARNING") rClass = "risk-warning";

        const timeRange = (inc.start_time_str === inc.end_time_str)
            ? inc.start_time_str
            : `${inc.start_time_str} → ${inc.end_time_str}`;

        html += `
        <tr>
            <td><span class="risk-tag ${rClass}">${inc.severity}</span></td>
            <td><strong>${inc.zone_id}</strong></td>
            <td>
                <strong>${inc.title || inc.alert_type || 'Incident'}</strong>
                <div style="font-size:0.75rem; color:var(--text-muted); margin-top:2px;">${inc.message}</div>
            </td>
            <td>${inc.duration_str || '1s'}</td>
            <td style="font-family:monospace; font-size:0.75rem;">${timeRange}</td>
            <td style="font-weight:700; color:var(--color-blue-glow);">${inc.peak_value || inc.peak_val || '-'}</td>
            <td><span style="font-size:0.75rem; font-weight:700; color:${inc.status === 'ACTIVE' ? 'var(--color-critical)' : 'var(--color-safe)'};">${inc.status || 'RECORDED'}</span></td>
        </tr>
        `;
    });
    tbody.innerHTML = html;
}

function updateIncidentCounts(incidents) {
    let cCrit = 0, cHigh = 0, cWarn = 0, cInfo = 0;
    (incidents || []).forEach(inc => {
        const s = (inc.severity || "").toUpperCase();
        if (s.includes("CRIT")) cCrit++;
        else if (s.includes("HIGH")) cHigh++;
        else if (s.includes("WARN")) cWarn++;
        else cInfo++;
    });
    const elC = document.getElementById("cntCritical");
    if (elC) elC.innerText = cCrit;
    const elH = document.getElementById("cntHigh");
    if (elH) elH.innerText = cHigh;
    const elW = document.getElementById("cntWarning");
    if (elW) elW.innerText = cWarn;
    const elI = document.getElementById("cntInfo");
    if (elI) elI.innerText = cInfo;
}

// -------------------------------------------------------------
// VIDEO FILE METADATA & COMPLETE MULTI-STAGE ANALYSIS
// -------------------------------------------------------------

function fetchVideoMetadataDirect() {
    const pathInput = document.getElementById("streamUrlInput");
    const videoPath = pathInput ? pathInput.value.trim() : "";
    if (!videoPath) {
        alert("Please enter a video file path or browse to select a video.");
        return;
    }

    fetch("/api/video/metadata", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source: videoPath })
    })
    .then(res => res.json())
    .then(meta => {
        if (meta.error) {
            alert(`Could not load video metadata: ${meta.error}`);
            return;
        }
        const card = document.getElementById("videoMetadataCard");
        if (card) card.style.display = "block";
        document.getElementById("metaFileName").innerText = meta.filename || "-";
        document.getElementById("metaDuration").innerText = `${meta.duration_str || "-"} (${meta.total_frames || 0} frames)`;
        document.getElementById("metaResolution").innerText = meta.resolution || "-";
        document.getElementById("metaFps").innerText = `${meta.fps || 0} FPS`;
        document.getElementById("metaFileSize").innerText = `${meta.file_size_mb || 0} MB`;
    })
    .catch(err => {
        alert(`Error fetching metadata: ${err}`);
    });
}

function handleDirectVideoUpload(input) {
    if (!input.files || input.files.length === 0) return;
    const file = input.files[0];
    const formData = new FormData();
    formData.append("file", file);

    fetch("/api/video/upload", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        if (data.status === "SUCCESS") {
            const pathInput = document.getElementById("streamUrlInput");
            if (pathInput) pathInput.value = data.file_path;
            fetchVideoMetadataDirect();
        } else {
            alert(`Upload failed: ${data.detail || data.message}`);
        }
    })
    .catch(err => alert(`Upload error: ${err}`));
}

function triggerCompleteVideoAnalysis() {
    const pathInput = document.getElementById("streamUrlInput");
    let videoPath = pathInput ? pathInput.value.trim() : "";
    if (!videoPath) {
        videoPath = "C:\\Users\\Shankar\\Downloads\\platform .mp4";
        if (pathInput) pathInput.value = videoPath;
    }

    const guardsInput = document.getElementById("guardsInput") || document.getElementById("tabGuardsTotal");
    const totalGuards = guardsInput ? (parseInt(guardsInput.value) || 12) : 12;

    const tracker = document.getElementById("videoProgressTracker");
    if (tracker) tracker.style.display = "block";
    document.getElementById("videoCompleteBanner").style.display = "none";
    document.getElementById("videoProgressBarFill").style.width = "0%";
    document.getElementById("videoProgressPctText").innerText = "0%";
    document.getElementById("videoStageDetailText").innerText = "Starting complete video evaluation...";
    resetStagePills();

    videoAnalysisActive = true;
    videoAnalysisFrozen = false;

    fetch("/api/video/analyze_complete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            source: videoPath,
            total_guards: totalGuards,
            sample_fps: 3.0
        })
    })
    .then(res => res.json())
    .then(data => {
        if (data.status === "STARTED" || data.status === "ALREADY_RUNNING") {
            if (videoAnalysisPollTimer) clearInterval(videoAnalysisPollTimer);
            videoAnalysisPollTimer = setInterval(pollVideoAnalysisStatus, 350);
        } else {
            alert(`Analysis could not start: ${data.message || data.detail}`);
        }
    })
    .catch(err => {
        alert(`Analysis request error: ${err}`);
    });
}

function resetStagePills() {
    ["DETECTION", "TRACKING", "ZONES", "DENSITY", "MOVEMENT", "RISK"].forEach(st => {
        const el = document.getElementById(`stagePill_${st}`);
        if (el) {
            el.className = "stage-pill";
        }
    });
    const first = document.getElementById("stagePill_DETECTION");
    if (first) first.className = "stage-pill active";
}

function updateStagePills(stage) {
    const stages = ["DETECTION", "TRACKING", "ZONES", "DENSITY", "MOVEMENT", "RISK"];
    let currKey = "";
    if (stage.includes("DETECTION")) currKey = "DETECTION";
    else if (stage.includes("TRACK")) currKey = "TRACKING";
    else if (stage.includes("ZONE")) currKey = "ZONES";
    else if (stage.includes("DENSITY")) currKey = "DENSITY";
    else if (stage.includes("MOVEMENT")) currKey = "MOVEMENT";
    else if (stage.includes("RISK")) currKey = "RISK";

    const currIdx = stages.indexOf(currKey);
    stages.forEach((st, idx) => {
        const el = document.getElementById(`stagePill_${st}`);
        if (!el) return;
        if (idx < currIdx) {
            el.className = "stage-pill completed";
        } else if (idx === currIdx) {
            el.className = "stage-pill active";
        } else {
            el.className = "stage-pill";
        }
    });
}

function pollVideoAnalysisStatus() {
    fetch("/api/video/analysis_status")
    .then(res => res.json())
    .then(job => {
        const pct = job.progress_pct || 0;
        const fill = document.getElementById("videoProgressBarFill");
        if (fill) fill.style.width = `${pct}%`;
        const pctText = document.getElementById("videoProgressPctText");
        if (pctText) pctText.innerText = `${pct}%`;

        const framesText = document.getElementById("videoProgressFramesText");
        if (framesText) framesText.innerText = `(${job.frames_analyzed || 0} / ${job.total_frames || 0} frames)`;

        const detail = document.getElementById("videoStageDetailText");
        if (detail) detail.innerText = job.stage_detail || job.current_stage || "";

        if (job.current_stage) {
            updateStagePills(job.current_stage);
        }

        if (job.status === "COMPLETED") {
            clearInterval(videoAnalysisPollTimer);
            videoAnalysisPollTimer = null;
            videoAnalysisActive = false;
            videoAnalysisFrozen = true;

            ["DETECTION", "TRACKING", "ZONES", "DENSITY", "MOVEMENT", "RISK"].forEach(st => {
                const el = document.getElementById(`stagePill_${st}`);
                if (el) el.className = "stage-pill completed";
            });

            const pill = document.getElementById("videoAnalysisStatusPill");
            if (pill) {
                pill.innerText = "FINALIZED";
                pill.style.background = "#10B981";
            }

            if (job.result) {
                applyCompleteVideoResult(job.result);
            }
        } else if (job.status === "ERROR") {
            clearInterval(videoAnalysisPollTimer);
            videoAnalysisPollTimer = null;
            videoAnalysisActive = false;
            alert(`Complete Video Analysis Failed: ${job.error || job.stage_detail}`);
        }
    })
    .catch(err => console.error("Polling error:", err));
}

function applyCompleteVideoResult(res) {
    lastCompletedVideoResult = res;

    const banner = document.getElementById("videoCompleteBanner");
    if (banner) banner.style.display = "flex";

    // 1. Update 5 People Metrics
    const curP = res.current_people ?? res.total_people ?? 0;
    const peakP = res.peak_people ?? curP;
    const avgP = res.average_people !== undefined ? res.average_people : curP;
    const unqP = res.unique_people !== undefined ? res.unique_people : curP;
    const minP = res.min_people !== undefined ? res.min_people : curP;

    document.getElementById("kpiTotalPeople").innerText = curP;
    document.getElementById("kpiPeakPeople").innerText = peakP;
    const avgEl = document.getElementById("kpiAvgPeople");
    if (avgEl) avgEl.innerText = typeof avgP === 'number' ? avgP.toFixed(1) : avgP;
    const unqEl = document.getElementById("kpiUniquePeople");
    if (unqEl) unqEl.innerText = unqP;
    const minEl = document.getElementById("kpiMinPeople");
    if (minEl) minEl.innerText = minP;

    // Overall Risk
    const riskEl = document.getElementById("kpiOverallRisk");
    if (riskEl) {
        riskEl.innerText = Number(res.overall_risk || 0).toFixed(1);
        let rColor = "var(--color-safe)";
        if (res.overall_risk >= 75) rColor = "var(--color-critical)";
        else if (res.overall_risk >= 50) rColor = "var(--color-high)";
        else if (res.overall_risk >= 25) rColor = "var(--color-warning)";
        riskEl.style.color = rColor;
    }
    const riskSub = document.getElementById("kpiOverallRiskSub");
    if (riskSub) riskSub.innerText = res.risk_level || "SAFE";

    // 2. Render Zone Telemetry Cards
    renderZoneCards(res.zones || []);

    // 3. Render Categorized Recommendations & Stable Action
    renderCategorizedRecommendations(res.categorized_actions);
    renderStableAction(res.stable_action);

    // 4. Render Guard Allocations
    if (res.guard_allocation) {
        const ga = res.guard_allocation;
        const totalGuards = ga.total_available_guards ?? ga.total_guards ?? 12;
        const assignedGuards = ga.allocated_guards ?? ga.assigned_guards ?? 0;
        const unallocatedGuards = ga.unallocated_guards ?? ga.unassigned_guards ?? Math.max(0, totalGuards - assignedGuards);

        const kpiG = document.getElementById("kpiGuards");
        if (kpiG) kpiG.innerText = `${assignedGuards} / ${totalGuards}`;
        const kpiGSub = document.getElementById("kpiGuardsSub");
        if (kpiGSub) kpiGSub.innerText = `${unallocatedGuards} Available Reserve`;

        const tabTot = document.getElementById("tabGuardsTotal");
        if (tabTot) tabTot.innerText = totalGuards;
        const tabAlloc = document.getElementById("tabGuardsAllocated");
        if (tabAlloc) tabAlloc.innerText = assignedGuards;
        const tabUnalloc = document.getElementById("tabGuardsUnallocated");
        if (tabUnalloc) tabUnalloc.innerText = unallocatedGuards;

        const reasonEl = document.getElementById("reallocationReasonText");
        if (reasonEl && ga.reallocation_reason) {
            reasonEl.innerText = ga.reallocation_reason;
        }
        renderGuardAllocations(ga.allocations || []);
    }

    // 5. Render Deduplicated Incidents Log
    const incs = (res.incident_summary && res.incident_summary.incidents) ? res.incident_summary.incidents : [];
    lastIncidentsData = incs;
    renderFullAlertsTable(incs);

    // 6. Draw Full Video Risk & Density Timeline
    if (res.risk_timeline && res.risk_timeline.length > 0) {
        timelineData = res.risk_timeline.map(pt => ({
            time: `${Math.round(pt.timestamp_sec)}s`,
            people: pt.people_count,
            risk: pt.overall_risk
        }));
        drawChart();
    }
}

function quickReallocateVideoGuards() {
    const input = document.getElementById("quickReallocateInput") || document.getElementById("tabGuardsPoolInput");
    const guards = input ? parseInt(input.value) || 10 : 10;

    fetch("/api/video/allocate_guards", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ total_guards: guards })
    })
    .then(res => res.json())
    .then(data => {
        if (data.status === "SUCCESS") {
            const ga = data.guard_allocation;
            renderGuardAllocations(ga.allocations || []);
            const totalGuards = ga.total_available_guards ?? ga.total_guards ?? guards;
            const assignedGuards = ga.allocated_guards ?? ga.assigned_guards ?? 0;
            const unallocatedGuards = ga.unallocated_guards ?? ga.unassigned_guards ?? Math.max(0, totalGuards - assignedGuards);

            const kpiG = document.getElementById("kpiGuards");
            if (kpiG) kpiG.innerText = `${assignedGuards} / ${totalGuards}`;
            const kpiGSub = document.getElementById("kpiGuardsSub");
            if (kpiGSub) kpiGSub.innerText = `${unallocatedGuards} Available Reserve`;

            const tabTot = document.getElementById("tabGuardsTotal");
            if (tabTot) tabTot.innerText = totalGuards;
            const tabAlloc = document.getElementById("tabGuardsAllocated");
            if (tabAlloc) tabAlloc.innerText = assignedGuards;
            const tabUnalloc = document.getElementById("tabGuardsUnallocated");
            if (tabUnalloc) tabUnalloc.innerText = unallocatedGuards;

            const reasonEl = document.getElementById("reallocationReasonText");
            if (reasonEl && ga.reallocation_reason) {
                reasonEl.innerText = ga.reallocation_reason;
            }
        }
    });
}

function updateGuardBudgetAction() {
    const input = document.getElementById("tabGuardsPoolInput");
    const guards = input ? parseInt(input.value) || 12 : 12;

    if (videoAnalysisFrozen) {
        quickReallocateVideoGuards();
        return;
    }

    fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ total_guards: guards })
    })
    .then(res => res.json())
    .then(() => {
        const tabTot = document.getElementById("tabGuardsTotal");
        if (tabTot) tabTot.innerText = guards;
    });
}

// Render Guard Allocations Table
function renderGuardAllocations(allocations) {
    const tbody = document.getElementById("guardAllocationsTbody");
    if (!tbody) return;

    if (!allocations || allocations.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" style="text-align:center; color:var(--text-muted);">No guard allocations calculated.</td></tr>`;
        return;
    }

    let html = "";
    allocations.forEach(a => {
        let rClass = "risk-safe";
        if (a.risk_level === "WARNING") rClass = "risk-warning";
        else if (a.risk_level === "HIGH RISK") rClass = "risk-high";
        else if (a.risk_level === "CRITICAL") rClass = "risk-critical";

        html += `
        <tr>
            <td><strong>${a.zone_id}</strong></td>
            <td>${a.zone_name}</td>
            <td><span class="risk-tag ${rClass}">${a.risk_level}</span></td>
            <td>${a.risk_score}</td>
            <td>${a.minimum_guards}</td>
            <td><strong style="color:var(--color-blue-glow);">${a.recommended_guards}</strong></td>
        </tr>
        `;
    });
    tbody.innerHTML = html;
}

// Scrolling Density Canvas Chart
function initChart() {
    chartCanvas = document.getElementById("densityTimelineCanvas");
    if (!chartCanvas) return;
    chartCtx = chartCanvas.getContext("2d");
    resizeCanvas();
    window.addEventListener("resize", resizeCanvas);
}

function resizeCanvas() {
    if (!chartCanvas) return;
    chartCanvas.width = chartCanvas.parentElement.clientWidth;
    chartCanvas.height = 180;
    drawChart();
}

function appendTimelinePoint(people, risk) {
    const now = new Date();
    timelineData.push({
        time: now.toTimeString().split(" ")[0],
        people: people,
        risk: risk
    });
    // Keep last 60 points
    if (timelineData.length > 60) {
        timelineData.shift();
    }
    drawChart();
}

function drawChart() {
    if (!chartCtx || !chartCanvas) return;
    const ctx = chartCtx;
    const w = chartCanvas.width;
    const h = chartCanvas.height;

    // Clear
    ctx.fillStyle = "#111827";
    ctx.fillRect(0, 0, w, h);

    // Draw Grid
    ctx.strokeStyle = "#1F2937";
    ctx.lineWidth = 1;
    for (let y = 30; y < h; y += 35) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
    }

    if (timelineData.length < 2) {
        ctx.fillStyle = "#64748B";
        ctx.font = "12px sans-serif";
        ctx.fillText("Gathering live time-series telemetry...", 20, h / 2);
        return;
    }

    const step = w / Math.max(20, timelineData.length - 1);

    // 1. Draw People Count Line (Blue)
    ctx.strokeStyle = "#3B82F6";
    ctx.lineWidth = 2;
    ctx.beginPath();
    timelineData.forEach((d, i) => {
        const x = i * step;
        const maxP = Math.max(10, ...timelineData.map(t => t.people));
        const y = h - (d.people / maxP) * (h - 40) - 10;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // 2. Draw Risk Score Line (Red / Orange)
    ctx.strokeStyle = "#EF4444";
    ctx.lineWidth = 2;
    ctx.beginPath();
    timelineData.forEach((d, i) => {
        const x = i * step;
        const y = h - (d.risk / 100.0) * (h - 40) - 10;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Legend
    ctx.fillStyle = "#3B82F6";
    ctx.font = "10px sans-serif";
    ctx.fillText("● People Count", 15, 18);
    ctx.fillStyle = "#EF4444";
    ctx.fillText("● Risk Score (0-100)", 110, 18);
}

// -------------------------------------------------------------
// CAMERA CONTROL ACTIONS
// -------------------------------------------------------------

function startCameraAction() {
    const camIndex = document.getElementById("cameraSelect") ? document.getElementById("cameraSelect").value : "0";
    const modalCam = document.getElementById("modalCameraSelect");
    if (modalCam) modalCam.value = camIndex;
    openSetupModal('LIVE');
}

function stopCameraAction() {
    fetch("/api/camera/stop", { method: "POST" })
    .then(res => res.json())
    .then(data => {
        console.log("Camera stopped.");
        reloadVideoFeed();
    });
}

function pauseCameraAction() {
    fetch("/api/camera/pause", { method: "POST" });
}

function resumeCameraAction() {
    fetch("/api/camera/resume", { method: "POST" });
}

function connectStreamAction() {
    const streamUrl = document.getElementById("streamUrlInput").value.trim();
    if (streamUrl) {
        document.getElementById("modalStreamPathInput").value = streamUrl;
    }
    openSetupModal('VIDEO');
}

function reloadVideoFeed() {
    const feed = document.getElementById("liveVideoFeed");
    if (feed) {
        feed.src = `/api/video/feed?t=${Date.now()}`;
    }
}

function loadCameraDevices() {
    fetch("/api/camera/devices")
    .then(res => res.json())
    .then(data => {
        const sel = document.getElementById("cameraSelect");
        const modalSel = document.getElementById("modalCameraSelect");
        if (sel) sel.innerHTML = "";
        if (modalSel) modalSel.innerHTML = "";
        data.devices.forEach(d => {
            if (sel) {
                const opt = document.createElement("option");
                opt.value = d.index;
                opt.innerText = d.name;
                sel.appendChild(opt);
            }
            if (modalSel) {
                const opt2 = document.createElement("option");
                opt2.value = d.index;
                opt2.innerText = d.name;
                modalSel.appendChild(opt2);
            }
        });
    });
}

// -------------------------------------------------------------
// ZONES MANAGEMENT ACTIONS
// -------------------------------------------------------------

function loadZonesList() {
    fetch("/api/live/zones")
    .then(res => res.json())
    .then(zones => {
        const tbody = document.getElementById("zonesManagementTbody");
        if (!tbody) return;

        let html = "";
        zones.forEach(z => {
            html += `
            <tr>
                <td><strong>${z.id}</strong></td>
                <td>${z.name}</td>
                <td>${z.capacity}</td>
                <td>${z.expected_direction}</td>
                <td>${z.minimum_guards}</td>
                <td>
                    <button class="btn btn-secondary" style="padding:4px 8px; font-size:0.75rem;" onclick="deleteZoneAction('${z.id}')">🗑️ Delete</button>
                </td>
            </tr>
            `;
        });
        tbody.innerHTML = html;
    });
}

function saveZoneForm() {
    const zid = document.getElementById("zoneFormId").value;
    const name = document.getElementById("zoneFormName").value;
    const cap = parseInt(document.getElementById("zoneFormCap").value);
    const dir = document.getElementById("zoneFormDir").value;
    const minG = parseInt(document.getElementById("zoneFormMinGuards").value);
    const x1 = parseFloat(document.getElementById("zoneFormX1").value);
    const y1 = parseFloat(document.getElementById("zoneFormY1").value);
    const x2 = parseFloat(document.getElementById("zoneFormX2").value);
    const y2 = parseFloat(document.getElementById("zoneFormY2").value);

    fetch("/api/zones", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
            id: zid,
            name: name,
            capacity: cap,
            expected_direction: dir,
            minimum_guards: minG,
            x1: x1, y1: y1, x2: x2, y2: y2
        })
    })
    .then(res => res.json())
    .then(data => {
        alert(`Zone ${zid} saved successfully!`);
        loadZonesList();
    });
}

function deleteZoneAction(zid) {
    if (!confirm(`Are you sure you want to delete Zone ${zid}?`)) return;
    fetch(`/api/zones/${zid}`, { method: "DELETE" })
    .then(() => loadZonesList());
}

// -------------------------------------------------------------
// SETTINGS & ANALYTICS ACTIONS
// -------------------------------------------------------------

function loadSettings() {
    fetch("/api/settings")
    .then(res => res.json())
    .then(data => {
        document.getElementById("confSlider").value = data.confidence;
        document.getElementById("confSliderVal").innerText = data.confidence;
        document.getElementById("guardsInput").value = data.total_guards;
    });
}

function saveSettingsAction() {
    const conf = parseFloat(document.getElementById("confSlider").value);
    const guards = parseInt(document.getElementById("guardsInput").value);

    fetch("/api/settings", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
            confidence: conf,
            total_guards: guards
        })
    })
    .then(res => res.json())
    .then(() => alert("System settings updated successfully!"));
}

function loadSessionReport() {
    const container = document.getElementById("sessionReportDetails");
    if (!container) return;

    if (lastCompletedVideoResult) {
        const res = lastCompletedVideoResult;
        container.innerHTML = `
        <div style="background:#111827; border:1px solid #374151; padding:16px; border-radius:8px; margin-bottom:16px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <h4 style="color:#10B981; margin:0;">✓ COMPLETE VIDEO FILE EVALUATION REPORT</h4>
                <span style="font-size:0.75rem; color:var(--text-muted);">${res.video_path || ''}</span>
            </div>
            <div class="kpi-grid" style="margin-top:14px;">
                <div class="kpi-card">
                    <div class="kpi-title">Duration</div>
                    <div class="kpi-value">${res.duration_str || '00:00'}</div>
                    <div class="kpi-sub">${res.total_frames || 0} frames analyzed</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Current / Final People</div>
                    <div class="kpi-value">${res.current_people ?? res.total_people ?? 0}</div>
                    <div class="kpi-sub" style="color:var(--color-safe);">Active Count</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Peak People</div>
                    <div class="kpi-value">${res.peak_people ?? 0}</div>
                    <div class="kpi-sub" style="color:var(--color-blue-glow);">Highest Recorded</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Average People</div>
                    <div class="kpi-value">${res.average_people ?? 0}</div>
                    <div class="kpi-sub">Mean Across Video</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Unique Tracked</div>
                    <div class="kpi-value">${res.unique_people ?? 0}</div>
                    <div class="kpi-sub" style="color:#A78BFA;">ByteTrack IDs</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Minimum People</div>
                    <div class="kpi-value">${res.min_people ?? 0}</div>
                    <div class="kpi-sub">Lowest Recorded</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Peak Risk</div>
                    <div class="kpi-value" style="color:${res.overall_risk >= 50 ? 'var(--color-critical)' : 'var(--color-safe)'};">${Number(res.overall_risk || 0).toFixed(1)}</div>
                    <div class="kpi-sub">${res.risk_level || 'SAFE'}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Total Incidents</div>
                    <div class="kpi-value">${(res.incident_summary && res.incident_summary.incidents) ? res.incident_summary.incidents.length : 0}</div>
                    <div class="kpi-sub" style="color:var(--color-warning);">Deduplicated</div>
                </div>
            </div>
        </div>
        `;
        return;
    }

    fetch("/api/session/report")
    .then(res => res.json())
    .then(data => {
        if (!data.session_id) {
            container.innerHTML = `<div style="color:var(--text-muted);">No active or recorded session found.</div>`;
            return;
        }

        container.innerHTML = `
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-title">Session ID</div>
                <div style="font-size:1.1rem; font-weight:700; color:var(--color-blue-glow); margin-top:4px;">${data.session_id}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Duration</div>
                <div class="kpi-value">${data.duration_str}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Peak Crowd</div>
                <div class="kpi-value">${data.peak_people}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Average Crowd</div>
                <div class="kpi-value">${data.average_people || data.peak_people}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Peak Risk</div>
                <div class="kpi-value" style="color:var(--color-critical);">${data.peak_risk}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Critical Events</div>
                <div class="kpi-value">${data.critical_events}</div>
            </div>
        </div>
        `;
    });
}

// -------------------------------------------------------------
// DYNAMIC VIDEO ANALYSIS & GUARD SETUP WIZARD
// -------------------------------------------------------------

let setupCurrentSourceType = "LIVE"; // "LIVE", "UPLOAD", "URL"
let setupUploadedFilePath = "";
let modalDiscoveredZones = [];

function openSetupModal(preferredType = "LIVE") {
    const modal = document.getElementById("sessionSetupModal");
    if (!modal) return;
    modal.style.display = "flex";
    
    // Reset previous analysis view
    document.getElementById("setupAnalysisResults").style.display = "none";
    document.getElementById("analysisLoadingSpinner").style.display = "none";
    document.getElementById("discoveredZonePreviewImg").style.display = "none";
    document.getElementById("modalDiscoveredZonesTbody").innerHTML = "";

    switchSetupSourceType(preferredType === "VIDEO" ? "UPLOAD" : "LIVE");
}

function closeSetupModal() {
    const modal = document.getElementById("sessionSetupModal");
    if (modal) modal.style.display = "none";
}

function switchSetupSourceType(type) {
    setupCurrentSourceType = type;
    const btnLive = document.getElementById("btnSourceLive");
    const btnUpload = document.getElementById("btnSourceUpload");
    const btnUrl = document.getElementById("btnSourceUrl");
    if (btnLive) btnLive.classList.toggle("active", type === "LIVE");
    if (btnUpload) btnUpload.classList.toggle("active", type === "UPLOAD");
    if (btnUrl) btnUrl.classList.toggle("active", type === "URL");

    const liveBox = document.getElementById("sourceLiveControls");
    const uploadBox = document.getElementById("sourceUploadControls");
    const urlBox = document.getElementById("sourceUrlControls");
    if (liveBox) liveBox.style.display = (type === "LIVE") ? "block" : "none";
    if (uploadBox) uploadBox.style.display = (type === "UPLOAD") ? "block" : "none";
    if (urlBox) urlBox.style.display = (type === "URL") ? "block" : "none";
}

function handleModalFileUpload(input) {
    if (!input.files || input.files.length === 0) return;
    const file = input.files[0];
    const statusEl = document.getElementById("uploadStatusText");
    statusEl.innerHTML = `<span style="color:#60A5FA;">Uploading ${file.name}...</span>`;

    const formData = new FormData();
    formData.append("file", file);

    fetch("/api/video/upload", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        if (data.status === "SUCCESS") {
            setupUploadedFilePath = data.file_path;
            statusEl.innerHTML = `<span style="color:#10B981;">✓ Video file loaded: <strong>${data.file_name}</strong></span>`;
        } else {
            statusEl.innerHTML = `<span style="color:#EF4444;">Upload failed: ${data.detail || data.message}</span>`;
        }
    })
    .catch(err => {
        statusEl.innerHTML = `<span style="color:#EF4444;">Upload error: ${err}</span>`;
    });
}

function runVideoAnalysis() {
    let source = "0";
    let sourceType = "LIVE";

    if (setupCurrentSourceType === "LIVE") {
        source = document.getElementById("modalCameraSelect").value || "0";
        sourceType = "LIVE";
    } else if (setupCurrentSourceType === "UPLOAD") {
        if (!setupUploadedFilePath) {
            alert("Please choose and upload a video file first.");
            return;
        }
        source = setupUploadedFilePath;
        sourceType = "VIDEO";
    } else {
        const streamVal = document.getElementById("modalStreamPathInput").value.trim();
        if (!streamVal) {
            alert("Please enter a video file path or RTSP URL.");
            return;
        }
        source = streamVal;
        sourceType = "VIDEO";
    }

    const btn = document.getElementById("btnRunAnalysis");
    const spinner = document.getElementById("analysisLoadingSpinner");
    btn.disabled = true;
    spinner.style.display = "inline";

    fetch("/api/video/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            source: source,
            source_type: sourceType,
            sample_count: 6
        })
    })
    .then(res => res.json())
    .then(data => {
        btn.disabled = false;
        spinner.style.display = "none";

        if (!data.success) {
            alert(`Video Analysis Failed: ${data.error || "Could not read frames from video source."}`);
            return;
        }

        // Show Results
        document.getElementById("setupAnalysisResults").style.display = "block";
        document.getElementById("detectedPeopleCountText").innerText = data.detected_people;
        document.getElementById("detectedClustersCountText").innerText = data.zones_count;

        const previewImg = document.getElementById("discoveredZonePreviewImg");
        if (data.preview_image) {
            previewImg.src = data.preview_image;
            previewImg.style.display = "inline-block";
        } else {
            previewImg.style.display = "none";
        }

        modalDiscoveredZones = data.zones || [];
        renderDiscoveredZonesTable(modalDiscoveredZones);
    })
    .catch(err => {
        btn.disabled = false;
        spinner.style.display = "none";
        alert(`Analysis Error: ${err}`);
    });
}

function renderDiscoveredZonesTable(zones) {
    const tbody = document.getElementById("modalDiscoveredZonesTbody");
    if (!tbody) return;

    let html = "";
    zones.forEach((z, idx) => {
        html += `
        <tr data-zone-idx="${idx}">
            <td><strong>${z.id}</strong></td>
            <td>
                <input type="text" class="form-input zone-name-input" value="${z.name}" style="width:100%; min-width:180px;">
            </td>
            <td>
                <input type="number" class="form-input zone-cap-input" value="${z.capacity}" min="10" max="1000" style="width:75px;">
            </td>
            <td>
                <select class="form-select zone-dir-select">
                    <option value="RIGHT" ${z.expected_direction === 'RIGHT' ? 'selected' : ''}>RIGHT</option>
                    <option value="LEFT" ${z.expected_direction === 'LEFT' ? 'selected' : ''}>LEFT</option>
                    <option value="UP" ${z.expected_direction === 'UP' ? 'selected' : ''}>UP</option>
                    <option value="DOWN" ${z.expected_direction === 'DOWN' ? 'selected' : ''}>DOWN</option>
                </select>
            </td>
            <td>
                <input type="number" class="form-input zone-ming-input" value="${z.minimum_guards || 1}" min="1" max="20" style="width:60px;">
            </td>
            <td>
                <button class="btn btn-secondary" style="padding:2px 8px; font-size:0.75rem;" onclick="removeModalZone(${idx})">✕</button>
            </td>
        </tr>
        `;
    });
    tbody.innerHTML = html;
}

function removeModalZone(idx) {
    modalDiscoveredZones.splice(idx, 1);
    renderDiscoveredZonesTable(modalDiscoveredZones);
}

function addCustomZoneToModal() {
    const nextIdx = modalDiscoveredZones.length + 1;
    modalDiscoveredZones.push({
        id: `ZONE_${nextIdx}`,
        name: `Sector ${nextIdx} Corridor`,
        capacity: 100,
        area: 100.0,
        expected_direction: "RIGHT",
        minimum_guards: 1,
        priority: 2,
        x1: 50, y1: 50, x2: 400, y2: 350,
        polygon: [[50, 50], [400, 50], [400, 350], [50, 350]]
    });
    renderDiscoveredZonesTable(modalDiscoveredZones);
}

function confirmAndStartSessionAction() {
    // 1. Gather configured zones from the table
    const rows = document.querySelectorAll("#modalDiscoveredZonesTbody tr");
    const configuredZones = [];

    rows.forEach((row, idx) => {
        const baseZone = modalDiscoveredZones[idx] || {};
        const nameInput = row.querySelector(".zone-name-input");
        const capInput = row.querySelector(".zone-cap-input");
        const dirSelect = row.querySelector(".zone-dir-select");
        const minGInput = row.querySelector(".zone-ming-input");

        configuredZones.push({
            id: baseZone.id || `ZONE_${idx+1}`,
            name: nameInput ? nameInput.value.trim() : (baseZone.name || `Zone ${idx+1}`),
            capacity: capInput ? parseInt(capInput.value) || 100 : 100,
            area: baseZone.area || 100.0,
            expected_direction: dirSelect ? dirSelect.value : "RIGHT",
            minimum_guards: minGInput ? parseInt(minGInput.value) || 1 : 1,
            priority: baseZone.priority || 2,
            polygon: baseZone.polygon || [[0, 0], [640, 0], [640, 480], [0, 480]],
            x1: baseZone.x1 || 0,
            y1: baseZone.y1 || 0,
            x2: baseZone.x2 || 640,
            y2: baseZone.y2 || 480
        });
    });

    if (configuredZones.length === 0) {
        alert("Please define at least one zone before starting monitoring.");
        return;
    }

    // 2. Read Admin's Available Security Guards Budget
    const guardsInput = document.getElementById("modalAvailableGuardsInput");
    const totalGuards = guardsInput ? parseInt(guardsInput.value) || 12 : 12;

    // 3. Determine Source
    let source = "0";
    let sourceType = "LIVE";
    if (setupCurrentSourceType === "LIVE") {
        source = document.getElementById("modalCameraSelect").value || "0";
        sourceType = "LIVE";
    } else if (setupCurrentSourceType === "UPLOAD") {
        source = setupUploadedFilePath;
        sourceType = "VIDEO";
    } else {
        source = document.getElementById("modalStreamPathInput").value.trim();
        sourceType = "VIDEO";
    }

    const btn = document.getElementById("btnConfirmAndStart");
    btn.disabled = true;
    btn.innerText = "INITIALIZING MONITORING...";

    fetch("/api/session/start_configured", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            source: source,
            source_type: sourceType,
            total_guards: totalGuards,
            zones: configuredZones
        })
    })
    .then(res => res.json())
    .then(data => {
        btn.disabled = false;
        btn.innerText = "🚀 CONFIRM & START REAL-TIME MONITORING";

        if (data.status === "SUCCESS") {
            closeSetupModal();
            timelineData = [];
            reloadVideoFeed();
            loadZonesList();
            alert(`✓ Monitoring session activated with ${totalGuards} guards across ${configuredZones.length} dynamic sectors!`);
        } else {
            alert(`Failed to start session: ${data.detail || data.message}`);
        }
    })
    .catch(err => {
        btn.disabled = false;
        btn.innerText = "🚀 CONFIRM & START REAL-TIME MONITORING";
        alert(`Error: ${err}`);
    });
}
