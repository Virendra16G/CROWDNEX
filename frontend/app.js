// CrowdNex Real-Time Control Center WebSocket & UI Client

// Automatic CSRF header injection + 401 redirect for authenticated API calls
(function () {
    function getCookie(name) {
        const prefix = name + "=";
        const parts = (document.cookie || "").split(";");
        for (let i = 0; i < parts.length; i++) {
            const c = parts[i].trim();
            if (c.startsWith(prefix)) return decodeURIComponent(c.substring(prefix.length));
        }
        return "";
    }
    const origFetch = window.fetch.bind(window);
    window.fetch = function (input, init) {
        const opts = Object.assign({}, init || {});
        const method = String(opts.method || "GET").toUpperCase();
        opts.credentials = opts.credentials || "same-origin";
        if (method === "POST" || method === "PUT" || method === "PATCH" || method === "DELETE") {
            const csrf = getCookie("crowdnex_csrf");
            if (csrf) {
                const hdrs = new Headers(opts.headers || {});
                if (!hdrs.has("X-CSRF-Token")) hdrs.set("X-CSRF-Token", csrf);
                opts.headers = hdrs;
            }
        }
        return origFetch(input, opts).then(res => {
            if (res.status === 401 && !String(input).includes("/api/auth/")) {
                window.location.href = "/login";
            }
            return res;
        });
    };
})();

function logoutAction() {
    fetch("/api/auth/logout", { method: "POST" })
        .then(() => { window.location.href = "/login"; })
        .catch(() => { window.location.href = "/login"; });
}

document.addEventListener("DOMContentLoaded", () => {
    fetch("/api/auth/me")
        .then(r => r.json())
        .then(data => {
            if (!data || !data.authenticated) {
                window.location.href = "/login";
                return;
            }
            const badge = document.getElementById("authAdminBadge");
            if (badge && data.user) {
                badge.innerText = data.user.username || data.user.email || "Admin";
            }
        })
        .catch(() => {});
});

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
let currentDispatchFilter = "ALL";
let lastIncidentsData = [];
let lastCompletedVideoResult = null;
let lastGuardDispatchData = null;

// Canvas Chart & Heatmap State
let chartCanvas = null;
let chartCtx = null;
let heatmapCanvas = null;
let heatmapCtx = null;
let lastHeatmapData = null;
window.lastHeatmapData = null;
let videoHeatmapOverlayEnabled = false;

// Security & Payload Normalization Helpers
function escapeHtml(val) {
    if (val === null || val === undefined) return "";
    return String(val)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function safeNum(val, fallback = 0) {
    const n = Number(val);
    return Number.isFinite(n) ? n : fallback;
}

function normalizeZone(raw) {
    const z = raw || {};
    const zoneId = z.zone_id || z.id || "ZONE";
    const zoneName = z.zone_name || z.name || zoneId;
    const capacity = Math.max(1, Math.round(safeNum(z.capacity, 100)));
    const peopleCount = Math.max(0, Math.round(safeNum(z.people_count ?? z.current_people ?? z.peak_people, 0)));
    const utilization = safeNum(z.utilization ?? z.peak_utilization, Math.round((peopleCount / capacity) * 1000) / 10);
    const densityScore = safeNum(z.density_score, Math.min(100, utilization));
    const densityChangeScore = safeNum(z.density_change_score, 0);
    const movementScore = safeNum(z.movement_score ?? z.movement_speed, 0);
    const counterflowRatio = safeNum(z.counterflow_ratio, safeNum(z.counterflow_score, 0) / 100);
    const abnormalScore = safeNum(z.abnormal_movement_score ?? z.abnormal_score, 0);
    const riskScore = safeNum(z.risk_score, 0);
    const riskLevel = z.risk_level || "SAFE";
    const assignedGuards = safeNum(z.assigned_guards ?? z.recommended_guards, 0);
    const primaryReason = z.primary_reason || z.allocation_reason || "Zone telemetry within normal limits.";
    const expectedDirection = z.expected_direction || "RIGHT";
    const densityPpm2 = safeNum(z.density_ppm2, 0);

    return {
        zone_id: zoneId,
        zone_name: zoneName,
        capacity,
        people_count: peopleCount,
        utilization: Math.round(utilization * 10) / 10,
        density_score: Math.round(densityScore * 10) / 10,
        density_change_score: Math.round(densityChangeScore * 10) / 10,
        movement_score: Math.round(movementScore * 10) / 10,
        counterflow_ratio: counterflowRatio,
        abnormal_movement_score: Math.round(abnormalScore * 10) / 10,
        risk_score: Math.round(riskScore * 10) / 10,
        risk_level: riskLevel,
        assigned_guards: assignedGuards,
        primary_reason: primaryReason,
        expected_direction: expectedDirection,
        density_ppm2: Math.round(densityPpm2 * 100) / 100
    };
}

function normalizeIncident(raw) {
    const inc = raw || {};
    const startStr = inc.start_time_str || inc.start_time || inc.time_str || "00:00";
    const endStr = inc.end_time_str || inc.end_time || startStr;
    const status = inc.status || "RECORDED";
    const durStr = inc.duration_str || (inc.duration_sec !== undefined ? `${inc.duration_sec}s` : "1s");
    return {
        id: inc.id || 0,
        severity: inc.severity || "WARNING",
        zone_id: inc.zone_id || inc.zone || "ALL",
        title: inc.title || inc.event_type || inc.alert_type || "Incident",
        message: inc.message || inc.reason || "",
        duration_str: durStr,
        start_time_str: startStr,
        end_time_str: endStr,
        peak_value: inc.peak_value || inc.peak_val || (inc.risk_score !== undefined ? `Risk ${Math.round(inc.risk_score)}/100` : "-"),
        status
    };
}

function normalizeTimelinePoint(pt) {
    const p = pt || {};
    const tSec = safeNum(p.time_sec ?? p.timestamp_sec, 0);
    return {
        time: p.time_str || `${Math.round(tSec)}s`,
        people: safeNum(p.people ?? p.people_count, 0),
        risk: safeNum(p.risk_score ?? p.overall_risk, 0)
    };
}

function priorityColor(priority) {
    const p = String(priority || "").toUpperCase();
    if (p === "IMMEDIATE" || p === "URGENT" || p === "CRITICAL") return "var(--color-critical)";
    if (p === "HIGH PRIORITY" || p === "HIGH") return "var(--color-high)";
    if (p === "MONITORING" || p === "NORMAL" || p === "SAFE") return "var(--color-safe)";
    return "var(--color-blue)";
}

// Initialize on DOM load
document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initClock();
    initNavigation();
    initModeSelector();
    initChart();
    loadCameraDevices();
    loadZonesList();
    loadSettings();
    loadGuardDispatchStatus();
    loadLiveHeatmapStatus();
    connectWebSocket();

    // Delegated listener for Zone Deletion buttons (prevents XSS / quote escaping bugs)
    const zonesTbody = document.getElementById("zonesManagementTbody");
    if (zonesTbody) {
        zonesTbody.addEventListener("click", (evt) => {
            const btn = evt.target.closest(".btn-delete-zone");
            if (btn && btn.dataset.zoneId !== undefined) {
                deleteZoneAction(btn.dataset.zoneId);
            }
        });
    }

    // Delegated listeners for Guard Dispatch & Quick Zone Dispatch buttons
    const dispatchTbody = document.getElementById("guardDispatchTbody");
    if (dispatchTbody) {
        dispatchTbody.addEventListener("click", (evt) => {
            const btn = evt.target.closest("[data-dispatch-action]");
            if (!btn) return;
            const action = btn.dataset.dispatchAction;
            const aid = btn.dataset.assignmentId;
            if (!aid) return;
            if (action === "ack") {
                acknowledgeDispatchAction(aid);
            } else if (action === "status" && btn.dataset.nextStatus) {
                updateDispatchStatusAction(aid, btn.dataset.nextStatus);
            }
        });
    }

    const allocTbody = document.getElementById("guardAllocationsTbody");
    if (allocTbody) {
        allocTbody.addEventListener("click", (evt) => {
            const btn = evt.target.closest(".btn-quick-dispatch");
            if (btn && btn.dataset.zoneId) {
                dispatchGuardAction(btn.dataset.zoneId);
            }
        });
    }
});

// White / Dark Theme Switcher
function applyTheme(theme) {
    if (typeof window.applyCrowdNexTheme === "function") {
        return window.applyCrowdNexTheme(theme);
    }
    const resolved = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", resolved);
    try { localStorage.setItem("crowdnex-theme", resolved); } catch (e) {}
    const lightBtn = document.getElementById("themeLightBtn");
    const darkBtn = document.getElementById("themeDarkBtn");
    if (lightBtn) lightBtn.classList.toggle("active", resolved === "light");
    if (darkBtn) darkBtn.classList.toggle("active", resolved === "dark");
    if (typeof drawChart === "function") drawChart();
    return resolved;
}

function initTheme() {
    let saved = document.documentElement.getAttribute("data-theme") || "dark";
    try {
        const stored = localStorage.getItem("crowdnex-theme");
        if (stored === "light" || stored === "dark") saved = stored;
    } catch (e) {}
    applyTheme(saved);
}

// Real-Time System Clock
function initClock() {
    const clockEl = document.getElementById("systemClock");
    if (!clockEl) return;
    const update = () => {
        const now = new Date();
        clockEl.innerText = now.toTimeString().split(" ")[0];
    };
    update();
    setInterval(update, 1000);
}

// Manage single active MJPEG stream between Dashboard & Live Tab
function syncActiveVideoFeed(tabName) {
    const dashFeed = document.getElementById("liveVideoFeed");
    const tabFeed = document.getElementById("liveTabVideoFeed");
    const stamp = Date.now();
    if (tabName === "live") {
        if (dashFeed) dashFeed.removeAttribute("src");
        if (tabFeed) tabFeed.src = `/api/video/feed?t=${stamp}`;
    } else {
        if (tabFeed) tabFeed.removeAttribute("src");
        if (dashFeed && (!dashFeed.getAttribute("src"))) {
            dashFeed.src = `/api/video/feed?t=${stamp}`;
        }
    }
}

const TAB_TITLES = {
    dashboard: "Operations Overview",
    live: "Live Surveillance Stream",
    facility: "Zones Setup",
    zones: "Zone Telemetry Diagnostics",
    alerts: "Incident Audit Log",
    recommendations: "Tactical Action Plan",
    guards: "Security Guard Allocation",
    analytics: "Session Analytics & Reports",
    settings: "System Settings"
};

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

            const pageHeading = document.querySelector(".page-title-group h1");
            if (pageHeading && TAB_TITLES[targetTab]) {
                pageHeading.innerText = TAB_TITLES[targetTab];
            }

            syncActiveVideoFeed(targetTab);

            if (targetTab === "analytics") {
                loadSessionReport();
            } else if (targetTab === "guards") {
                loadGuardDispatchStatus();
            }
        });
    });
}

// Operating Mode Selector
function initModeSelector() {
    const pills = document.querySelectorAll(".mode-pill");
    pills.forEach(pill => {
        pill.addEventListener("click", () => {
            const prevMode = currentMode;
            pills.forEach(p => p.classList.remove("active"));
            pill.classList.add("active");
            const selectedMode = pill.dataset.mode;
            currentMode = selectedMode;
            
            const badge = document.getElementById("activeModeBadge");
            if (badge) badge.innerText = `● ${selectedMode}`;

            const liveControls = document.getElementById("liveControlsRow");
            const videoControls = document.getElementById("videoFileControlsRow");
            
            if (selectedMode === "LIVE CAMERA") {
                if (liveControls) liveControls.style.display = "flex";
                if (videoControls) videoControls.style.display = "none";
                if (prevMode === "DEMO SIMULATION") {
                    fetch("/api/camera/stop", { method: "POST" }).then(() => reloadVideoFeed());
                }
                videoAnalysisFrozen = false;
            } else if (selectedMode === "VIDEO FILE") {
                if (liveControls) liveControls.style.display = "none";
                if (videoControls) videoControls.style.display = "flex";
                if (prevMode === "DEMO SIMULATION") {
                    fetch("/api/camera/stop", { method: "POST" }).then(() => reloadVideoFeed());
                }
            } else {
                if (liveControls) liveControls.style.display = "none";
                if (videoControls) videoControls.style.display = "none";
                videoAnalysisFrozen = false;
                const banner = document.getElementById("videoCompleteBanner");
                if (banner) banner.style.display = "none";
                // Activate Demo mode directly
                fetch("/api/camera/start", {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({ source: "DEMO", source_type: "DEMO" })
                }).then(() => reloadVideoFeed());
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

    const st = String(status || "CONNECTING").toUpperCase();
    badge.className = "live-badge";
    if (st === "LIVE") {
        badge.classList.add("badge-live");
        badge.innerHTML = "● LIVE";
    } else if (st === "PAUSED") {
        badge.classList.add("badge-paused");
        badge.innerHTML = "Ⅱ PAUSED";
    } else if (st === "STOPPED") {
        badge.classList.add("badge-stopped");
        badge.innerHTML = "■ STOPPED";
    } else if (st === "COMPLETED") {
        badge.classList.add("badge-completed");
        badge.innerHTML = "✓ COMPLETED";
    } else if (st === "DISCONNECTED") {
        badge.classList.add("badge-stopped");
        badge.innerHTML = "○ DISCONNECTED";
    } else if (st === "ERROR") {
        badge.classList.add("badge-error");
        badge.innerHTML = "⚠ ERROR";
    } else {
        badge.classList.add("badge-connecting");
        badge.innerHTML = "◌ CONNECTING";
    }
}

// Main State Update Handler (Called on every WebSocket frame)
function handleLiveStateUpdate(data) {
    if (!data) return;

    // If complete video analysis has finalized, freeze dashboard view until a new session starts
    if (videoAnalysisFrozen) {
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
        applyGuardAllocationState(data.guard_allocation);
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

    // 5. Update Zone Telemetry Cards & Tab 4 Deep-Dive Diagnostics
    renderZoneCards(data.zones || []);
    renderZonesDeepDive(data.zones || []);

    // 6. Update Live Density & Timeline Chart + Crowd Heatmap
    if (data.total_people !== undefined && data.overall_risk !== undefined) {
        appendTimelinePoint(data.total_people, data.overall_risk);
    }
    if (data.heatmap) {
        drawCrowdHeatmap(data.heatmap);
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

    // 9. Update Guard Allocations & Smart Dispatch
    if (data.guard_allocation) {
        renderGuardAllocations(data.guard_allocation.allocations || []);
        renderGuardDispatchPanel(data.guard_allocation);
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
    zones.forEach(rawZ => {
        const z = normalizeZone(rawZ);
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
                <h4>${escapeHtml(z.zone_name)} (${escapeHtml(z.zone_id)})</h4>
                <span class="risk-tag ${riskClass}">${escapeHtml(z.risk_level)}</span>
            </div>
            <div class="utilization-bar-bg">
                <div class="utilization-bar-fill" style="width: ${Math.min(100, Math.max(0, z.utilization))}%; background: ${barColor};"></div>
            </div>
            <div class="zone-details-grid">
                <div>People: <strong>${z.people_count} / ${z.capacity}</strong></div>
                <div>Utilization: <strong>${z.utilization}%</strong></div>
                <div>Risk Score: <strong>${z.risk_score}/100</strong></div>
                <div>Motion Score: <strong>${z.movement_score}/100</strong></div>
                <div>Counter-Flow: <strong>${Math.round(z.counterflow_ratio * 100)}%</strong></div>
                <div>Assigned Guards: <strong style="color:var(--tone-emerald);">${z.assigned_guards}</strong></div>
            </div>
            <div style="font-size:0.75rem; color:var(--text-muted); margin-top:6px; font-style:italic;">
                ${escapeHtml(z.primary_reason)}
            </div>
        </div>
        `;
    });
    container.innerHTML = html;
}

// Render Tab 4 Deep-Dive Zone Telemetry
function renderZonesDeepDive(zones) {
    const container = document.getElementById("zonesDeepDiveContainer");
    if (!container) return;

    if (!zones || zones.length === 0) {
        container.innerHTML = `<div style="color:var(--text-muted); font-size:0.85rem; padding:12px;">No zone telemetry available yet. Start LIVE, DEMO, or VIDEO analysis to inspect deep-dive metrics.</div>`;
        return;
    }

    let html = `<div class="zones-deep-dive-grid">`;
    zones.forEach(rawZ => {
        const z = normalizeZone(rawZ);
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
                <h4>${escapeHtml(z.zone_name)} <span style="color:var(--text-muted); font-weight:500;">(${escapeHtml(z.zone_id)})</span></h4>
                <span class="risk-tag ${riskClass}">${escapeHtml(z.risk_level)}</span>
            </div>
            <div class="utilization-bar-bg">
                <div class="utilization-bar-fill" style="width: ${Math.min(100, Math.max(0, z.utilization))}%; background: ${barColor};"></div>
            </div>
            <div class="zone-details-grid">
                <div>Occupancy: <strong>${z.people_count} / ${z.capacity}</strong></div>
                <div>Utilization: <strong>${z.utilization}%</strong></div>
                <div>Density: <strong>${z.density_ppm2} ppl/m²</strong></div>
                <div>Density Score: <strong>${z.density_score}/100</strong></div>
                <div>Influx Score: <strong>${z.density_change_score}/100</strong></div>
                <div>Motion Score: <strong>${z.movement_score}/100</strong></div>
                <div>Counter-Flow: <strong>${Math.round(z.counterflow_ratio * 100)}%</strong></div>
                <div>Turbulence: <strong>${z.abnormal_movement_score}/100</strong></div>
                <div>Guards Posted: <strong>${z.assigned_guards}</strong></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:var(--text-sub); margin-top:8px;">
                <span>Flow Dir: <strong>${escapeHtml(z.expected_direction)}</strong></span>
                <span>Risk: <strong>${z.risk_score}/100</strong></span>
            </div>
            <div style="font-size:0.75rem; color:var(--text-muted); margin-top:6px; font-style:italic;">
                ${escapeHtml(z.primary_reason)}
            </div>
        </div>
        `;
    });
    html += `</div>`;
    container.innerHTML = html;
}

// Render Live Alerts List
function renderAlerts(alerts) {
    const container = document.getElementById("liveAlertsList");
    if (!container) return;

    const realAlerts = (alerts || []).filter(a => String(a.severity || "").toUpperCase() !== "INFORMATION");
    if (realAlerts.length === 0) {
        container.innerHTML = `<div style="color:var(--color-safe); font-size:0.85rem; padding:10px;">✅ No active safety alerts. All zones operating within normal limits.</div>`;
        return;
    }

    let html = "";
    realAlerts.forEach(a => {
        const sev = String(a.severity || "WARNING").toUpperCase();
        let typeClass = "warn";
        if (sev === "CRITICAL") typeClass = "crit";
        else if (sev === "HIGH RISK") typeClass = "high";
        const statusText = String(a.status || "ACTIVE").toLowerCase();

        html += `
        <div class="alert-item ${typeClass}">
            <div class="alert-text">
                <h5>[${escapeHtml(sev)}] ${escapeHtml(a.zone_id)}: ${escapeHtml(a.alert_type || a.event_type || "ALERT")}</h5>
                <p>${escapeHtml(a.message || a.reason || "")}</p>
            </div>
            <div style="text-align:right;">
                <span class="alert-badge">${escapeHtml(a.duration_str || "1s")} ${escapeHtml(statusText)}</span>
                <div style="font-size:0.7rem; color:var(--text-sub); margin-top:4px;">${escapeHtml(a.time_str || a.start_time || "")}</div>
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
        const pColor = priorityColor(r.priority);

        html += `
        <div style="background:var(--bg-subsurface); border:1px solid var(--border-subtle); border-left:4px solid ${pColor}; padding:10px 12px; border-radius:6px; margin-bottom:8px;">
            <div style="font-weight:700; font-size:0.85rem; color:var(--text-main);">${escapeHtml(r.action)}</div>
            <div style="font-size:0.75rem; color:var(--text-muted); margin-top:2px;">${escapeHtml(r.reason)}</div>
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
    const pColor = priorityColor(action.priority);
    prioEl.style.color = pColor;
    box.style.borderLeftColor = pColor;

    document.getElementById("stableActionZone").innerText = action.zone_id || action.zone || "FACILITY";
    document.getElementById("stableActionActiveTime").innerText = action.duration_str ? `${action.duration_str} (Since ${action.start_time_str})` : "Active";
}

// Render 4-Categorized Recommendations Plan
function renderCategorizedRecommendations(cats) {
    if (!cats) return;

    const renderTier = (containerId, items, emptyText) => {
        const el = document.getElementById(containerId);
        if (!el) return;
        if (!items || items.length === 0) {
            el.innerHTML = `<div style="font-size:0.8rem; color:var(--text-muted); padding:6px 12px;">${escapeHtml(emptyText)}</div>`;
            return;
        }
        let html = "";
        items.forEach(item => {
            const zLabel = item.zone_id || item.zone || "FACILITY";
            html += `
            <div class="rec-tier-card">
                <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                    <div style="font-weight:700; font-size:0.85rem; color:var(--text-main);">${escapeHtml(item.action)}</div>
                    <span style="font-size:0.7rem; background:var(--bg-elevated); border:1px solid var(--border-subtle); padding:2px 6px; border-radius:4px; color:var(--tone-blue);">${escapeHtml(zLabel)}</span>
                </div>
                <div style="font-size:0.75rem; color:var(--text-muted); margin-top:4px;">${escapeHtml(item.reason)}</div>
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
            <td style="font-family:monospace; color:var(--color-blue-glow);">${escapeHtml(h.timestamp)}</td>
            <td style="color:var(--text-muted);">${escapeHtml(h.previous_action)}</td>
            <td style="font-weight:700; color:var(--text-main);">${escapeHtml(h.new_action)}</td>
            <td style="font-size:0.75rem; color:var(--text-sub);">${escapeHtml(h.reason)}</td>
        </tr>
        `;
    });
    tbody.innerHTML = html;
}

// Render Live Alerts Into Full Alerts Table (Tab 5)
function renderLiveAlertsIntoFullTable(alerts) {
    const incidents = (alerts || []).map(a => {
        const norm = normalizeIncident(a);
        const st = a.status || "ACTIVE";
        return {
            ...norm,
            status: st,
            end_time_str: st === "ACTIVE" ? "Ongoing" : (a.end_time_str || a.end_time || norm.start_time_str)
        };
    });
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

    const normalizedList = (incidents || []).map(normalizeIncident);
    if (normalizedList.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; color:var(--color-safe); padding:16px;">✅ No safety incidents recorded. System operating normally.</td></tr>`;
        updateIncidentCounts([]);
        return;
    }

    updateIncidentCounts(normalizedList);

    const filtered = (currentAlertFilter === "ALL")
        ? normalizedList
        : normalizedList.filter(inc => (inc.severity || "").toUpperCase() === currentAlertFilter.toUpperCase());

    if (filtered.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; color:var(--text-muted); padding:16px;">No incidents matching filter [${escapeHtml(currentAlertFilter)}].</td></tr>`;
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
        const statusColor = inc.status === "ACTIVE" ? "var(--color-critical)" : "var(--color-safe)";

        html += `
        <tr>
            <td><span class="risk-tag ${rClass}">${escapeHtml(inc.severity)}</span></td>
            <td><strong>${escapeHtml(inc.zone_id)}</strong></td>
            <td>
                <strong>${escapeHtml(inc.title)}</strong>
                <div style="font-size:0.75rem; color:var(--text-muted); margin-top:2px;">${escapeHtml(inc.message)}</div>
            </td>
            <td>${escapeHtml(inc.duration_str)}</td>
            <td style="font-family:monospace; font-size:0.75rem;">${escapeHtml(timeRange)}</td>
            <td style="font-weight:700; color:var(--color-blue-glow);">${escapeHtml(inc.peak_value)}</td>
            <td><span style="font-size:0.75rem; font-weight:700; color:${statusColor};">${escapeHtml(inc.status)}</span></td>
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
            setupUploadedFilePath = data.file_path;
            const modalPath = document.getElementById("modalStreamPathInput");
            if (modalPath) modalPath.value = data.file_path;
            const upStatus = document.getElementById("uploadStatusText");
            if (upStatus) upStatus.innerHTML = `<span style="color:#10B981;">✓ Video file loaded: <strong>${escapeHtml(data.file_name)}</strong></span>`;
            fetchVideoMetadataDirect();
            openVideoDeployConfigPanel();
        } else {
            alert(`Upload failed: ${data.detail || data.message}`);
        }
    })
    .catch(err => alert(`Upload error: ${err}`));
}

function getConfiguredTotalGuards() {
    const vIn = document.getElementById("videoTotalGuardsInput");
    const tIn = document.getElementById("tabGuardsPoolInput");
    const gIn = document.getElementById("guardsInput");
    const cand = (vIn && vIn.value) || (tIn && tIn.value) || (gIn && gIn.value) || "12";
    return Math.max(1, parseInt(cand, 10) || 12);
}

function syncGuardBudgetInputs(totalGuards) {
    const val = Math.max(1, parseInt(totalGuards, 10) || 12);
    [
        "videoTotalGuardsInput",
        "tabGuardsPoolInput",
        "guardsInput",
        "quickReallocateInput",
        "modalAvailableGuardsInput"
    ].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.value = val;
    });
    return val;
}

function syncAndApplyGuardBudget(rawVal) {
    const guards = syncGuardBudgetInputs(rawVal);
    if (videoAnalysisFrozen) {
        quickReallocateVideoGuards(guards);
        return;
    }
    fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ total_guards: guards })
    })
    .then(res => res.json())
    .then(() => {
        loadGuardDispatchStatus();
    })
    .catch(err => console.debug("Budget sync error:", err));
}

let deployTotalAvailableDb = 20;

function openVideoDeployConfigPanel() {
    const card = document.getElementById("videoDeployConfigCard");
    if (card) card.style.display = "block";
    fetch("/api/guards/deployment_config")
        .then(res => res.json())
        .then(data => {
            deployTotalAvailableDb = parseInt(data.total_available_in_db ?? data.available_in_db_count ?? 20, 10) || 0;
            const availEl = document.getElementById("deployTotalAvailableVal");
            if (availEl) availEl.innerText = String(deployTotalAvailableDb);
            const inp = document.getElementById("deployApprovedCountInput");
            if (inp) {
                const cur = parseInt(inp.value, 10) || parseInt(data.approved_guards, 10) || Math.min(12, deployTotalAvailableDb);
                inp.max = Math.max(1, deployTotalAvailableDb);
                inp.value = Math.max(1, Math.min(cur, deployTotalAvailableDb || 1));
            }
            const tag = document.getElementById("deployConfigSessionTag");
            if (tag) tag.innerText = data.session_id ? `Active: ${data.session_id}` : "Awaiting Confirmation";
            updateDeployConfigPreview();
        })
        .catch(() => updateDeployConfigPreview());
}

function updateDeployConfigPreview() {
    const inp = document.getElementById("deployApprovedCountInput");
    const remEl = document.getElementById("deployUndeployedPreview");
    const msgEl = document.getElementById("deployValidationMsg");
    const btn = document.getElementById("btnConfirmDeployAndAnalyze");
    const approved = parseInt((inp && inp.value) || "0", 10) || 0;
    const rem = Math.max(0, deployTotalAvailableDb - approved);
    if (remEl) remEl.innerText = String(rem);

    let valid = true;
    let msg = `Ready: ${approved} guard(s) approved for deployment, ${rem} kept undeployed.`;
    if (deployTotalAvailableDb <= 0) {
        valid = false;
        msg = "Error: No operational guards available in database.";
    } else if (approved < 1) {
        valid = false;
        msg = "Error: Select at least 1 guard to deploy.";
    } else if (approved > deployTotalAvailableDb) {
        valid = false;
        msg = `Error: Requested ${approved} guards exceeds ${deployTotalAvailableDb} available in database.`;
    }
    if (msgEl) {
        msgEl.innerText = msg;
        msgEl.style.color = valid ? "var(--tone-emerald)" : "var(--tone-rose)";
    }
    if (btn) btn.disabled = !valid;
    if (valid) syncGuardBudgetInputs(approved);
    return valid;
}

function confirmAndStartVideoAnalysis() {
    if (!updateDeployConfigPreview()) return;
    const inp = document.getElementById("deployApprovedCountInput");
    const approved = Math.max(1, parseInt((inp && inp.value) || "12", 10) || 12);
    const pathInput = document.getElementById("streamUrlInput");
    const videoPath = pathInput ? pathInput.value.trim() : "";
    if (!videoPath) {
        alert("Please upload or enter a video file first.");
        return;
    }
    fetch("/api/guards/deployment_config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approved_guards: approved, video_source: videoPath })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Deployment configuration failed");
        return data;
    })
    .then(cfg => {
        const tag = document.getElementById("deployConfigSessionTag");
        if (tag && cfg.session_id) tag.innerText = `Session: ${cfg.session_id}`;
        syncGuardBudgetInputs(approved);
        triggerCompleteVideoAnalysis(cfg.session_id || null, approved);
    })
    .catch(err => alert(err.message || "Could not confirm deployment configuration."));
}

function approveAdditionalDeploymentAction(addCount) {
    const count = Math.max(1, parseInt(addCount, 10) || 1);
    fetch("/api/guards/approve_additional", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            additional_count: count,
            reason: `Admin confirmed +${count} additional guard(s) for unmet zone requirements`
        })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Could not approve additional deployment");
        return data;
    })
    .then(data => {
        if (data.approved_guards) syncGuardBudgetInputs(data.approved_guards);
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        } else {
            loadGuardDispatchStatus();
        }
    })
    .catch(err => alert(err.message || "Additional deployment approval failed."));
}

function triggerCompleteVideoAnalysis(explicitSessionId, explicitApprovedGuards) {
    const pathInput = document.getElementById("streamUrlInput");
    const videoPath = pathInput ? pathInput.value.trim() : "";
    if (!videoPath) {
        alert("Please upload a video file or enter a valid video file path / stream URL first.");
        if (pathInput) pathInput.focus();
        return;
    }

    const totalGuards = explicitApprovedGuards
        ? syncGuardBudgetInputs(explicitApprovedGuards)
        : syncGuardBudgetInputs(getConfiguredTotalGuards());

    const tracker = document.getElementById("videoProgressTracker");
    if (tracker) tracker.style.display = "block";
    const banner = document.getElementById("videoCompleteBanner");
    if (banner) banner.style.display = "none";
    const statusPill = document.getElementById("videoAnalysisStatusPill");
    if (statusPill) {
        statusPill.innerText = "PROCESSING";
        statusPill.style.background = "#3B82F6";
    }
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
            approved_guards: totalGuards,
            session_id: explicitSessionId || null,
            sample_fps: 3.0
        })
    })
    .then(res => res.json())
    .then(data => {
        if (data.status === "STARTED" || data.status === "ALREADY_RUNNING") {
            if (videoAnalysisPollTimer) clearInterval(videoAnalysisPollTimer);
            videoAnalysisPollTimer = setInterval(pollVideoAnalysisStatus, 350);
        } else {
            videoAnalysisActive = false;
            alert(`Analysis could not start: ${data.message || data.detail}`);
        }
    })
    .catch(err => {
        videoAnalysisActive = false;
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
    updateConnectionBadge("COMPLETED");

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

    // 2. Render Zone Telemetry Cards & Tab 4 Deep-Dive from zone_telemetry
    const zoneTelemetry = (res.zone_telemetry && res.zone_telemetry.length > 0)
        ? res.zone_telemetry
        : (res.zones || []);
    renderZoneCards(zoneTelemetry);
    renderZonesDeepDive(zoneTelemetry);

    // 3. Render Categorized Recommendations & Stable Action
    renderCategorizedRecommendations(res.categorized_actions);
    renderStableAction(res.stable_action || res.top_priority_action);

    // 4. Render Guard Allocations & Smart Dispatch
    if (res.guard_allocation) {
        const ga = res.guard_allocation;
        const totalGuards = ga.total_available_guards ?? ga.total_guards ?? 12;
        const qInput = document.getElementById("quickReallocateInput");
        if (qInput) qInput.value = totalGuards;
        const tabPoolInput = document.getElementById("tabGuardsPoolInput");
        if (tabPoolInput) tabPoolInput.value = totalGuards;
        applyGuardAllocationState(ga);
        renderGuardAllocations(ga.allocations || []);
        renderGuardDispatchPanel(ga);
    }

    // 5. Render Deduplicated Incidents Log & Live Alert Preview
    const rawIncs = (res.incident_summary && (res.incident_summary.incidents || res.incident_summary.events))
        ? (res.incident_summary.incidents || res.incident_summary.events)
        : [];
    const incs = rawIncs.map(normalizeIncident);
    lastIncidentsData = incs;
    renderFullAlertsTable(incs);
    renderAlerts(rawIncs);

    // 6. Draw Full Video Risk & Density Timeline + Spatial Heatmap
    if (res.risk_timeline && res.risk_timeline.length > 0) {
        timelineData = res.risk_timeline.map(normalizeTimelinePoint);
        drawChart();
    }
    if (res.heatmap) {
        drawCrowdHeatmap(res.heatmap);
    }
}

function quickReallocateVideoGuards(explicitGuards = null) {
    const qInput = document.getElementById("quickReallocateInput");
    const tabInput = document.getElementById("tabGuardsPoolInput");
    const sourceInput = qInput || tabInput;
    const guards = Math.max(
        1,
        explicitGuards !== null && Number.isFinite(Number(explicitGuards))
            ? parseInt(explicitGuards, 10)
            : (sourceInput ? (parseInt(sourceInput.value, 10) || 10) : 10)
    );
    if (qInput) qInput.value = guards;
    if (tabInput) tabInput.value = guards;

    fetch("/api/video/allocate_guards", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ total_guards: guards })
    })
    .then(res => res.json())
    .then(data => {
        if (data.status === "SUCCESS") {
            const ga = data.guard_allocation;
            applyGuardAllocationState(ga);
            renderGuardAllocations(ga.allocations || []);
            renderGuardDispatchPanel(ga);
        }
    });
}

function applyGuardAllocationState(ga) {
    if (!ga) return;
    const totalGuards = ga.total_available_guards ?? ga.total_guards ?? 12;
    const assignedGuards = ga.allocated_guards ?? ga.assigned_guards ?? 0;
    const unallocatedGuards = ga.remaining_guards ?? ga.unallocated_guards ?? ga.unassigned_guards ?? Math.max(0, totalGuards - assignedGuards);

    const kpiG = document.getElementById("kpiGuards");
    if (kpiG) kpiG.innerText = `${assignedGuards} / ${totalGuards}`;
    const kpiGSub = document.getElementById("kpiGuardsSub");
    if (kpiGSub) kpiGSub.innerText = `${unallocatedGuards} Remaining Guards`;

    const kpiTotN = document.getElementById("kpiTotalGuardsNum");
    if (kpiTotN) kpiTotN.innerText = totalGuards;
    const kpiAsgN = document.getElementById("kpiAssignedGuardsNum");
    if (kpiAsgN) kpiAsgN.innerText = assignedGuards;
    const kpiRemN = document.getElementById("kpiRemainingGuardsNum");
    if (kpiRemN) kpiRemN.innerText = unallocatedGuards;

    const barTot = document.getElementById("barTotalGuards");
    if (barTot) barTot.innerText = totalGuards;
    const barAsg = document.getElementById("barAssignedGuards");
    if (barAsg) barAsg.innerText = assignedGuards;
    const barRem = document.getElementById("barRemainingGuards");
    if (barRem) barRem.innerText = unallocatedGuards;

    const barZones = document.getElementById("barPerZoneGuards");
    if (barZones) {
        const allocs = Array.isArray(ga.allocations) ? ga.allocations : [];
        if (allocs.length === 0) {
            barZones.innerHTML = `<span style="font-size:0.76rem; color:var(--text-muted);">Per-zone assignments appear here once zones are active.</span>`;
        } else {
            barZones.innerHTML = allocs.map(a => {
                const cnt = safeNum(a.recommended_guards ?? a.assigned_guards ?? a.allocated_guards, 0);
                const rLvl = String(a.risk_level || "SAFE").toUpperCase();
                let dotColor = "var(--color-safe)";
                if (rLvl === "CRITICAL") dotColor = "var(--color-critical)";
                else if (rLvl === "HIGH RISK") dotColor = "var(--color-high)";
                else if (rLvl === "WARNING") dotColor = "var(--color-warning)";
                return `<span class="guard-zone-pill"><span class="mode-dot" style="background:${dotColor};"></span>${escapeHtml(a.zone_id)}: <strong>${cnt}</strong></span>`;
            }).join("");
        }
    }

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

function updateGuardBudgetAction() {
    const input = document.getElementById("tabGuardsPoolInput");
    const guards = syncGuardBudgetInputs(input ? input.value : getConfiguredTotalGuards());

    if (videoAnalysisFrozen) {
        quickReallocateVideoGuards(guards);
        return;
    }

    fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ total_guards: guards })
    })
    .then(res => res.json())
    .then(() => {
        loadGuardDispatchStatus();
    });
}

// Render Guard Allocations Table
function renderGuardAllocations(allocations) {
    const tbody = document.getElementById("guardAllocationsTbody");
    if (!tbody) return;

    if (!allocations || allocations.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; color:var(--text-muted);">No guard allocations calculated yet. You can still dispatch available guards below.</td></tr>`;
        return;
    }

    let html = "";
    allocations.forEach(a => {
        let rClass = "risk-safe";
        if (a.risk_level === "WARNING") rClass = "risk-warning";
        else if (a.risk_level === "HIGH RISK") rClass = "risk-high";
        else if (a.risk_level === "CRITICAL") rClass = "risk-critical";

        const guardIds = Array.isArray(a.assigned_guard_ids) ? a.assigned_guard_ids : [];
        const guardBadges = guardIds.length
            ? `<div style="font-size:0.7rem; color:var(--text-muted); margin-top:2px;">${guardIds.map(escapeHtml).join(", ")}</div>`
            : "";
        const unmetVal = safeNum(a.unmet_guards, 0);
        const unmetBadge = unmetVal > 0
            ? `<div style="font-size:0.7rem; color:var(--tone-rose); font-weight:700;">Unmet: +${unmetVal} (Req ${safeNum(a.ideal_required_guards, a.recommended_guards)})</div>`
            : "";

        html += `
        <tr>
            <td><strong>${escapeHtml(a.zone_id)}</strong></td>
            <td>${escapeHtml(a.zone_name)}</td>
            <td><span class="risk-tag ${rClass}">${escapeHtml(a.risk_level)}</span></td>
            <td>${safeNum(a.risk_score, 0)}</td>
            <td>${safeNum(a.minimum_guards, 1)}</td>
            <td>
                <strong style="color:var(--tone-blue);">${safeNum(a.recommended_guards, 0)}</strong>
                ${guardBadges}
                ${unmetBadge}
            </td>
            <td>
                <button class="btn btn-secondary btn-xs btn-quick-dispatch" data-zone-id="${escapeHtml(a.zone_id)}" type="button">+ Dispatch</button>
            </td>
        </tr>
        `;
    });
    tbody.innerHTML = html;
}

function loadGuardDispatchStatus() {
    fetch("/api/guards/status")
    .then(res => res.json())
    .then(data => {
        if (data && data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        }
    })
    .catch(err => console.debug("Guard dispatch status error:", err));
}

function filterDispatchList(statusFilter) {
    currentDispatchFilter = statusFilter || "ALL";
    document.querySelectorAll(".dispatch-filter-btn").forEach(btn => {
        btn.classList.toggle("active", btn.dataset.dispatchFilter === currentDispatchFilter);
    });
    if (lastGuardDispatchData) {
        renderGuardDispatchPanel(lastGuardDispatchData);
    }
}

function renderGuardDispatchPanel(ga) {
    if (!ga) return;
    lastGuardDispatchData = ga;

    const availList = Array.isArray(ga.available_guards) ? ga.available_guards : [];
    const rosterList = Array.isArray(ga.roster) ? ga.roster : [];
    const gCounts = ga.guard_status_counts || {};
    const setTxt = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.innerText = String(v);
    };

    // 1. 5 Guard Overview Summary Cards
    setTxt("guardOverviewTotal", gCounts.TOTAL ?? rosterList.length);
    setTxt("guardOverviewAvail", gCounts.AVAILABLE ?? availList.length);
    setTxt("guardOverviewAssigned", gCounts.ASSIGNED ?? rosterList.filter(g => g.status === "ASSIGNED").length);
    setTxt("guardOverviewOnDuty", gCounts["ON DUTY"] ?? rosterList.filter(g => g.status === "ON DUTY").length);
    setTxt("guardOverviewOffline", gCounts.OFFLINE_UNAVAILABLE ?? rosterList.filter(g => g.status === "OFFLINE" || g.status === "UNAVAILABLE").length);

    // 0. Central Guard Deployment Board (3 Summary Cards + Zone Sections + Available Pool)
    renderCentralGuardBoard(ga);
    syncHighAlertConfirmationPopup(ga);

    // 1B. Session Deployment Quota KPIs & Additional Deployment Confirmation Banner
    const totalDbAvail = ga.total_available_in_db ?? rosterList.filter(g => g.status !== "OFFLINE" && g.status !== "UNAVAILABLE").length;
    const approvedDep = ga.approved_deployment ?? ga.total_guards ?? totalDbAvail;
    const currAssigned = ga.currently_assigned_guards ?? ga.allocated_guards ?? 0;
    const remApproved = ga.remaining_approved_guards ?? Math.max(0, approvedDep - currAssigned);
    const undeployedRes = ga.undeployed_guards ?? Math.max(0, totalDbAvail - Math.max(approvedDep, currAssigned));
    setTxt("depKpiAvailDb", totalDbAvail);
    setTxt("depKpiApproved", approvedDep);
    setTxt("depKpiAssigned", currAssigned);
    setTxt("depKpiRemApproved", remApproved);
    setTxt("depKpiUndeployed", undeployedRes);

    const addBanner = document.getElementById("additionalDeploymentBanner");
    if (addBanner) {
        const unmet = safeNum(ga.unmet_requirements, 0);
        if (unmet > 0 && undeployedRes > 0) {
            const canAdd = Math.min(unmet, undeployedRes);
            addBanner.style.display = "block";
            addBanner.innerHTML = `
                <div class="reallocation-banner" style="border-left-color:var(--color-warning); background:rgba(245,158,11,0.10); justify-content:space-between;">
                    <div>
                        <strong style="color:var(--tone-amber);">Additional Guard Deployment Confirmation Required</strong>
                        <div style="font-size:0.78rem; color:var(--text-muted);">
                            Zone risk requirements exceed the approved limit (${approvedDep}) by <strong>${unmet}</strong> guard(s). ${undeployedRes} undeployed guard(s) remain available in database.
                        </div>
                    </div>
                    <button class="btn btn-accent-amber btn-xs" type="button" onclick="approveAdditionalDeploymentAction(${canAdd})">Approve +${canAdd} Guard(s)</button>
                </div>`;
        } else {
            addBanner.style.display = "none";
            addBanner.innerHTML = "";
        }
    }

    // 2. Stability Config Status & Pending Reallocations + Emergency Reviews
    const stabEl = document.getElementById("autoStabilityStatusText");
    if (stabEl && ga.stability_config) {
        const sc = ga.stability_config;
        stabEl.innerText = `Stability Window: ${sc.stability_seconds || 5.5}s | Cooldown: ${sc.cooldown_seconds || 8}s | ${sc.initial_allocation_done ? "Active Protection" : "Initial Pending"}`;
    }

    const pendEl = document.getElementById("pendingReallocationsContainer");
    if (pendEl) {
        const pends = Array.isArray(ga.pending_reallocations) ? ga.pending_reallocations : [];
        if (pends.length === 0) {
            pendEl.innerHTML = "";
        } else {
            pendEl.innerHTML = pends.map(p => {
                const pct = Math.min(100, Math.round((safeNum(p.elapsed_seconds, 0) / Math.max(1, safeNum(p.required_seconds, 5.5))) * 100));
                return `
                <div class="reallocation-banner" style="border-left-color:var(--color-warning); margin-bottom:8px; justify-content:space-between;">
                    <div>
                        <strong>Pending Reallocation: ${escapeHtml(p.zone_name || p.zone_id)}</strong>
                        <div style="font-size:0.75rem; color:var(--text-muted);">${escapeHtml(p.from_risk)} &rarr; ${escapeHtml(p.to_risk)} (+${safeNum(p.delta_guards, 1)} guard) &middot; ${escapeHtml(p.reason)}</div>
                    </div>
                    <div style="min-width:160px; text-align:right;">
                        <div style="font-size:0.74rem; font-weight:700; color:var(--tone-amber);">Validating ${safeNum(p.elapsed_seconds, 0).toFixed(1)}s / ${safeNum(p.required_seconds, 5.5).toFixed(1)}s</div>
                        <div class="utilization-bar-bg" style="margin:4px 0 0;"><div class="utilization-bar-fill" style="width:${pct}%; background:var(--color-warning);"></div></div>
                    </div>
                </div>`;
            }).join("");
        }
    }

    const emgEl = document.getElementById("emergencyRequestsContainer");
    if (emgEl) {
        const reqs = Array.isArray(ga.emergency_requests) ? ga.emergency_requests : [];
        emgEl.innerHTML = reqs.map(r => `
            <div class="reallocation-banner" style="border-left-color:var(--color-critical); background:rgba(239,68,68,0.10); margin-bottom:8px; justify-content:space-between;">
                <div>
                    <strong style="color:var(--tone-rose);">EMERGENCY ESCALATION REVIEW (${escapeHtml(r.request_id)})</strong>
                    <div style="font-size:0.76rem; color:var(--text-muted);">${escapeHtml(r.zone_name || r.zone_id)} needs +${safeNum(r.requested_guards, 1)} guard(s). ${escapeHtml(r.reason)}</div>
                </div>
                <div class="btn-group">
                    <button class="btn btn-stop btn-xs" type="button" onclick="resolveEmergencyReviewAction('${escapeHtml(r.request_id)}', true)">Authorize</button>
                    <button class="btn btn-secondary btn-xs" type="button" onclick="resolveEmergencyReviewAction('${escapeHtml(r.request_id)}', false)">Dismiss</button>
                </div>
            </div>
        `).join("");
    }

    // 3. Populate Manual Assign & Transfer/Release Selectors
    const allocList = Array.isArray(ga.allocations) ? ga.allocations : [];
    ["manualAssignZoneSelect", "transferToZoneSelect", "guardZoneFilter"].forEach(selId => {
        const sel = document.getElementById(selId);
        if (!sel) return;
        if (allocList.length === 0) return;
        const prev = sel.value;
        let opts = selId === "guardZoneFilter" ? `<option value="ALL">All Zones</option>` : "";
        opts += allocList.map(a =>
            `<option value="${escapeHtml(a.zone_id)}">${escapeHtml(a.zone_id)} — ${escapeHtml(a.zone_name || a.zone_id)} (${escapeHtml(a.risk_level || "SAFE")})</option>`
        ).join("");
        sel.innerHTML = opts;
        if (prev && (prev === "ALL" || allocList.some(a => a.zone_id === prev))) {
            sel.value = prev;
        }
    });
    updateManualAssignZoneInfo();

    const manAvailEl = document.getElementById("manualAssignAvailableList");
    if (manAvailEl) {
        if (availList.length === 0) {
            manAvailEl.innerHTML = `<span style="font-size:0.78rem; color:var(--tone-amber);">No available guards remaining in reserve.</span>`;
        } else {
            const checkedIds = new Set(Array.from(manAvailEl.querySelectorAll("input.manual-guard-cb:checked")).map(cb => cb.value));
            manAvailEl.innerHTML = availList.map(g => `
                <label class="guard-check-chip">
                    <input type="checkbox" class="manual-guard-cb" value="${escapeHtml(g.guard_id)}" ${checkedIds.has(g.guard_id) ? "checked" : ""}>
                    <span>${escapeHtml(g.guard_id)} &middot; ${escapeHtml(g.guard_name)}</span>
                </label>
            `).join("");
        }
    }

    const trSel = document.getElementById("transferGuardSelect");
    if (trSel) {
        const assignedGuards = rosterList.filter(g => g.status === "ASSIGNED" || g.status === "ON DUTY");
        const prevG = trSel.value;
        let opts = `<option value="">Select assigned guard (${assignedGuards.length} active)...</option>`;
        opts += assignedGuards.map(g =>
            `<option value="${escapeHtml(g.guard_id)}">${escapeHtml(g.guard_id)} — ${escapeHtml(g.guard_name)} (${escapeHtml(g.assigned_zone || "-")}, ${escapeHtml(g.status)})</option>`
        ).join("");
        trSel.innerHTML = opts;
        if (prevG && assignedGuards.some(g => g.guard_id === prevG)) {
            trSel.value = prevG;
        }
        updateTransferGuardInfo();
    }

    // 4. Render Guard Directory, Alerts, and History
    renderGuardDirectory();
    renderGuardAlerts(ga.guard_alerts || []);
    renderAllocationHistory(ga.allocation_history || []);

    const poolEl = document.getElementById("availableGuardsPoolContainer");
    if (poolEl) {
        if (availList.length === 0) {
            poolEl.innerHTML = `<span style="color:var(--tone-amber); font-size:0.8rem; font-weight:600;">All guards are currently assigned or on active duty.</span>`;
        } else {
            poolEl.innerHTML = availList.map(g =>
                `<span class="guard-unit-chip">${escapeHtml(g.guard_id)} &middot; ${escapeHtml(g.guard_name || g.guard_id)}</span>`
            ).join("");
        }
    }

    const guardSel = document.getElementById("dispatchGuardSelect");
    if (guardSel) {
        const prevVal = guardSel.value;
        let opts = `<option value="">Auto (Next Available — ${availList.length} free)</option>`;
        availList.forEach(g => {
            opts += `<option value="${escapeHtml(g.guard_id)}">${escapeHtml(g.guard_id)} (${escapeHtml(g.guard_name || "Available")})</option>`;
        });
        guardSel.innerHTML = opts;
        if (prevVal && availList.some(g => g.guard_id === prevVal)) {
            guardSel.value = prevVal;
        }
    }

    const zoneSel = document.getElementById("dispatchZoneSelect");
    if (zoneSel && Array.isArray(ga.allocations) && ga.allocations.length > 0) {
        const prevZ = zoneSel.value;
        zoneSel.innerHTML = ga.allocations.map(a =>
            `<option value="${escapeHtml(a.zone_id)}">${escapeHtml(a.zone_id)} — ${escapeHtml(a.zone_name || a.zone_id)} (${escapeHtml(a.risk_level || "SAFE")})</option>`
        ).join("");
        if (prevZ && ga.allocations.some(a => a.zone_id === prevZ)) {
            zoneSel.value = prevZ;
        }
    }

    const activeList = Array.isArray(ga.active_assignments) ? ga.active_assignments : [];
    const compList = Array.isArray(ga.completed_assignments) ? ga.completed_assignments : [];
    const allDispatches = Array.isArray(ga.assignments) ? ga.assignments : [...activeList, ...compList];
    const counts = ga.status_counts || {};
    const setCnt = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.innerText = String(v);
    };
    setCnt("cntDispatchAll", allDispatches.length);
    setCnt("cntDispatchPending", counts["Pending"] ?? activeList.filter(a => a.status === "Pending").length);
    setCnt("cntDispatchAccepted", counts["Accepted"] ?? activeList.filter(a => a.status === "Accepted").length);
    setCnt("cntDispatchOnDuty", counts["On Duty"] ?? activeList.filter(a => a.status === "On Duty").length);
    setCnt("cntDispatchCompleted", counts["Completed"] ?? compList.length);

    const tbody = document.getElementById("guardDispatchTbody");
    if (!tbody) return;

    const filtered = currentDispatchFilter === "ALL"
        ? allDispatches
        : allDispatches.filter(a => a.status === currentDispatchFilter);

    if (filtered.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" style="text-align:center; color:var(--text-muted); padding:14px;">No guard assignments in state "${escapeHtml(currentDispatchFilter)}".</td></tr>`;
        return;
    }

    tbody.innerHTML = filtered.map(a => {
        const st = a.status || "Pending";
        let stClass = "status-pending";
        if (st === "Accepted") stClass = "status-accepted";
        else if (st === "On Duty") stClass = "status-onduty";
        else if (st === "Completed") stClass = "status-completed";

        const timeBits = [`Assigned: ${escapeHtml(a.assigned_time || a.assigned_at || "-")}`];
        if (a.acknowledged_at) timeBits.push(`Ack: ${escapeHtml(String(a.acknowledged_at).slice(11, 19) || a.acknowledged_at)}`);
        if (a.completed_at) timeBits.push(`Done: ${escapeHtml(String(a.completed_at).slice(11, 19) || a.completed_at)}`);

        let actionBtns = "";
        if (st === "Pending") {
            actionBtns = `
                <button class="btn btn-primary btn-xs" type="button" data-dispatch-action="ack" data-assignment-id="${escapeHtml(a.assignment_id)}">Acknowledge</button>
                <button class="btn btn-start btn-xs" type="button" data-dispatch-action="status" data-next-status="On Duty" data-assignment-id="${escapeHtml(a.assignment_id)}">On Duty</button>
                <button class="btn btn-secondary btn-xs" type="button" data-dispatch-action="status" data-next-status="Completed" data-assignment-id="${escapeHtml(a.assignment_id)}">Complete</button>
            `;
        } else if (st === "Accepted") {
            actionBtns = `
                <button class="btn btn-start btn-xs" type="button" data-dispatch-action="status" data-next-status="On Duty" data-assignment-id="${escapeHtml(a.assignment_id)}">Start Duty</button>
                <button class="btn btn-secondary btn-xs" type="button" data-dispatch-action="status" data-next-status="Completed" data-assignment-id="${escapeHtml(a.assignment_id)}">Complete</button>
            `;
        } else if (st === "On Duty") {
            actionBtns = `
                <button class="btn btn-secondary btn-xs" type="button" data-dispatch-action="status" data-next-status="Completed" data-assignment-id="${escapeHtml(a.assignment_id)}">Complete</button>
            `;
        } else {
            actionBtns = `<span style="font-size:0.75rem; color:var(--text-muted);">Duty finished</span>`;
        }

        return `
        <tr>
            <td><strong style="font-family:monospace;">${escapeHtml(a.assignment_id)}</strong></td>
            <td>
                <strong>${escapeHtml(a.guard_id)}</strong>
                <div style="font-size:0.72rem; color:var(--text-muted);">${escapeHtml(a.guard_name || "")}</div>
            </td>
            <td>
                <strong>${escapeHtml(a.zone_id)}</strong>
                <div style="font-size:0.72rem; color:var(--text-muted);">${escapeHtml(a.zone_name || "")}${a.reason ? " &middot; " + escapeHtml(a.reason) : ""}</div>
            </td>
            <td style="font-family:monospace; font-size:0.75rem;">${timeBits.join("<br>")}</td>
            <td><span class="dispatch-status-badge ${stClass}">${escapeHtml(st)}</span></td>
            <td><div class="btn-group">${actionBtns}</div></td>
        </tr>
        `;
    }).join("");
}

function dispatchGuardAction(explicitZoneId) {
    const zoneSel = document.getElementById("dispatchZoneSelect");
    const guardSel = document.getElementById("dispatchGuardSelect");
    const reasonEl = document.getElementById("dispatchReasonInput");
    const zoneId = explicitZoneId || (zoneSel ? zoneSel.value : "");
    const guardId = !explicitZoneId && guardSel && guardSel.value ? guardSel.value : null;
    const reason = (reasonEl && reasonEl.value.trim()) || "Dispatched to affected zone";

    if (!zoneId) {
        alert("Please select a target zone to dispatch a guard.");
        return;
    }

    fetch("/api/guards/dispatch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ zone_id: zoneId, guard_id: guardId, reason })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Dispatch failed");
        return data;
    })
    .then(data => {
        if (reasonEl && !explicitZoneId) reasonEl.value = "";
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        }
    })
    .catch(err => alert(err.message || "Could not dispatch guard."));
}

function acknowledgeDispatchAction(assignmentId) {
    fetch("/api/guards/acknowledge", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ assignment_id: assignmentId })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Acknowledge failed");
        return data;
    })
    .then(data => {
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        }
    })
    .catch(err => alert(err.message || "Could not acknowledge assignment."));
}

function updateDispatchStatusAction(assignmentId, nextStatus) {
    fetch("/api/guards/status", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ assignment_id: assignmentId, status: nextStatus })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Status update failed");
        return data;
    })
    .then(data => {
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        }
    })
    .catch(err => alert(err.message || "Could not update assignment status."));
}

function registerNewGuardAction() {
    const nameIn = document.getElementById("registerGuardNameInput");
    const stSel = document.getElementById("registerGuardStatusSelect");
    const name = nameIn ? nameIn.value.trim() : "";
    const status = stSel ? stSel.value : "AVAILABLE";
    if (!name) {
        alert("Please enter the new guard's name.");
        if (nameIn) nameIn.focus();
        return;
    }
    fetch("/api/guards/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, status })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Registration failed");
        return data;
    })
    .then(data => {
        if (nameIn) nameIn.value = "";
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        }
    })
    .catch(err => alert(err.message || "Could not register guard."));
}

function setGuardUnitStatusAction(guardId, newStatus) {
    fetch("/api/guards/unit_status", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ guard_id: guardId, status: newStatus })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Status update failed");
        return data;
    })
    .then(data => {
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        }
    })
    .catch(err => {
        alert(err.message || "Status update failed.");
        renderGuardDirectory();
    });
}

function renderGuardDirectory() {
    const tbody = document.getElementById("guardDirectoryTbody");
    if (!tbody || !lastGuardDispatchData) return;

    const roster = Array.isArray(lastGuardDispatchData.roster) ? lastGuardDispatchData.roster : [];
    const q = (document.getElementById("guardSearchInput")?.value || "").trim().toLowerCase();
    const stFilter = document.getElementById("guardStatusFilter")?.value || "ALL";
    const zFilter = document.getElementById("guardZoneFilter")?.value || "ALL";

    const filtered = roster.filter(g => {
        if (q && !String(g.guard_id).toLowerCase().includes(q) && !String(g.guard_name).toLowerCase().includes(q)) return false;
        if (stFilter !== "ALL" && String(g.status).toUpperCase() !== stFilter) return false;
        if (zFilter !== "ALL" && g.assigned_zone !== zFilter) return false;
        return true;
    });

    if (filtered.length === 0) {
        tbody.innerHTML = `<tr><td colspan="8" style="text-align:center; color:var(--text-muted); padding:14px;">No guards match current filter criteria.</td></tr>`;
        return;
    }

    tbody.innerHTML = filtered.map(g => {
        const st = String(g.status || "AVAILABLE").toUpperCase();
        let stCls = "gs-available";
        if (st === "ASSIGNED") stCls = "gs-assigned";
        else if (st === "ON DUTY") stCls = "gs-onduty";
        else if (st === "OFFLINE" || st === "UNAVAILABLE") stCls = "gs-offline";

        const allocType = g.allocation_type || "Automatic";
        const allocCls = allocType === "Manual" ? "alloc-manual" : "alloc-auto";

        return `
        <tr>
            <td><strong style="font-family:monospace;">${escapeHtml(g.guard_id)}</strong></td>
            <td>${escapeHtml(g.guard_name)}</td>
            <td><span class="guard-status-pill ${stCls}">${escapeHtml(st)}</span></td>
            <td>${escapeHtml(g.assigned_zone || "—")}</td>
            <td><span class="alloc-type-badge ${allocCls}">${escapeHtml(allocType)}</span></td>
            <td style="font-family:monospace; font-size:0.74rem;">${escapeHtml(g.assigned_at || "—")}</td>
            <td style="font-family:monospace; font-size:0.74rem;">${escapeHtml(g.updated_at || "—")}</td>
            <td>
                <select class="form-select" style="padding:3px 6px; font-size:0.72rem;" onchange="setGuardUnitStatusAction('${escapeHtml(g.guard_id)}', this.value)">
                    <option value="AVAILABLE" ${st === "AVAILABLE" ? "selected" : ""}>AVAILABLE</option>
                    <option value="ON DUTY" ${st === "ON DUTY" ? "selected" : ""} ${!g.assigned_zone ? "disabled" : ""}>ON DUTY</option>
                    <option value="OFFLINE" ${st === "OFFLINE" ? "selected" : ""}>OFFLINE</option>
                    <option value="UNAVAILABLE" ${st === "UNAVAILABLE" ? "selected" : ""}>UNAVAILABLE</option>
                </select>
            </td>
        </tr>`;
    }).join("");
}

function updateManualAssignZoneInfo() {
    const sel = document.getElementById("manualAssignZoneSelect");
    const infoEl = document.getElementById("manualAssignZoneInfo");
    if (!sel || !infoEl || !lastGuardDispatchData) return;
    const zid = sel.value;
    const alloc = (lastGuardDispatchData.allocations || []).find(a => a.zone_id === zid);
    const availCnt = (lastGuardDispatchData.available_guards || []).length;
    if (!alloc) {
        infoEl.innerText = `Zone ${zid} selected. Available reserve guards: ${availCnt}.`;
        return;
    }
    infoEl.innerHTML = `Crowd: <strong>${safeNum(alloc.people_count, 0)}</strong> | Util: <strong>${safeNum(alloc.utilization, 0)}%</strong> | Risk: <strong>${escapeHtml(alloc.risk_level)} (${safeNum(alloc.risk_score, 0)})</strong> | Assigned: <strong>${safeNum(alloc.recommended_guards, 0)}</strong> (Req: ${safeNum(alloc.required_guards ?? alloc.minimum_guards, 1)}) | Available: <strong>${availCnt}</strong>`;
}

function confirmManualGuardAssignment() {
    const zid = document.getElementById("manualAssignZoneSelect")?.value || "";
    const reason = (document.getElementById("manualAssignReasonInput")?.value || "").trim() || "Manual admin reinforcement";
    const selectedIds = Array.from(document.querySelectorAll("#manualAssignAvailableList input.manual-guard-cb:checked")).map(cb => cb.value);

    if (!zid) {
        alert("Please select a target zone.");
        return;
    }
    if (selectedIds.length === 0) {
        alert("Please select one or more AVAILABLE guards.");
        return;
    }

    fetch("/api/guards/manual_assign", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ zone_id: zid, guard_ids: selectedIds, reason })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Manual assignment failed");
        return data;
    })
    .then(data => {
        const rIn = document.getElementById("manualAssignReasonInput");
        if (rIn) rIn.value = "";
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        }
    })
    .catch(err => alert(err.message || "Manual assignment failed."));
}

function updateTransferGuardInfo() {
    const gSel = document.getElementById("transferGuardSelect");
    const tag = document.getElementById("transferCurrentZoneTag");
    if (!gSel || !tag || !lastGuardDispatchData) return;
    const gid = gSel.value;
    const g = (lastGuardDispatchData.roster || []).find(item => item.guard_id === gid);
    if (!g) {
        tag.innerText = "Current post: None selected";
        return;
    }
    const zAlloc = (lastGuardDispatchData.allocations || []).find(a => a.zone_id === g.assigned_zone);
    const rTxt = zAlloc ? `${zAlloc.risk_level} (${zAlloc.risk_score})` : "N/A";
    tag.innerHTML = `Current post: <strong>${escapeHtml(g.assigned_zone || "-")}</strong> &middot; Risk: <strong>${escapeHtml(rTxt)}</strong> &middot; Status: <strong>${escapeHtml(g.status)}</strong>`;
}

function confirmGuardTransfer() {
    const gid = document.getElementById("transferGuardSelect")?.value || "";
    const toZ = document.getElementById("transferToZoneSelect")?.value || "";
    const reason = (document.getElementById("transferReasonInput")?.value || "").trim() || "Tactical zone transfer";
    if (!gid || !toZ) {
        alert("Select an assigned guard and a destination zone.");
        return;
    }

    fetch("/api/guards/transfer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ guard_id: gid, to_zone_id: toZ, reason })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Transfer failed");
        return data;
    })
    .then(data => {
        const rIn = document.getElementById("transferReasonInput");
        if (rIn) rIn.value = "";
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        }
    })
    .catch(err => alert(err.message || "Transfer failed."));
}

function confirmGuardRelease() {
    const gid = document.getElementById("transferGuardSelect")?.value || "";
    const reason = (document.getElementById("transferReasonInput")?.value || "").trim() || "Released by admin";
    if (!gid) {
        alert("Select an assigned guard to release.");
        return;
    }
    const g = (lastGuardDispatchData?.roster || []).find(item => item.guard_id === gid);
    let force = false;
    if (g && g.status === "ON DUTY") {
        if (!confirm(`Guard ${gid} is currently ON DUTY in ${g.assigned_zone}. Confirm releasing this guard back to AVAILABLE?`)) {
            return;
        }
        force = true;
    }

    fetch("/api/guards/release", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ guard_id: gid, reason, force })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Release failed");
        return data;
    })
    .then(data => {
        const rIn = document.getElementById("transferReasonInput");
        if (rIn) rIn.value = "";
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        }
    })
    .catch(err => alert(err.message || "Release failed."));
}

function resolveEmergencyReviewAction(requestId, approve) {
    fetch("/api/guards/emergency_review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: requestId, approve })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Review failed");
        return data;
    })
    .then(data => {
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        }
    })
    .catch(err => alert(err.message || "Emergency review failed."));
}

function renderGuardAlerts(alerts) {
    const el = document.getElementById("guardAlertsList");
    if (!el) return;
    if (!alerts || alerts.length === 0) {
        el.innerHTML = `<div style="color:var(--text-muted); font-size:0.82rem;">No guard notifications yet.</div>`;
        return;
    }
    el.innerHTML = alerts.slice(0, 20).map(a => {
        const sev = String(a.severity || "INFO").toUpperCase();
        let cls = "";
        if (sev === "CRITICAL") cls = "crit";
        else if (sev === "HIGH RISK") cls = "high";
        else if (sev === "WARNING") cls = "warn";
        return `
        <div class="alert-item ${cls}">
            <div class="alert-text">
                <h5>[${escapeHtml(a.event_type)}] ${escapeHtml(a.zone_id || "FACILITY")}</h5>
                <p>${escapeHtml(a.message)}</p>
            </div>
            <span class="alert-badge">${escapeHtml(String(a.timestamp || "").slice(11, 19))}</span>
        </div>`;
    }).join("");
}

function renderAllocationHistory(history) {
    const tbody = document.getElementById("allocationHistoryTbody");
    if (!tbody) return;
    if (!history || history.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" style="text-align:center; color:var(--text-muted); padding:12px;">No allocation events recorded yet.</td></tr>`;
        return;
    }
    tbody.innerHTML = [...history].reverse().slice(0, 80).map(h => `
        <tr>
            <td style="font-family:monospace; font-size:0.74rem;">${escapeHtml(String(h.timestamp || "").slice(11, 19) || h.timestamp)}</td>
            <td><strong>${escapeHtml(h.event_type)}</strong></td>
            <td><strong>${escapeHtml(h.guard_id)}</strong><div style="font-size:0.7rem; color:var(--text-muted);">${escapeHtml(h.guard_name || "")}</div></td>
            <td style="font-size:0.76rem;">${escapeHtml(h.previous_zone_id || "—")} &rarr; <strong>${escapeHtml(h.new_zone_id || "—")}</strong></td>
            <td style="font-size:0.74rem;">${escapeHtml(h.allocation_type || "Automatic")}${h.admin_id ? ` (${escapeHtml(h.admin_id)})` : ""}</td>
            <td style="font-size:0.74rem; color:var(--text-muted);">${escapeHtml(h.reason || "")}</td>
        </tr>
    `).join("");
}

// Scrolling Density Canvas Chart & Spatial Heatmap
function initChart() {
    chartCanvas = document.getElementById("densityTimelineCanvas");
    if (chartCanvas) {
        chartCtx = chartCanvas.getContext("2d");
    }
    heatmapCanvas = document.getElementById("crowdHeatmapCanvas");
    if (heatmapCanvas) {
        heatmapCtx = heatmapCanvas.getContext("2d");
    }
    resizeCanvas();
    window.addEventListener("resize", resizeCanvas);
}

function resizeCanvas() {
    if (chartCanvas && chartCanvas.parentElement) {
        chartCanvas.width = Math.max(240, chartCanvas.parentElement.clientWidth);
        chartCanvas.height = 180;
        drawChart();
    }
    if (heatmapCanvas && heatmapCanvas.parentElement) {
        heatmapCanvas.width = Math.max(240, heatmapCanvas.parentElement.clientWidth);
        heatmapCanvas.height = 220;
        drawCrowdHeatmap(lastHeatmapData);
    }
}

function loadLiveHeatmapStatus() {
    fetch("/api/live/heatmap")
    .then(res => res.json())
    .then(data => {
        if (data) {
            videoHeatmapOverlayEnabled = Boolean(data.overlay_enabled);
            updateHeatmapOverlayBtn();
            drawCrowdHeatmap(data);
        }
    })
    .catch(err => console.debug("Heatmap fetch error:", err));
}

function updateHeatmapOverlayBtn() {
    const btn = document.getElementById("btnToggleVideoHeatmap");
    if (!btn) return;
    btn.innerText = videoHeatmapOverlayEnabled ? "Video Overlay: ON" : "Video Overlay: OFF";
    btn.classList.toggle("btn-primary", videoHeatmapOverlayEnabled);
    btn.classList.toggle("btn-secondary", !videoHeatmapOverlayEnabled);
}

function toggleVideoHeatmapOverlay() {
    const nextState = !videoHeatmapOverlayEnabled;
    fetch("/api/live/heatmap/overlay", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: nextState })
    })
    .then(res => res.json())
    .then(data => {
        videoHeatmapOverlayEnabled = Boolean(data.overlay_enabled);
        updateHeatmapOverlayBtn();
    })
    .catch(err => console.error("Failed toggling video heatmap overlay:", err));
}

function _heatmapColorForNorm(val) {
    const v = Math.max(0, Math.min(1, safeNum(val, 0)));
    // Stops: Green (16,185,129) -> Yellow (250,204,21) -> Orange (249,115,22) -> Red (239,68,68)
    const stops = [
        [0.00, [16, 185, 129]],
        [0.35, [16, 185, 129]],
        [0.58, [250, 204, 21]],
        [0.80, [249, 115, 22]],
        [1.00, [239, 68, 68]]
    ];
    let c0 = stops[0][1], c1 = stops[stops.length - 1][1], frac = 0;
    for (let i = 0; i < stops.length - 1; i++) {
        if (v >= stops[i][0] && v <= stops[i + 1][0]) {
            c0 = stops[i][1];
            c1 = stops[i + 1][1];
            const span = Math.max(1e-6, stops[i + 1][0] - stops[i][0]);
            frac = (v - stops[i][0]) / span;
            break;
        }
    }
    return [
        Math.round(c0[0] + frac * (c1[0] - c0[0])),
        Math.round(c0[1] + frac * (c1[1] - c0[1])),
        Math.round(c0[2] + frac * (c1[2] - c0[2])),
        Math.round(Math.max(0, Math.min(220, (v - 0.03) * 235)))
    ];
}

function drawCrowdHeatmap(hmData) {
    if (hmData) {
        lastHeatmapData = hmData;
        window.lastHeatmapData = hmData;
    } else {
        hmData = lastHeatmapData;
    }

    const stripEl = document.getElementById("heatmapZoneSummaryStrip");
    if (stripEl && hmData && Array.isArray(hmData.zones)) {
        if (hmData.zones.length === 0) {
            stripEl.innerHTML = `<span style="font-size:0.74rem; color:var(--text-muted);">No sectors configured yet.</span>`;
        } else {
            stripEl.innerHTML = hmData.zones.map(z => `
                <span class="heatmap-zone-chip">
                    <span class="heatmap-dot" style="background:${escapeHtml(z.color_hex || '#10B981')};"></span>
                    <span>${escapeHtml(z.zone_name || z.zone_id)}: <strong>${safeNum(z.people_count, 0)}</strong> (${escapeHtml(z.color_name || 'Green')})</span>
                </span>
            `).join("");
        }
    }

    if (!heatmapCtx || !heatmapCanvas) return;
    const ctx = heatmapCtx;
    const w = heatmapCanvas.width;
    const h = heatmapCanvas.height;
    const isLight = document.documentElement.getAttribute("data-theme") === "light";

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = isLight ? "#F8FAFC" : "#090D16";
    ctx.fillRect(0, 0, w, h);

    // Subtle spatial floor grid
    ctx.save();
    ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.06)" : "rgba(148, 163, 184, 0.10)";
    ctx.lineWidth = 1;
    for (let x = 0; x <= w; x += Math.max(32, Math.floor(w / 8))) {
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    for (let y = 0; y <= h; y += Math.max(28, Math.floor(h / 6))) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
    ctx.restore();

    if (!hmData || !Array.isArray(hmData.grid) || hmData.grid.length === 0) {
        ctx.fillStyle = isLight ? "#475569" : "#64748B";
        ctx.font = "500 12px Inter, sans-serif";
        ctx.fillText("Start Live, Video, or Demo mode to view spatial crowd density heatmap.", 14, h / 2 + 4);
        return;
    }

    // 1. Render smooth bilinear upscaled heatmap field from backend grid
    const grid = hmData.grid;
    const rows = grid.length;
    const cols = grid[0].length;
    const off = document.createElement("canvas");
    off.width = cols;
    off.height = rows;
    const offCtx = off.getContext("2d");
    const img = offCtx.createImageData(cols, rows);
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            const idx = (r * cols + c) * 4;
            const [cr, cg, cb, ca] = _heatmapColorForNorm(grid[r][c]);
            img.data[idx] = cr;
            img.data[idx + 1] = cg;
            img.data[idx + 2] = cb;
            img.data[idx + 3] = ca;
        }
    }
    offCtx.putImageData(img, 0, 0);

    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(off, 0, 0, w, h);
    ctx.restore();

    const fw = Math.max(1, safeNum(hmData.frame_width, 640));
    const fh = Math.max(1, safeNum(hmData.frame_height, 480));

    // 2. Draw Zone Boundaries & Density Labels
    (hmData.zones || []).forEach(z => {
        const x1 = (safeNum(z.x1, 0) / fw) * w;
        const y1 = (safeNum(z.y1, 0) / fh) * h;
        const zw = Math.max(12, ((safeNum(z.x2, fw) - safeNum(z.x1, 0)) / fw) * w);
        const zh = Math.max(12, ((safeNum(z.y2, fh) - safeNum(z.y1, 0)) / fh) * h);

        ctx.save();
        ctx.strokeStyle = z.color_hex || "#10B981";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(x1 + 1, y1 + 1, Math.max(4, zw - 2), Math.max(4, zh - 2));
        ctx.restore();

        const label = `${z.zone_name || z.zone_id} (${safeNum(z.people_count, 0)})`;
        ctx.font = "600 10px Inter, sans-serif";
        const tw = ctx.measureText(label).width;
        const lx = Math.min(w - tw - 12, Math.max(6, x1 + 6));
        const ly = Math.min(h - 8, Math.max(16, y1 + 16));
        ctx.fillStyle = isLight ? "rgba(255,255,255,0.86)" : "rgba(15,23,42,0.84)";
        ctx.fillRect(lx - 4, ly - 11, tw + 8, 15);
        ctx.fillStyle = isLight ? "#0F172A" : "#F8FAFC";
        ctx.fillText(label, lx, ly);
    });

    // 3. Draw crisp tracked individual markers
    (hmData.points || []).forEach(pt => {
        const px = safeNum(pt.nx, safeNum(pt.x, 0) / fw) * w;
        const py = safeNum(pt.ny, safeNum(pt.y, 0) / fh) * h;
        ctx.beginPath();
        ctx.arc(px, py, 2.8, 0, Math.PI * 2);
        ctx.fillStyle = isLight ? "rgba(15, 23, 42, 0.80)" : "rgba(248, 250, 252, 0.90)";
        ctx.fill();
    });
}
window.drawCrowdHeatmap = drawCrowdHeatmap;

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
    const padTop = 28;
    const padBot = 14;
    const padLeft = 34;
    const plotH = Math.max(40, h - padTop - padBot);
    const plotW = Math.max(40, w - padLeft - 10);

    const isLight = document.documentElement.getAttribute("data-theme") === "light";

    // Clear theme-matched surface
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = isLight ? "#F8FAFC" : "rgba(9, 13, 22, 0.55)";
    ctx.fillRect(0, 0, w, h);

    // Subtle dashed horizontal grid + Y labels
    ctx.font = "600 10px Inter, sans-serif";
    [0, 50, 100].forEach(val => {
        const y = padTop + plotH - (val / 100) * plotH;
        ctx.save();
        ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(148, 163, 184, 0.14)";
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(padLeft, y);
        ctx.lineTo(w - 8, y);
        ctx.stroke();
        ctx.restore();
        ctx.fillStyle = isLight ? "#475569" : "#64748B";
        ctx.fillText(String(val), 6, y + 3);
    });

    if (timelineData.length < 2) {
        ctx.fillStyle = isLight ? "#475569" : "#64748B";
        ctx.font = "500 12px Inter, sans-serif";
        ctx.fillText("Waiting for live time-series telemetry...", padLeft + 8, h / 2 + 4);
        return;
    }

    const step = plotW / Math.max(1, timelineData.length - 1);
    const maxP = Math.max(10, ...timelineData.map(t => safeNum(t.people, 0)));

    const drawSeries = (points, strokeColor, gradTop, gradBot) => {
        ctx.save();
        ctx.beginPath();
        points.forEach((pt, i) => {
            if (i === 0) ctx.moveTo(pt.x, pt.y);
            else ctx.lineTo(pt.x, pt.y);
        });
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 2.2;
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        ctx.stroke();

        // Area fill
        const last = points[points.length - 1];
        const first = points[0];
        ctx.lineTo(last.x, padTop + plotH);
        ctx.lineTo(first.x, padTop + plotH);
        ctx.closePath();
        const grad = ctx.createLinearGradient(0, padTop, 0, padTop + plotH);
        grad.addColorStop(0, gradTop);
        grad.addColorStop(1, gradBot);
        ctx.fillStyle = grad;
        ctx.fill();
        ctx.restore();
    };

    const peoplePts = timelineData.map((d, i) => ({
        x: padLeft + i * step,
        y: padTop + plotH - (Math.min(maxP, Math.max(0, safeNum(d.people, 0))) / maxP) * plotH
    }));
    const riskPts = timelineData.map((d, i) => ({
        x: padLeft + i * step,
        y: padTop + plotH - (Math.min(100, Math.max(0, safeNum(d.risk, 0))) / 100.0) * plotH
    }));

    drawSeries(peoplePts, "#3B82F6", "rgba(59, 130, 246, 0.25)", "rgba(59, 130, 246, 0.0)");
    drawSeries(riskPts, "#F43F5E", "rgba(244, 63, 94, 0.22)", "rgba(244, 63, 94, 0.0)");

    // Crisp Legend
    ctx.font = "600 11px Inter, sans-serif";
    ctx.fillStyle = isLight ? "#2563EB" : "#60A5FA";
    ctx.fillText("● Occupancy", padLeft, 15);
    ctx.fillStyle = isLight ? "#E11D48" : "#FB7185";
    ctx.fillText("● Risk Score (0–100)", padLeft + 92, 15);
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
    const urlInput = document.getElementById("streamUrlInput");
    const streamUrl = urlInput ? urlInput.value.trim() : "";
    if (!streamUrl) {
        openSetupModal("VIDEO");
        return;
    }

    const totalGuards = explicitApprovedGuards
        ? syncGuardBudgetInputs(explicitApprovedGuards)
        : syncGuardBudgetInputs(getConfiguredTotalGuards());
    const modalPath = document.getElementById("modalStreamPathInput");
    if (modalPath) modalPath.value = streamUrl;
    setupUploadedFilePath = streamUrl;

    videoAnalysisFrozen = false;
    lastCompletedVideoResult = null;
    const banner = document.getElementById("videoCompleteBanner");
    if (banner) banner.style.display = "none";

    fetch("/api/camera/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            source: streamUrl,
            source_type: "VIDEO",
            total_guards: totalGuards
        })
    })
    .then(async res => {
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || data.message || "Could not start live video stream");
        return data;
    })
    .then(data => {
        timelineData = [];
        reloadVideoFeed();
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        } else {
            loadGuardDispatchStatus();
        }
    })
    .catch(err => {
        alert(`Live Video Stream error: ${err.message || err}`);
    });
}

function reloadVideoFeed() {
    const feed = activeTab === "live"
        ? document.getElementById("liveTabVideoFeed")
        : document.getElementById("liveVideoFeed");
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
                <td><strong>${escapeHtml(z.id)}</strong></td>
                <td>${escapeHtml(z.name)}</td>
                <td>${safeNum(z.capacity, 0)}</td>
                <td>${escapeHtml(z.expected_direction)}</td>
                <td>${safeNum(z.minimum_guards, 1)}</td>
                <td>
                    <button class="btn btn-secondary btn-delete-zone" data-zone-id="${escapeHtml(z.id)}" style="padding:4px 8px; font-size:0.75rem;">🗑️ Delete</button>
                </td>
            </tr>
            `;
        });
        tbody.innerHTML = html;

        const dispatchZoneSel = document.getElementById("dispatchZoneSelect");
        if (dispatchZoneSel && Array.isArray(zones) && zones.length > 0 && (!lastGuardDispatchData || !lastGuardDispatchData.allocations || lastGuardDispatchData.allocations.length === 0)) {
            const prevZ = dispatchZoneSel.value;
            dispatchZoneSel.innerHTML = zones.map(z =>
                `<option value="${escapeHtml(z.id)}">${escapeHtml(z.id)} — ${escapeHtml(z.name || z.id)}</option>`
            ).join("");
            if (prevZ && zones.some(z => z.id === prevZ)) {
                dispatchZoneSel.value = prevZ;
            }
        }
    });
}

function saveZoneForm() {
    const zid = (document.getElementById("zoneFormId").value || "").trim();
    const name = (document.getElementById("zoneFormName").value || "").trim();
    const cap = parseInt(document.getElementById("zoneFormCap").value, 10);
    const dir = document.getElementById("zoneFormDir").value;
    const minG = parseInt(document.getElementById("zoneFormMinGuards").value, 10);
    const x1 = parseFloat(document.getElementById("zoneFormX1").value);
    const y1 = parseFloat(document.getElementById("zoneFormY1").value);
    const x2 = parseFloat(document.getElementById("zoneFormX2").value);
    const y2 = parseFloat(document.getElementById("zoneFormY2").value);

    if (!zid || !name) {
        alert("Zone ID and Zone Name are required.");
        return;
    }
    if (!Number.isFinite(cap) || cap < 1) {
        alert("Capacity must be a positive integer.");
        return;
    }
    if (!Number.isFinite(minG) || minG < 0) {
        alert("Minimum guards must be 0 or greater.");
        return;
    }
    if (![x1, y1, x2, y2].every(Number.isFinite) || x2 <= x1 || y2 <= y1) {
        alert("Bounding coordinates must be valid numbers with X2 > X1 and Y2 > Y1.");
        return;
    }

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
    .then(async res => {
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            alert(`Failed to save zone: ${data.detail || data.message || res.statusText}`);
            return;
        }
        alert(`Zone ${zid} saved successfully!`);
        loadZonesList();
    })
    .catch(err => alert(`Error saving zone: ${err}`));
}

function deleteZoneAction(zid) {
    if (!zid) return;
    if (!confirm(`Are you sure you want to delete Zone ${zid}?`)) return;
    fetch(`/api/zones/${encodeURIComponent(zid)}`, { method: "DELETE" })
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
        syncGuardBudgetInputs(data.total_guards);
    });
}

function saveSettingsAction() {
    const conf = parseFloat(document.getElementById("confSlider").value);
    const guards = syncGuardBudgetInputs(document.getElementById("guardsInput").value);

    fetch("/api/settings", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
            confidence: conf,
            total_guards: guards
        })
    })
    .then(res => res.json())
    .then(() => {
        loadGuardDispatchStatus();
        alert("System settings updated successfully!");
    });
}

function loadSessionReport() {
    const container = document.getElementById("sessionReportDetails");
    if (!container) return;

    if (lastCompletedVideoResult) {
        const res = lastCompletedVideoResult;
        const vidPath = (res.video_metadata && (res.video_metadata.filepath || res.video_metadata.filename)) || res.video_path || "";
        container.innerHTML = `
        <div style="background:var(--bg-subsurface); border:1px solid var(--border-subtle); padding:16px; border-radius:8px; margin-bottom:16px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <h4 style="color:#10B981; margin:0;">✓ COMPLETE VIDEO FILE EVALUATION REPORT</h4>
                <span style="font-size:0.75rem; color:var(--text-muted);">${escapeHtml(vidPath)}</span>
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
    syncGuardBudgetInputs(getConfiguredTotalGuards());

    const directUrl = (document.getElementById("streamUrlInput") && document.getElementById("streamUrlInput").value.trim()) || "";
    if (directUrl) {
        setupUploadedFilePath = directUrl;
        const mp = document.getElementById("modalStreamPathInput");
        if (mp) mp.value = directUrl;
    }

    if (preferredType === "VIDEO") {
        switchSetupSourceType(directUrl ? "URL" : "UPLOAD");
    } else {
        switchSetupSourceType("LIVE");
    }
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
    statusEl.innerHTML = `<span style="color:#60A5FA;">Uploading ${escapeHtml(file.name)}...</span>`;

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
            statusEl.innerHTML = `<span style="color:#10B981;">✓ Video file loaded: <strong>${escapeHtml(data.file_name)}</strong></span>`;
        } else {
            statusEl.innerHTML = `<span style="color:#EF4444;">Upload failed: ${escapeHtml(data.detail || data.message)}</span>`;
        }
    })
    .catch(err => {
        statusEl.innerHTML = `<span style="color:#EF4444;">Upload error: ${escapeHtml(err)}</span>`;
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
            <td><strong>${escapeHtml(z.id)}</strong></td>
            <td>
                <input type="text" class="form-input zone-name-input" value="${escapeHtml(z.name)}" style="width:100%; min-width:250px;">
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
            syncGuardBudgetInputs(totalGuards);
            videoAnalysisFrozen = false;
            lastCompletedVideoResult = null;
            const banner = document.getElementById("videoCompleteBanner");
            if (banner) banner.style.display = "none";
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

// =========================================================================
// CENTRAL GUARD DEPLOYMENT BOARD (SIMPLIFIED VISUAL VIEW)
// =========================================================================
const boardSelectChoices = {};
let lastCentralBoardSig = "";

function renderCentralGuardBoard(ga) {
    const board = (ga && ga.deployment_board) || null;
    const roster = Array.isArray(ga && ga.roster) ? ga.roster : [];
    const activeAssignments = Array.isArray(ga && ga.active_assignments) ? ga.active_assignments : [];
    const allocs = Array.isArray(ga && ga.allocations) ? ga.allocations : [];

    let summary = board && board.summary ? board.summary : null;
    let zonesBoard = board && Array.isArray(board.zones_board) ? board.zones_board : [];
    let availablePool = board && Array.isArray(board.available_pool) ? board.available_pool : [];
    let inactivePool = board && Array.isArray(board.inactive_pool) ? board.inactive_pool : [];

    if (!summary || !zonesBoard.length) {
        const deployedIds = new Set(activeAssignments.map(a => a.guard_id));
        if (!availablePool.length) {
            availablePool = roster.filter(g => g.status === "AVAILABLE" && !deployedIds.has(g.guard_id));
        }
        if (!inactivePool.length) {
            inactivePool = roster.filter(g => g.status === "OFFLINE" || g.status === "UNAVAILABLE");
        }
        if (!summary) {
            summary = {
                total_guards: roster.length,
                deployed_guards: deployedIds.size,
                available_guards: availablePool.length,
            };
        }
        if (!zonesBoard.length && allocs.length) {
            zonesBoard = allocs.map(a => {
                const zid = a.zone_id || a.id;
                const zAsgs = activeAssignments.filter(asg => asg.zone_id === zid);
                return {
                    zone_id: zid,
                    zone_name: a.zone_name || a.name || zid,
                    people_count: a.people_count ?? 0,
                    risk_level: a.risk_level || "SAFE",
                    risk_score: a.risk_score ?? 0,
                    assigned_count: zAsgs.length,
                    required_count: a.ideal_required_guards ?? a.required_guards ?? a.minimum_guards ?? 1,
                    assigned_guards: zAsgs.map(asg => ({
                        guard_id: asg.guard_id,
                        guard_name: asg.guard_name || asg.guard_id,
                        status: "Deployed",
                        allocation_type: asg.allocation_type || (asg.manual ? "Manual" : "Automatic"),
                        assigned_at: asg.assigned_at || "",
                        zone_id: zid,
                    })),
                };
            });
        }
    }

    const setEl = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.innerText = String(val);
    };
    setEl("boardTotalGuards", summary.total_guards ?? 0);
    setEl("boardDeployedGuards", summary.deployed_guards ?? 0);
    setEl("boardAvailableGuards", summary.available_guards ?? 0);
    setEl("availablePoolCountBadge", `${availablePool.length} Ready`);

    const zoneContainer = document.getElementById("zoneGuardBoardContainer");
    const availContainer = document.getElementById("availableGuardPoolContainer");

    // Preserve active dropdown interaction: never destroy DOM while user is selecting from a board <select>
    const activeEl = document.activeElement;
    if (activeEl && activeEl.tagName === "SELECT" && (
        (zoneContainer && zoneContainer.contains(activeEl)) ||
        (availContainer && availContainer.contains(activeEl))
    )) {
        return;
    }

    // Skip redundant DOM rebuilds on 10Hz ticks when board state hasn't changed
    const sig = JSON.stringify({
        s: summary,
        z: zonesBoard.map(z => [z.zone_id, z.people_count, z.risk_level, z.assigned_count, z.required_count, (z.assigned_guards || []).map(g => [g.guard_id, g.allocation_type, g.assigned_at])]),
        a: availablePool.map(g => g.guard_id),
        i: inactivePool.map(g => [g.guard_id, g.raw_status]),
    });
    if (sig === lastCentralBoardSig) {
        return;
    }
    lastCentralBoardSig = sig;

    const zoneOptions = zonesBoard.length
        ? zonesBoard.map(z => ({ id: z.zone_id, name: z.zone_name }))
        : allocs.map(a => ({ id: a.zone_id, name: a.zone_name || a.zone_id }));

    if (zoneContainer) {
        if (!zonesBoard.length) {
            zoneContainer.innerHTML = `<div style="color:var(--text-muted); font-size:0.84rem; padding:10px;">No monitored zones loaded yet.</div>`;
        } else {
            zoneContainer.innerHTML = zonesBoard.map(z => {
                let rClass = "risk-safe";
                if (z.risk_level === "WARNING") rClass = "risk-warning";
                else if (z.risk_level === "HIGH RISK") rClass = "risk-high";
                else if (z.risk_level === "CRITICAL") rClass = "risk-critical";

                const guards = Array.isArray(z.assigned_guards) ? z.assigned_guards : [];
                const namesSummary = guards.length
                    ? guards.map(g => `${escapeHtml(g.guard_name)} (${escapeHtml(g.guard_id)})`).join(", ")
                    : "No guards deployed";

                const guardCardsHtml = guards.length
                    ? guards.map(g => {
                        const isManual = String(g.allocation_type || "").toLowerCase() === "manual";
                        const typeColor = isManual ? "#F59E0B" : "#38BDF8";
                        const typeLabel = isManual ? "Manual" : "Automatic";
                        const timeStr = g.assigned_at ? escapeHtml(String(g.assigned_at).replace("T", " ").slice(0, 19)) : "-";
                        const trSelId = `boardTrSel_${g.guard_id}`;
                        const savedTr = boardSelectChoices[trSelId];
                        const destList = zoneOptions.filter(o => o.id !== z.zone_id);
                        const destOpts = destList
                            .map(o => `<option value="${escapeHtml(o.id)}" ${savedTr === o.id ? "selected" : ""}>${escapeHtml(o.name)} (${escapeHtml(o.id)})</option>`)
                            .join("");
                        return `
                        <div style="background:var(--bg-subsurface); border:1px solid var(--border-subtle); border-left:3px solid #3B82F6; border-radius:8px; padding:8px 10px; margin-bottom:8px; box-sizing:border-box; overflow:hidden;">
                            <div style="display:flex; justify-content:space-between; align-items:center; gap:6px; flex-wrap:wrap;">
                                <div>
                                    <strong style="font-size:0.84rem;">${escapeHtml(g.guard_name)}</strong>
                                    <span style="font-size:0.74rem; color:var(--text-muted); margin-left:4px;">${escapeHtml(g.guard_id)}</span>
                                </div>
                                <div style="display:flex; gap:5px; align-items:center;">
                                    <span style="background:rgba(59,130,246,0.16); color:#60A5FA; padding:2px 7px; border-radius:999px; font-size:0.68rem; font-weight:700;">Deployed</span>
                                    <span style="background:rgba(148,163,184,0.14); color:${typeColor}; padding:2px 7px; border-radius:999px; font-size:0.68rem; font-weight:700;">${typeLabel}</span>
                                </div>
                            </div>
                            <div style="font-size:0.72rem; color:var(--text-muted); margin-top:4px;">Assigned: ${timeStr}</div>
                            <div style="display:flex; gap:6px; align-items:center; margin-top:6px; width:100%;">
                                ${destOpts ? `<select id="${escapeHtml(trSelId)}" class="form-select" style="flex:1; min-width:0; font-size:0.72rem; padding:4px 6px; height:auto;" onchange="boardSelectChoices['${escapeHtml(trSelId)}']=this.value">${destOpts}</select>
                                <button class="btn btn-secondary btn-xs" style="flex-shrink:0;" type="button" onclick="quickBoardTransferGuard('${escapeHtml(g.guard_id)}', '${escapeHtml(z.zone_id)}')">Transfer</button>` : ""}
                                <button class="btn btn-stop btn-xs" style="flex-shrink:0;" type="button" onclick="quickBoardReleaseGuard('${escapeHtml(g.guard_id)}', '${escapeHtml(z.zone_id)}')">Release</button>
                            </div>
                        </div>`;
                    }).join("")
                    : `<div style="font-size:0.78rem; color:var(--text-muted); padding:8px; border:1px dashed var(--border-subtle); border-radius:8px; text-align:center;">No guards assigned to this zone.</div>`;

                return `
                <div style="background:var(--bg-surface); border:1px solid var(--border-subtle); border-radius:12px; padding:12px 14px; box-sizing:border-box; overflow:hidden;">
                    <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:8px; margin-bottom:8px;">
                        <div>
                            <div style="font-weight:800; font-size:0.94rem;">${escapeHtml(z.zone_name)}</div>
                            <div style="font-size:0.74rem; color:var(--text-muted);">${escapeHtml(z.zone_id)} &middot; Crowd: <strong>${safeNum(z.people_count, 0)}</strong></div>
                        </div>
                        <span class="risk-tag ${rClass}">${escapeHtml(z.risk_level)}</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:0.78rem; margin-bottom:8px; padding:6px 8px; background:var(--bg-subsurface); border-radius:6px;">
                        <span>Assigned: <strong style="color:#3B82F6;">${safeNum(z.assigned_count, 0)}</strong></span>
                        <span>Required: <strong>${safeNum(z.required_count, 1)}</strong></span>
                    </div>
                    <div style="font-size:0.72rem; color:var(--text-muted); margin-bottom:8px;"><strong>Guards:</strong> ${namesSummary}</div>
                    <div>${guardCardsHtml}</div>
                </div>`;
            }).join("");
        }
    }

    if (availContainer) {
        if (!availablePool.length) {
            availContainer.innerHTML = `<div style="color:var(--text-muted); font-size:0.82rem;">No eligible unassigned guards available.</div>`;
        } else {
            availContainer.innerHTML = availablePool.map(g => {
                const asgSelId = `boardAssignSel_${g.guard_id}`;
                const savedAsg = boardSelectChoices[asgSelId];
                const zOpts = zoneOptions
                    .map(o => `<option value="${escapeHtml(o.id)}" ${savedAsg === o.id ? "selected" : ""}>${escapeHtml(o.name)} (${escapeHtml(o.id)})</option>`)
                    .join("");
                return `
                <div style="background:var(--bg-subsurface); border:1px solid var(--border-subtle); border-left:3px solid #10B981; border-radius:8px; padding:10px 12px; display:flex; flex-direction:column; gap:8px; box-sizing:border-box; overflow:hidden;">
                    <div>
                        <strong style="font-size:0.84rem;">${escapeHtml(g.guard_name)}</strong>
                        <div style="font-size:0.72rem; color:var(--text-muted);">${escapeHtml(g.guard_id)} &middot; <span style="color:#10B981; font-weight:700;">Available</span></div>
                    </div>
                    <div style="display:flex; gap:6px; align-items:center; width:100%;">
                        <select id="${escapeHtml(asgSelId)}" class="form-select" style="flex:1; min-width:0; font-size:0.74rem; padding:4px 8px; height:auto;" onchange="boardSelectChoices['${escapeHtml(asgSelId)}']=this.value">${zOpts || '<option value="ZONE_1">ZONE_1</option>'}</select>
                        <button class="btn btn-start btn-xs" style="flex-shrink:0; white-space:nowrap;" type="button" onclick="quickBoardAssignGuard('${escapeHtml(g.guard_id)}')">Assign Guard</button>
                    </div>
                </div>`;
            }).join("");
        }
    }

    const inactSec = document.getElementById("inactiveGuardPoolSection");
    const inactContainer = document.getElementById("inactiveGuardPoolContainer");
    if (inactSec && inactContainer) {
        if (!inactivePool.length) {
            inactSec.style.display = "none";
            inactContainer.innerHTML = "";
        } else {
            inactSec.style.display = "block";
            inactContainer.innerHTML = inactivePool.map(g => {
                const isOff = g.raw_status === "OFFLINE";
                const color = isOff ? "#64748B" : "#F59E0B";
                const lbl = isOff ? "Offline" : "Unavailable";
                return `<span style="background:var(--bg-subsurface); border:1px solid ${color}; color:${color}; padding:4px 10px; border-radius:999px; font-size:0.74rem; font-weight:600;">${escapeHtml(g.guard_name)} (${escapeHtml(g.guard_id)}) &middot; ${lbl}</span>`;
            }).join("");
        }
    }
}

function quickBoardAssignGuard(guardId) {
    const sel = document.getElementById(`boardAssignSel_${guardId}`);
    const zoneId = sel ? sel.value : "ZONE_1";
    if (!window.confirm(`Assign guard ${guardId} to ${zoneId}?`)) return;
    fetch("/api/guards/manual_assign", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ zone_id: zoneId, guard_ids: [guardId], reason: "Board quick assignment" })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Assignment failed");
        return data;
    })
    .then(data => {
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        } else {
            loadGuardDispatchStatus();
        }
    })
    .catch(err => alert(err.message || "Could not assign guard."));
}

function quickBoardTransferGuard(guardId, fromZone) {
    const sel = document.getElementById(`boardTrSel_${guardId}`);
    const toZone = sel ? sel.value : "";
    if (!toZone || toZone === fromZone) return;
    if (!window.confirm(`Transfer guard ${guardId} from ${fromZone} to ${toZone}?`)) return;
    fetch("/api/guards/transfer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ guard_id: guardId, to_zone_id: toZone, reason: `Board transfer from ${fromZone}` })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Transfer failed");
        return data;
    })
    .then(data => {
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        } else {
            loadGuardDispatchStatus();
        }
    })
    .catch(err => alert(err.message || "Could not transfer guard."));
}

function quickBoardReleaseGuard(guardId, zoneId) {
    if (!window.confirm(`Release guard ${guardId} from ${zoneId} back to Available Pool?`)) return;
    fetch("/api/guards/release", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ guard_id: guardId, reason: `Released from ${zoneId} via Deployment Board`, force: true })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Release failed");
        return data;
    })
    .then(data => {
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        } else {
            loadGuardDispatchStatus();
        }
    })
    .catch(err => alert(err.message || "Could not release guard."));
}

// =========================================================================
// HIGH / CRITICAL ALERT GUARD DEPLOYMENT CONFIRMATION POPUP
// =========================================================================
let activeHighAlertNotif = null;
let lastShownAlertNotifId = null;

function syncHighAlertConfirmationPopup(ga) {
    const list = Array.isArray(ga && ga.pending_alert_confirmations) ? ga.pending_alert_confirmations : [];
    const modal = document.getElementById("highAlertGuardModal");
    if (!modal) return;

    if (list.length === 0) {
        if (activeHighAlertNotif) {
            activeHighAlertNotif = null;
            modal.style.display = "none";
        }
        return;
    }

    const top = list[0];
    const isNew = !activeHighAlertNotif || activeHighAlertNotif.notification_id !== top.notification_id;
    activeHighAlertNotif = top;

    const card = document.getElementById("highAlertModalCard");
    const badge = document.getElementById("highAlertRiskBadge");
    const title = document.getElementById("highAlertTitleText");
    if (badge) {
        badge.innerText = top.risk_level || "HIGH RISK";
        badge.className = top.is_critical ? "risk-tag risk-critical" : "risk-tag risk-high";
    }
    if (card) {
        card.style.borderColor = top.is_critical ? "#EF4444" : "#F59E0B";
    }
    if (title) {
        title.innerText = top.is_critical
            ? "CRITICAL CROWD ALERT — Immediate Guard Confirmation"
            : "HIGH RISK Alert — Guard Deployment Confirmation";
    }

    const setEl = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.innerText = String(v);
    };
    setEl("highAlertZoneName", `${top.zone_name || top.zone_id} (${top.zone_id})`);
    setEl("highAlertTimestamp", String(top.timestamp || "").replace("T", " "));
    setEl("highAlertReasonText", top.reason || "High crowd risk detected.");
    setEl("highAlertCurrentGuards", top.current_guards ?? 0);
    setEl("highAlertRecAdd", `+${top.recommended_additional ?? 0}`);
    setEl("highAlertAvailCount", top.available_guards_count ?? 0);

    const shortageEl = document.getElementById("highAlertShortageBanner");
    if (shortageEl) {
        const sh = safeNum(top.shortage, 0);
        if (sh > 0) {
            shortageEl.style.display = "block";
            shortageEl.innerText = `Shortage Warning: ${top.recommended_additional} additional guard(s) recommended, but only ${top.available_guards_count} available (${sh} short).`;
        } else {
            shortageEl.style.display = "none";
        }
    }

    const deployBtn = document.getElementById("btnAlertDeployRecommended");
    if (deployBtn) {
        deployBtn.disabled = (top.available_guards_count || 0) <= 0;
    }

    // Refresh manual picker list only when opening a new notification so user checkboxes aren't wiped
    if (isNew || lastShownAlertNotifId !== top.notification_id) {
        lastShownAlertNotifId = top.notification_id;
        const picker = document.getElementById("highAlertManualPicker");
        if (picker) picker.style.display = "none";
        const listEl = document.getElementById("highAlertManualGuardList");
        if (listEl) {
            const avail = Array.isArray(top.available_guards) ? top.available_guards : [];
            listEl.innerHTML = avail.length
                ? avail.map(g => `
                    <label style="display:flex; align-items:center; gap:6px; font-size:0.78rem; padding:4px 6px; border:1px solid var(--border-subtle); border-radius:6px; cursor:pointer;">
                        <input type="checkbox" class="alert-manual-guard-cb" value="${escapeHtml(g.guard_id)}">
                        <span><strong>${escapeHtml(g.guard_name)}</strong> (${escapeHtml(g.guard_id)})</span>
                    </label>`).join("")
                : `<div style="font-size:0.78rem; color:var(--text-muted);">No eligible available guards.</div>`;
        }
    }

    modal.style.display = "flex";
}

function toggleManualAlertGuardPicker() {
    const picker = document.getElementById("highAlertManualPicker");
    if (picker) {
        picker.style.display = picker.style.display === "none" ? "block" : "none";
    }
}

function deployRecommendedAlertAction() {
    if (!activeHighAlertNotif) return;
    const n = activeHighAlertNotif;
    const countToDeploy = Math.min(n.recommended_additional || 1, n.available_guards_count || 0);
    if (countToDeploy <= 0) {
        alert("No available guards to deploy.");
        return;
    }
    if (!window.confirm(`Confirm deploying ${countToDeploy} recommended guard(s) to ${n.zone_name}?`)) return;

    fetch("/api/guards/alert_notifications/deploy_recommended", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ notification_id: n.notification_id })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Deployment failed");
        return data;
    })
    .then(data => {
        activeHighAlertNotif = null;
        const modal = document.getElementById("highAlertGuardModal");
        if (modal) modal.style.display = "none";
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        }
    })
    .catch(err => alert(err.message || "Could not deploy recommended guards."));
}

function deployManualAlertAction() {
    if (!activeHighAlertNotif) return;
    const checked = Array.from(document.querySelectorAll(".alert-manual-guard-cb:checked")).map(cb => cb.value);
    if (!checked.length) {
        alert("Please select at least one available guard.");
        return;
    }
    if (!window.confirm(`Deploy selected guard(s) (${checked.join(", ")}) to ${activeHighAlertNotif.zone_name}?`)) return;

    fetch("/api/guards/alert_notifications/deploy_manual", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            notification_id: activeHighAlertNotif.notification_id,
            guard_ids: checked,
            reason: `Manual ${activeHighAlertNotif.risk_level} confirmation`
        })
    })
    .then(async res => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Manual deployment failed");
        return data;
    })
    .then(data => {
        activeHighAlertNotif = null;
        const modal = document.getElementById("highAlertGuardModal");
        if (modal) modal.style.display = "none";
        if (data.guard_allocation) {
            applyGuardAllocationState(data.guard_allocation);
            renderGuardAllocations(data.guard_allocation.allocations || []);
            renderGuardDispatchPanel(data.guard_allocation);
        }
    })
    .catch(err => alert(err.message || "Could not deploy selected guards."));
}

function dismissHighAlertPopupAction() {
    const modal = document.getElementById("highAlertGuardModal");
    if (modal) modal.style.display = "none";
    if (!activeHighAlertNotif) return;
    const nid = activeHighAlertNotif.notification_id;
    activeHighAlertNotif = null;
    fetch("/api/guards/alert_notifications/dismiss", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ notification_id: nid })
    })
    .then(res => res.json())
    .then(data => {
        if (data && data.guard_allocation) {
            renderGuardDispatchPanel(data.guard_allocation);
        }
    })
    .catch(() => {});
}
