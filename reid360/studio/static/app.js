/* ReID-360 Command Center — Live Multi-Camera WebSocket & Canvas Controller */

const appState = {
  bootstrap: null,
  state: null,
  models: [],
  currentView: "dashboard",
  layoutMode: "grid", // "grid" | "focus"
  focusedCam: 6,
  selectedEdge: null,
  searchFilter: "",
  ws: null,
  lastFrameVer: -1,
};

const $ = (id) => document.getElementById(id);

function showToast(html, durationMs = 4500) {
  const el = $("toast");
  el.innerHTML = html;
  el.style.display = "block";
  clearTimeout(el._timer);
  el._timer = setTimeout(() => { el.style.display = "none"; }, durationMs);
}

async function postJSON(url, body = null) {
  const opts = { method: "POST", headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

// ==================== INITIALIZATION ====================
async function init() {
  const res = await fetch("/api/bootstrap");
  const data = await res.json();
  appState.bootstrap = data;
  appState.models = data.models || [];
  appState.state = data.state;

  // Populate Subject selector
  const sel = $("subject-select");
  sel.innerHTML = "";
  for (const s of data.subjects) {
    const opt = document.createElement("option");
    opt.value = s.subject_id;
    const tag = s.recommended ? "★ " : "";
    opt.textContent = `${tag}${s.label} (${s.num_cameras} cams · ${s.total_frames}f)`;
    if (s.subject_id === data.state.subject_id) opt.selected = true;
    sel.appendChild(opt);
  }

  // Pick initial focus camera as first camera in sequence
  if (data.state.camera_sequence && data.state.camera_sequence.length > 0) {
    appState.focusedCam = data.state.camera_sequence[0].cam_id;
  }

  buildCamGrid();
  buildFocusStrip();
  bindEvents();
  renderAll();
  connectWS();
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/stream`);
  appState.ws = ws;
  ws.onmessage = (ev) => {
    try {
      const snap = JSON.parse(ev.data);
      appState.state = snap;
      renderAll();
    } catch (err) {
      console.error("WS parse error:", err);
    }
  };
  ws.onclose = () => {
    setTimeout(connectWS, 1200);
  };
}

// ==================== BUILD STATIC CONTAINERS ====================
function buildCamGrid() {
  const grid = $("cam-grid");
  grid.innerHTML = "";
  for (const cam of appState.bootstrap.cameras) {
    const tile = document.createElement("div");
    tile.className = "cam-tile";
    tile.id = `cam-tile-${cam.id}`;
    tile.innerHTML = `
      <div class="cam-tile-head">
        <span>${cam.name}</span>
        <span class="cam-status-chip" id="cam-chip-${cam.id}">STANDBY</span>
      </div>
      <img id="cam-img-${cam.id}" src="/api/frame/${cam.id}?v=0" alt="${cam.name}" />
    `;
    tile.addEventListener("click", () => openFocusCam(cam.id));
    grid.appendChild(tile);
  }
}

function buildFocusStrip() {
  const strip = $("focus-strip");
  strip.innerHTML = "";
  for (const cam of appState.bootstrap.cameras) {
    const b = document.createElement("button");
    b.className = "focus-mini";
    b.id = `focus-mini-${cam.id}`;
    b.textContent = `Cam ${cam.id}`;
    b.addEventListener("click", () => {
      appState.focusedCam = cam.id;
      renderFocusView();
    });
    strip.appendChild(b);
  }
}

function openFocusCam(camId) {
  appState.focusedCam = camId;
  appState.layoutMode = "focus";
  renderLayoutToggle();
  renderFocusView();
}

// ==================== EVENT BINDINGS ====================
function bindEvents() {
  // Sidebar navigation
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const v = btn.dataset.view;
      appState.currentView = v;
      document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".view").forEach((sec) => sec.classList.toggle("active", sec.id === `view-${v}`));
      renderAll();
    });
  });

  // Layout switcher
  $("layout-grid").addEventListener("click", () => {
    appState.layoutMode = "grid";
    renderLayoutToggle();
  });
  $("layout-focus").addEventListener("click", () => {
    appState.layoutMode = "focus";
    renderLayoutToggle();
    renderFocusView();
  });
  $("btn-back-grid").addEventListener("click", () => {
    appState.layoutMode = "grid";
    renderLayoutToggle();
  });

  // Click directly on a person box inside the enlarged Focus View to lock Target ID!
  $("focus-img").addEventListener("click", async (e) => {
    const img = e.currentTarget;
    const rect = img.getBoundingClientRect();
    const rx = (e.clientX - rect.left) / Math.max(1, rect.width);
    const ry = (e.clientY - rect.top) / Math.max(1, rect.height);
    const boxes = (appState.state?.cam_boxes || {})[String(appState.focusedCam)] || [];
    for (const b of boxes) {
      if (!b.global_id) continue;
      const [x1, y1, x2, y2] = b.box;
      const px = rx * b.img_w;
      const py = ry * b.img_h;
      if (px >= x1 && px <= x2 && py >= y1 && py <= y2) {
        const snap = await postJSON("/api/target", { global_id: b.global_id });
        appState.state = snap;
        showToast(`Locked Target of Interest: <strong>${b.global_id}</strong>`);
        renderAll();
        return;
      }
    }
  });

  // Playback buttons
  $("btn-play").addEventListener("click", async () => {
    const playing = !appState.state?.playback?.playing;
    appState.state = await postJSON("/api/playback", { playing });
    renderAll();
  });
  $("btn-step").addEventListener("click", async () => {
    const stride = Number($("speed-select").value) || 2;
    appState.state = await postJSON(`/api/step?stride=${stride}`);
    renderAll();
  });
  $("btn-reset").addEventListener("click", async () => {
    appState.state = await postJSON("/api/reset");
    renderAll();
  });
  $("speed-select").addEventListener("change", async (e) => {
    appState.state = await postJSON("/api/playback", { stride: Number(e.target.value) });
    renderAll();
  });
  $("timeline-slider").addEventListener("change", async (e) => {
    appState.state = await postJSON(`/api/seek?step_idx=${Number(e.target.value)}`);
    renderAll();
  });

  // Subject switcher
  $("subject-select").addEventListener("change", async (e) => {
    const sid = Number(e.target.value);
    showToast(`Loading Subject ${String(sid).padStart(3, "0")} across 8 cameras...`, 2000);
    appState.state = await postJSON(`/api/session/${sid}?autoplay=true`);
    if (appState.state.camera_sequence?.length) {
      appState.focusedCam = appState.state.camera_sequence[0].cam_id;
    }
    renderAll();
  });

  // Search box filter
  $("global-search").addEventListener("input", (e) => {
    appState.searchFilter = e.target.value.trim().toLowerCase();
    renderActiveIdentities();
  });

  // Quick toggles in header
  $("btn-enhance").addEventListener("click", async () => {
    const next = !appState.state.settings.enhance_video;
    const r = await postJSON("/api/settings", { enhance_video: next });
    appState.state = r.state;
    showToast(`HD Video Enhancement: <strong>${next ? "ON (De-interlaced + Sharpened)" : "OFF (Raw PAL CCTV)"}</strong>`);
    renderAll();
  });
  $("btn-topo-gate").addEventListener("click", async () => {
    const next = !appState.state.settings.topology_gating;
    const r = await postJSON("/api/settings", { topology_gating: next });
    appState.state = r.state;
    showToast(`1-Hop Topology Gating: <strong>${next ? "ENABLED" : "DISABLED (Global Only)"}</strong>`);
    renderAll();
  });

  // Export MP4
  $("btn-export-mp4").addEventListener("click", async () => {
    const btn = $("btn-export-mp4");
    btn.disabled = true;
    btn.textContent = "Rendering MP4...";
    showToast("Rendering enhanced annotated MP4 clip with live YOLO26l + BoT-SORT + Re-ID...", 12000);
    try {
      const info = await postJSON("/api/export/mp4?stride=3&fps=12");
      showToast(
        `MP4 Ready (${info.frames} frames, ${info.handoffs} handoffs)! <a href="${info.download_url}" download>Download ${info.filename}</a>`,
        12000
      );
    } catch (err) {
      showToast(`Export error: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "⬇ Export MP4";
    }
  });

  // Query view controls
  $("query-id-select").addEventListener("change", async (e) => {
    appState.state = await postJSON("/api/target", { global_id: e.target.value });
    renderAll();
  });
  $("query-image-input").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    showToast("Extracting live GPU Re-ID embedding from uploaded image...", 2500);
    const r = await fetch("/api/query/image", { method: "POST", body: fd });
    const data = await r.json();
    appState.state = data.state;
    renderImageMatches(data.matches || []);
    renderAll();
  });
  $("btn-query-history").addEventListener("click", () => {
    document.querySelector('.nav-item[data-view="history"]').click();
  });
  $("btn-query-export").addEventListener("click", exportTargetJSON);
  $("btn-hist-json").addEventListener("click", exportTargetJSON);
  $("btn-hist-csv").addEventListener("click", exportTargetCSV);
  $("btn-jump-pred").addEventListener("click", () => {
    const t = getTargetIdentity();
    const nxt = t?.predicted_next?.[0]?.to_cam;
    if (nxt) {
      document.querySelector('.nav-item[data-view="dashboard"]').click();
      openFocusCam(nxt);
    }
  });

  // Settings controls
  $("set-enhance").addEventListener("change", (e) => updateSetting({ enhance_video: e.target.checked }));
  $("set-topo").addEventListener("change", (e) => updateSetting({ topology_gating: e.target.checked }));
  $("set-strict-topo").addEventListener("change", (e) => updateSetting({ strict_topology: e.target.checked }));
  $("set-gt-box").addEventListener("change", (e) => updateSetting({ show_gt_box: e.target.checked }));
  $("set-reid-thresh").addEventListener("input", (e) => { $("val-reid-thresh").textContent = Number(e.target.value).toFixed(2); });
  $("set-reid-thresh").addEventListener("change", (e) => updateSetting({ reid_threshold: Number(e.target.value) }));
  $("set-yolo-conf").addEventListener("input", (e) => { $("val-yolo-conf").textContent = Number(e.target.value).toFixed(2); });
  $("set-yolo-conf").addEventListener("change", (e) => updateSetting({ yolo_conf: Number(e.target.value) }));
}

async function updateSetting(patch) {
  const r = await postJSON("/api/settings", patch);
  appState.state = r.state;
  if (r.models) appState.models = r.models;
  renderAll();
}

function getTargetIdentity() {
  const s = appState.state;
  if (!s) return null;
  return (s.identities || []).find((x) => x.global_id === s.target_global_id) || (s.identities || [])[0] || null;
}

// ==================== MASTER RENDER ====================
function renderAll() {
  const s = appState.state;
  if (!s) return;

  // Header playback state
  const playing = !!s.playback?.playing;
  $("btn-play").textContent = playing ? "⏸ Pause" : "▶ Play Live";
  const slider = $("timeline-slider");
  slider.max = Math.max(1, (s.total_steps || 1) - 1);
  slider.value = Math.min(slider.max, s.step_idx || 0);
  $("frame-counter").textContent = `F:${String(s.frame_num || 0).padStart(4, "0")}`;

  // Header toggles
  const enh = !!s.settings?.enhance_video;
  const tg = !!s.settings?.topology_gating;
  $("btn-enhance").classList.toggle("active", enh);
  $("btn-enhance").textContent = `HD Enhance: ${enh ? "ON" : "OFF"}`;
  $("btn-topo-gate").classList.toggle("active", tg);
  $("btn-topo-gate").textContent = `Topology: ${tg ? "ON" : "OFF"}`;

  // Sidebar model badge & alert badge
  const activeModel = appState.models.find((m) => m.id === s.settings?.reid_model);
  $("sidebar-model-name").textContent = activeModel ? activeModel.short_name : s.settings?.reid_model;
  const activeAlerts = (s.alerts || []).filter((a) => a.status === "ACTIVE").length;
  const ab = $("nav-alert-badge");
  ab.style.display = activeAlerts > 0 ? "inline-block" : "none";
  ab.textContent = String(activeAlerts);

  // Footer Telemetry
  const tel = s.telemetry || {};
  $("sb-gpu").textContent = `GPU: ${tel.device || "CPU"}`;
  $("sb-vram").textContent = `VRAM: ${tel.vram_mb || 0} MB`;
  $("sb-ids").textContent = `Identities: ${tel.num_identities || 0}`;
  $("sb-handoffs").textContent = `Handoffs: ${tel.num_handoffs || 0}`;
  $("sb-lat").textContent = `YOLO: ${tel.yolo_ms || 0}ms · Re-ID: ${tel.reid_ms || 0}ms · Enhance: ${tel.enhance_ms || 0}ms`;
  $("sb-fps").textContent = `${tel.fps || 0} FPS`;

  // Refresh camera frames when frame_version ticks
  const ver = s.playback?.frame_version ?? 0;
  const frameChanged = ver !== appState.lastFrameVer;
  if (frameChanged) appState.lastFrameVer = ver;

  renderLayoutToggle();
  if (appState.currentView === "dashboard") {
    renderCamWall(frameChanged, ver);
    if (appState.layoutMode === "focus") renderFocusView(ver);
    renderActiveIdentities();
    renderHandoffEvents();
  } else if (appState.currentView === "query") {
    renderQueryView();
  } else if (appState.currentView === "history") {
    renderHistoryView();
  } else if (appState.currentView === "topology") {
    renderTopologyView();
  } else if (appState.currentView === "alerts") {
    renderAlertsView();
  } else if (appState.currentView === "settings") {
    renderSettingsView();
  }
}

function renderLayoutToggle() {
  const isFocus = appState.layoutMode === "focus";
  $("layout-grid").classList.toggle("active", !isFocus);
  $("layout-focus").classList.toggle("active", isFocus);
  $("cam-grid").style.display = isFocus ? "none" : "grid";
  $("cam-focus-wrap").style.display = isFocus ? "block" : "none";
}

function renderCamWall(frameChanged, ver) {
  const s = appState.state;
  const activeSet = new Set(s.active_cams || []);
  const target = getTargetIdentity();
  const targetCams = new Set(target?.active_cams || []);

  for (let c = 1; c <= 8; c++) {
    const tile = $(`cam-tile-${c}`);
    const chip = $(`cam-chip-${c}`);
    const img = $(`cam-img-${c}`);
    if (!tile) continue;
    const isAct = activeSet.has(c);
    const hasTgt = targetCams.has(c);
    tile.classList.toggle("active-cam", isAct);
    tile.classList.toggle("has-target", hasTgt);
    chip.textContent = hasTgt ? `TARGET · ${target.global_id}` : isAct ? "ACTIVE" : "STANDBY";
    if (frameChanged && (isAct || ver <= 1)) {
      img.src = `/api/frame/${c}?v=${ver}`;
    }
  }
}

function renderFocusView(ver = appState.lastFrameVer) {
  const s = appState.state;
  const c = appState.focusedCam;
  const activeSet = new Set(s.active_cams || []);
  const target = getTargetIdentity();
  const targetCams = new Set(target?.active_cams || []);

  // Auto-follow option? Only update image src cleanly
  const camObj = appState.bootstrap.cameras.find((x) => x.id === c);
  $("focus-cam-title").textContent = camObj ? camObj.name : `Cam ${c}`;
  $("focus-status").textContent = targetCams.has(c) ? `TARGET LOCK · ${target.global_id}` : activeSet.has(c) ? "ACTIVE" : "STANDBY";
  $("focus-status").style.background = targetCams.has(c) ? "#ef4444" : activeSet.has(c) ? "#10b981" : "#475569";
  $("focus-img").src = `/api/frame/${c}?v=${ver}`;

  for (let i = 1; i <= 8; i++) {
    const m = $(`focus-mini-${i}`);
    if (!m) continue;
    m.classList.toggle("selected", i === c);
    m.classList.toggle("active-cam", activeSet.has(i));
    m.classList.toggle("has-target", targetCams.has(i));
  }
}

function renderActiveIdentities() {
  const s = appState.state;
  const list = $("active-identities-list");
  const filter = appState.searchFilter;
  const items = (s.identities || []).filter((it) => {
    if (!filter) return true;
    return it.global_id.toLowerCase().includes(filter) || it.last_zone.toLowerCase().includes(filter);
  });
  $("rp-id-count").textContent = String(items.length);

  list.innerHTML = "";
  for (const it of items) {
    const div = document.createElement("div");
    div.className = `id-card${it.is_target ? " is-target" : ""}`;
    const pillCls = it.is_target ? "pill-red" : it.active ? "pill-green" : "pill-slate";
    div.innerHTML = `
      <img src="${it.latest_crop || it.thumbnail || ""}" alt="${it.global_id}" />
      <div class="id-card-body">
        <div class="id-card-top">
          <span class="id-card-name">${it.is_target ? "🎯 " : ""}${it.global_id}</span>
          <span class="pill ${pillCls}">${it.confidence}%</span>
        </div>
        <div class="id-card-zone">${it.last_zone}</div>
        <div class="id-card-foot">
          <span>${it.trail.length} cam hops · F:${it.last_frame}</span>
          <strong style="color:${it.active ? "#059669" : "#64748b"}">${it.active ? "Tracking..." : "Idle"}</strong>
        </div>
      </div>
    `;
    div.addEventListener("click", async () => {
      appState.state = await postJSON("/api/target", { global_id: it.global_id });
      showToast(`Target switched to <strong>${it.global_id}</strong>`);
      renderAll();
    });
    list.appendChild(div);
  }
}

function renderHandoffEvents() {
  const s = appState.state;
  const evs = s.events || [];
  $("handoff-count-pill").textContent = `${s.telemetry?.num_handoffs || 0} Handoffs`;

  const banner = $("handoff-banner");
  const latestHandoff = evs.find((e) => e.event_type === "CROSS_CAM_HANDOFF");
  if (latestHandoff) {
    $("handoff-banner-text").textContent = latestHandoff.message;
    banner.classList.toggle("flash", Math.abs((s.frame_num || 0) - latestHandoff.frame_num) < 25);
  } else if (evs.length > 0) {
    $("handoff-banner-text").textContent = evs[0].message;
    banner.classList.remove("flash");
  }

  const box = $("dashboard-events");
  box.innerHTML = "";
  for (const e of evs.slice(0, 14)) {
    const isH = e.event_type === "CROSS_CAM_HANDOFF";
    const row = document.createElement("div");
    row.className = `ev-row${isH ? " handoff" : ""}`;
    const bColor = isH ? "background:#059669;color:#fff" : e.event_type === "TARGET_LOCKED" ? "background:#dc2626;color:#fff" : "background:#e2e8f0;color:#334155";
    row.innerHTML = `
      <span class="ev-frame">F:${String(e.frame_num).padStart(4, "0")}</span>
      <span class="ev-badge" style="${bColor}">${isH ? "RE-ID HANDOFF" : e.event_type}</span>
      <span>${e.message}</span>
    `;
    box.appendChild(row);
  }
}

// ==================== QUERY VIEW ====================
function renderQueryView() {
  const s = appState.state;
  const sel = $("query-id-select");
  const prevVal = sel.value;
  sel.innerHTML = "";
  for (const it of s.identities || []) {
    const o = document.createElement("option");
    o.value = it.global_id;
    o.textContent = `${it.global_id} — ${it.last_zone} (${it.trail.length} cams)${it.is_target ? " [TARGET]" : ""}`;
    if (it.global_id === s.target_global_id) o.selected = true;
    sel.appendChild(o);
  }

  const t = getTargetIdentity();
  if (!t) return;

  $("qr-id-badge").textContent = `ID: ${t.global_id}`;
  $("qr-status").textContent = t.active ? "STATUS: TRACKING ACTIVE" : "STATUS: LAST SEEN IN GALLERY";
  $("qr-conf-pill").textContent = `CONFIDENCE ${t.confidence}%`;
  $("qr-init-img").src = t.thumbnail || "";
  $("qr-latest-img").src = t.latest_crop || t.thumbnail || "";
  $("qr-last-loc").textContent = t.last_zone;
  $("qr-last-frame").textContent = `Frame ${t.last_frame}`;
  $("qr-cams-count").textContent = `${t.trail.length} Camera Nodes`;
  const m = appState.models.find((x) => x.id === s.settings?.reid_model);
  $("qr-model-label").textContent = m ? m.short_name : s.settings?.reid_model;

  // Predicted next location ring
  const preds = t.predicted_next || [];
  const top = preds[0];
  const pct = top ? top.probability : 0;
  $("pred-pct").textContent = `${Math.round(pct)}%`;
  const circ = 2 * Math.PI * 48;
  $("pred-ring-fg").style.strokeDashoffset = String(circ * (1 - pct / 100));
  $("pred-dest-name").textContent = top ? top.zone : "No outgoing edge";
  $("pred-dest-eta").textContent = top
    ? `Avg transition lag: ${top.avg_gap_sec}s (${top.avg_gap_frames} frames · ${top.count} observed walks)`
    : "";

  const alts = $("pred-alts");
  alts.innerHTML = "";
  for (const p of preds.slice(1, 4)) {
    const d = document.createElement("div");
    d.className = "pred-alt-row";
    d.innerHTML = `<span>${p.zone}</span><strong>${p.probability}%</strong>`;
    alts.appendChild(d);
  }

  $("qr-trail-count").textContent = `${t.trail.length} Node Trail`;
  renderTrailFlow($("qr-trail-flow"), t.trail);
}

function renderImageMatches(matches) {
  const card = $("img-query-results-card");
  const grid = $("img-query-matches");
  if (!matches.length) {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";
  grid.innerHTML = "";
  for (const m of matches.slice(0, 4)) {
    const tile = document.createElement("div");
    tile.className = "img-match-tile";
    tile.innerHTML = `
      <img src="${m.thumbnail || m.latest_crop || ""}" alt="${m.global_id}" />
      <strong>${m.global_id}</strong>
      <div class="pill pill-green" style="margin-top:4px">${m.similarity}% match</div>
      <div class="muted-xs" style="margin-top:4px">${m.last_zone}</div>
    `;
    tile.addEventListener("click", async () => {
      appState.state = await postJSON("/api/target", { global_id: m.global_id });
      renderAll();
    });
    grid.appendChild(tile);
  }
}

function renderTrailFlow(container, trail) {
  container.innerHTML = "";
  if (!trail || !trail.length) {
    container.innerHTML = '<span class="muted-xs">No movement trail recorded yet. Press Play Live to stream.</span>';
    return;
  }
  trail.forEach((seg, idx) => {
    const node = document.createElement("div");
    node.className = `trail-node${idx === trail.length - 1 ? " current" : ""}`;
    node.innerHTML = `
      <div class="trail-node-cam">Cam ${seg.cam_id}</div>
      <div class="trail-node-meta">BoT T-${String(seg.local_id).padStart(2, "0")} · ${seg.confidence}%</div>
      <div class="trail-node-meta">F:${seg.entry_frame}–${seg.exit_frame}</div>
    `;
    container.appendChild(node);
    if (idx < trail.length - 1) {
      const arr = document.createElement("span");
      arr.className = "trail-arrow";
      arr.textContent = "→";
      container.appendChild(arr);
    }
  });
}

// ==================== TRACK HISTORY VIEW ====================
function renderHistoryView() {
  const t = getTargetIdentity();
  if (!t) return;
  $("hist-thumb").src = t.thumbnail || "";
  $("hist-id").textContent = t.global_id;
  $("hist-first").textContent = `Cam ${t.first_cam} · F:${t.first_frame}`;
  $("hist-last").textContent = `Cam ${t.last_cam} · F:${t.last_frame}`;
  $("hist-metrics").textContent = `${t.trail.length} Nodes · ${t.total_frames} frames`;

  renderTrailFlow($("hist-trail-flow"), t.trail);
  $("hist-rows-count").textContent = `${t.trail.length} segments`;

  const tbody = $("hist-table-body");
  tbody.innerHTML = "";
  for (const seg of t.trail) {
    const tr = document.createElement("tr");
    const isH = seg.handoff_type === "CROSS_CAM_HANDOFF";
    const badgeCls = isH ? "pill-green" : seg.handoff_type === "INITIAL_LOCK" ? "pill-blue" : "pill-amber";
    tr.innerHTML = `
      <td><strong>${seg.zone}</strong></td>
      <td class="mono-xs">C${seg.cam_id}:T-${String(seg.local_id).padStart(2, "0")}</td>
      <td class="mono-xs">Frame ${seg.entry_frame}</td>
      <td class="mono-xs">Frame ${seg.exit_frame}</td>
      <td>
        <div class="conf-bar-wrap">
          <div class="conf-bar"><div class="conf-fill" style="width:${Math.min(100, seg.confidence)}%"></div></div>
          <strong>${seg.confidence}%</strong>
        </div>
      </td>
      <td><span class="pill ${badgeCls}">${seg.handoff_type}${seg.via_1hop ? " · 1-HOP" : ""}</span></td>
    `;
    tbody.appendChild(tr);
  }
}

// ==================== TOPOLOGY SVG VIEW ====================
function renderTopologyView() {
  const svg = $("topo-svg");
  const topo = appState.bootstrap.topology;
  const fp = topo.floorplan;
  const cams = fp.cameras || {};
  const s = appState.state;
  const activeSet = new Set(s.active_cams || []);
  const target = getTargetIdentity();
  const targetCams = new Set(target?.active_cams || []);
  const targetLastCam = target?.last_cam || null;
  const targetNeighbors = new Set((topo.adjacency?.[String(targetLastCam)] || []).map(Number));

  const [bx1, by1, bx2, by2] = fp.building_rect || [90, 80, 900, 390];
  const [ex1, ey1, ex2, ey2] = fp.elevators_rect || [90, 265, 225, 390];

  let out = `
    <defs>
      <pattern id="cad-grid" width="25" height="25" patternUnits="userSpaceOnUse">
        <path d="M 25 0 L 0 0 0 25" fill="none" stroke="#e8eef5" stroke-width="1"/>
      </pattern>
    </defs>
    <rect width="1000" height="460" fill="url(#cad-grid)"/>
    <rect x="${bx1}" y="${by1}" width="${bx2 - bx1}" height="${by2 - by1}" fill="#ffffff" stroke="#1e293b" stroke-width="3" rx="4"/>
    <rect x="${ex1}" y="${ey1}" width="${ex2 - ex1}" height="${ey2 - ey1}" fill="#f1f5f9" stroke="#64748b" stroke-width="1.5"/>
    <text x="${(ex1 + ex2) / 2}" y="${(ey1 + ey2) / 2 + 4}" text-anchor="middle" font-size="11" font-weight="700" fill="#64748b">ELEVATORS</text>
  `;

  // FOV Cones
  for (const key of Object.keys(cams)) {
    const c = cams[key];
    const rad = c.radius * 0.58;
    const half = c.fov_deg / 2;
    const a1 = ((c.yaw_deg - half) * Math.PI) / 180;
    const a2 = ((c.yaw_deg + half) * Math.PI) / 180;
    const x1 = c.x + rad * Math.cos(a1);
    const y1 = c.y + rad * Math.sin(a1);
    const x2 = c.x + rad * Math.cos(a2);
    const y2 = c.y + rad * Math.sin(a2);
    const isT = targetCams.has(c.id) || targetLastCam === c.id;
    const fill = isT ? "rgba(239,68,68,0.18)" : activeSet.has(c.id) ? "rgba(16,185,129,0.15)" : "rgba(37,99,235,0.08)";
    out += `<path d="M ${c.x} ${c.y} L ${x1.toFixed(1)} ${y1.toFixed(1)} A ${rad} ${rad} 0 0 1 ${x2.toFixed(1)} ${y2.toFixed(1)} Z" fill="${fill}" stroke="none"/>`;
  }

  // Edges from edge_stats
  for (const e of topo.edge_stats || []) {
    const ca = cams[String(e.cam_a)];
    const cb = cams[String(e.cam_b)];
    if (!ca || !cb) continue;
    const isHot = (targetLastCam === e.cam_a && targetNeighbors.has(e.cam_b)) || (targetLastCam === e.cam_b && targetNeighbors.has(e.cam_a));
    const stroke = isHot ? "#2563eb" : "#cbd5e1";
    const sw = isHot ? 3.5 : 2;
    const dash = isHot ? 'stroke-dasharray="7 5"' : "";
    out += `<line class="topo-edge" data-a="${e.cam_a}" data-b="${e.cam_b}" x1="${ca.x}" y1="${ca.y}" x2="${cb.x}" y2="${cb.y}" stroke="${stroke}" stroke-width="${sw}" ${dash} style="cursor:pointer"/>`;
    const mx = (ca.x + cb.x) / 2;
    const my = (ca.y + cb.y) / 2;
    out += `<rect x="${mx - 22}" y="${my - 9}" width="44" height="17" rx="4" fill="#ffffff" stroke="${stroke}" stroke-width="1"/>`;
    out += `<text x="${mx}" y="${my + 3}" text-anchor="middle" font-size="9.5" font-weight="700" fill="${isHot ? "#1d4ed8" : "#475569"}">${e.consecutive_transitions} tr</text>`;
  }

  // Camera Nodes
  for (const key of Object.keys(cams)) {
    const c = cams[key];
    const isT = targetCams.has(c.id) || targetLastCam === c.id;
    const isAct = activeSet.has(c.id);
    const ring = isT ? "#ef4444" : isAct ? "#10b981" : "#1e293b";
    if (isT) {
      out += `<circle cx="${c.x}" cy="${c.y}" r="28" fill="rgba(239,68,68,0.16)"/>`;
    }
    out += `<g class="topo-node" data-cam="${c.id}" style="cursor:pointer">
      <circle cx="${c.x}" cy="${c.y}" r="20" fill="#ffffff" stroke="${ring}" stroke-width="3.5"/>
      <text x="${c.x}" y="${c.y + 4}" text-anchor="middle" font-size="12" font-weight="800" fill="#0f172a">C${c.id}</text>
      <text x="${c.x}" y="${c.y + 34}" text-anchor="middle" font-size="10" font-weight="700" fill="#334155">${c.zone}</text>
    </g>`;
  }

  svg.innerHTML = out;

  svg.querySelectorAll(".topo-edge").forEach((el) => {
    el.addEventListener("click", () => {
      const a = Number(el.dataset.a);
      const b = Number(el.dataset.b);
      const stat = (topo.edge_stats || []).find((x) => x.cam_a === a && x.cam_b === b);
      renderTopoEdgeDetail(a, b, stat);
    });
  });
  svg.querySelectorAll(".topo-node").forEach((el) => {
    el.addEventListener("click", () => {
      const c = Number(el.dataset.cam);
      renderTopoNodeDetail(c);
    });
  });
}

function renderTopoEdgeDetail(a, b, stat) {
  const probsA = appState.bootstrap.transition_probs?.[String(a)] || [];
  const pAB = probsA.find((x) => x.to_cam === b);
  $("topo-edge-details").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;padding:10px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;margin-bottom:12px">
      <strong>Cam ${a}</strong>
      <span class="pill pill-blue">1-HOP EDGE</span>
      <strong>Cam ${b}</strong>
    </div>
    <div class="setting-row"><span>Observed Transitions</span><strong>${stat?.consecutive_transitions || 0}</strong></div>
    <div class="setting-row"><span>Simultaneous FOV Overlaps</span><strong>${stat?.simultaneous_overlaps || 0}</strong></div>
    <div class="setting-row"><span>Transition Prob (C${a}→C${b})</span><strong>${pAB ? pAB.probability + "%" : "—"}</strong></div>
    <div class="setting-row"><span>Avg Travel Lag</span><strong>${pAB ? pAB.avg_gap_sec + "s" : "—"}</strong></div>
  `;
}

function renderTopoNodeDetail(camId) {
  const probs = appState.bootstrap.transition_probs?.[String(camId)] || [];
  const camObj = appState.bootstrap.cameras.find((x) => x.id === camId);
  let rows = probs
    .map((p) => `<div class="pred-alt-row"><span>→ Cam ${p.to_cam} (${p.is_1hop ? "1-Hop" : "2-Hop"})</span><strong>${p.probability}% · ${p.avg_gap_sec}s</strong></div>`)
    .join("");
  $("topo-edge-details").innerHTML = `
    <div style="margin-bottom:10px"><strong>${camObj?.name || "Cam " + camId}</strong></div>
    <div class="field-label">OUTGOING TRANSITION PROBABILITIES</div>
    <div class="pred-alts">${rows || '<span class="muted-xs">No outgoing edges</span>'}</div>
    <button class="btn btn-navy full-w" id="topo-jump-cam">Open Live Feed in Focus View</button>
  `;
  $("topo-jump-cam").addEventListener("click", () => {
    document.querySelector('.nav-item[data-view="dashboard"]').click();
    openFocusCam(camId);
  });
}

// ==================== ALERTS VIEW ====================
function renderAlertsView() {
  const s = appState.state;
  const alerts = s.alerts || [];
  const activeCount = alerts.filter((a) => a.status === "ACTIVE").length;
  $("alerts-active-pill").textContent = `${activeCount} Active`;
  const m = appState.models.find((x) => x.id === s.settings?.reid_model);
  $("kpi-rank1").textContent = m ? m.rank1 : "—";
  $("kpi-latency").textContent = `${s.telemetry?.total_ms || 0} ms`;

  const tbody = $("alerts-table-body");
  tbody.innerHTML = "";
  if (!alerts.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted-xs">No timeout alerts triggered — target tracked smoothly across cameras.</td></tr>';
    return;
  }
  for (const a of alerts) {
    const tr = document.createElement("tr");
    const cls = a.status === "ACTIVE" ? "pill-red" : "pill-green";
    tr.innerHTML = `
      <td class="mono-xs">${a.alert_id}</td>
      <td><strong>${a.global_id}</strong></td>
      <td>${a.last_zone}</td>
      <td>${a.expected_zone}</td>
      <td class="mono-xs">${a.gap_sec}s (${a.gap_frames}f)</td>
      <td><span class="pill ${cls}">${a.status}</span></td>
    `;
    tbody.appendChild(tr);
  }
}

// ==================== SETTINGS VIEW ====================
function renderSettingsView() {
  const s = appState.state;
  const list = $("settings-model-list");
  list.innerHTML = "";
  for (const m of appState.models) {
    const div = document.createElement("div");
    div.className = `model-opt${m.id === s.settings?.reid_model ? " active" : ""}`;
    div.innerHTML = `
      <div>
        <strong>${m.display_name}</strong>
        <div class="muted-xs">Embedding: ${m.dim}-D · Global Rank-1: ${m.rank1} · Speed: ${m.fps}</div>
      </div>
      <span class="pill ${m.id === s.settings?.reid_model ? "pill-blue" : "pill-slate"}">${m.id === s.settings?.reid_model ? "ACTIVE" : "LOAD"}</span>
    `;
    div.addEventListener("click", async () => {
      if (m.id === s.settings?.reid_model) return;
      showToast(`Loading ${m.short_name} on GPU...`, 3500);
      await updateSetting({ reid_model: m.id });
      showToast(`Switched live Re-ID engine to <strong>${m.short_name}</strong>`);
    });
    list.appendChild(div);
  }

  $("set-enhance").checked = !!s.settings?.enhance_video;
  $("set-topo").checked = !!s.settings?.topology_gating;
  $("set-strict-topo").checked = !!s.settings?.strict_topology;
  $("set-gt-box").checked = !!s.settings?.show_gt_box;
  $("set-reid-thresh").value = s.settings?.reid_threshold ?? 0.63;
  $("val-reid-thresh").textContent = Number(s.settings?.reid_threshold ?? 0.63).toFixed(2);
  $("set-yolo-conf").value = s.settings?.yolo_conf ?? 0.35;
  $("val-yolo-conf").textContent = Number(s.settings?.yolo_conf ?? 0.35).toFixed(2);
}

// ==================== EXPORT HELPERS ====================
function exportTargetJSON() {
  const t = getTargetIdentity();
  if (!t) return;
  const blob = new Blob([JSON.stringify(t, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `reid360_${t.global_id}_subject_${appState.state.subject_id}.json`;
  a.click();
}

function exportTargetCSV() {
  const t = getTargetIdentity();
  if (!t) return;
  const rows = [["global_id", "cam_id", "zone", "local_track_id", "entry_frame", "exit_frame", "confidence_pct", "handoff_type", "via_1hop"]];
  for (const seg of t.trail) {
    rows.push([t.global_id, seg.cam_id, `"${seg.zone}"`, seg.local_id, seg.entry_frame, seg.exit_frame, seg.confidence, seg.handoff_type, seg.via_1hop]);
  }
  const blob = new Blob([rows.map((r) => r.join(",")).join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `reid360_${t.global_id}_trail.csv`;
  a.click();
}

init();
