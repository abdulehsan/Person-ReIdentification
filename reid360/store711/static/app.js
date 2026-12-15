/* 711 Super Store 30-Min Pipeline Monitor, Annotator & 2-Floor Journey Studio */

const state = {
  topology: null,
  status: null,
  clustersData: null,
  selectedClusterId: null,
  checkedIds: new Set(),
  activeTab: "live",
  lastPreviewVer: -1,
  lastClusterReloadAt: 0,
  lbItems: [],
  lbIdx: 0,
  lbSceneMode: false,
};

const $ = (id) => document.getElementById(id);

function toast(msg, ms = 3200) {
  const el = $("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.style.display = "none"; }, ms);
}

async function postJSON(url, body = {}) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

function fmtSec(sec) {
  if (sec === null || sec === undefined) return "—";
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}m ${String(s).padStart(2, "0")}s`;
}

// ==================== INIT ====================
async function init() {
  const boot = await (await fetch("/api/bootstrap")).json();
  state.topology = boot.topology;
  state.status = boot.status;
  bindEvents();
  renderStatus();
  if (typeof window.initLiveAnnotator === "function") {
    await window.initLiveAnnotator(boot);
  }
  if (boot.status.has_clusters) {
    await loadClusters();
  }
  connectWS();
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/status`);
  ws.onmessage = async (ev) => {
    const prevStage = state.status?.stage;
    state.status = JSON.parse(ev.data);
    renderStatus();
    if (prevStage !== "done" && state.status.stage === "done") {
      toast("30-Minute Pipeline Finished! Clusters ready in Verify & Annotate.");
      await loadClusters();
    }
  };
  ws.onclose = () => setTimeout(connectWS, 1500);
}

function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.addEventListener("click", async () => {
      const t = b.dataset.tab;
      state.activeTab = t;
      document.querySelectorAll(".tab-btn").forEach((x) => x.classList.toggle("active", x === b));
      document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${t}`));
      if ((t === "annotate" || t === "analytics") && !state.clustersData) {
        await loadClusters();
      }
      if (t === "analytics") renderAnalytics();
    });
  });

  $("btn-start").addEventListener("click", async () => {
    const cfg = {
      duration_sec: Number($("cfg-duration").value),
      sample_fps: 2.0,
      reid_model: $("cfg-model").value,
      reid_threshold: Number($("recluster-thresh").value),
      topology_gating: $("recluster-topo").checked,
      force_restart: false,
    };
    state.status = await postJSON("/api/pipeline/start", cfg);
    toast("Started 711 Store pipeline on GPU!");
    renderStatus();
  });

  $("btn-pause").addEventListener("click", async () => {
    state.status = await postJSON("/api/pipeline/pause");
    renderStatus();
  });

  $("btn-stop").addEventListener("click", async () => {
    state.status = await postJSON("/api/pipeline/stop");
    toast("Stopping after current batch (completed cameras stay saved).");
    renderStatus();
  });

  $("btn-recluster-early").addEventListener("click", async () => {
    toast("Running TransReID-SSL + Rev 4.0 clustering on completed cameras...", 6000);
    try {
      const res = await postJSON("/api/pipeline/recluster", {
        reid_threshold: Number($("recluster-thresh").value),
        topology_gating: $("recluster-topo").checked,
        reid_model: $("cfg-model").value,
        rerun_embeddings: true,
      });
      state.clustersData = { ready: true, ...res };
      toast(`Clustered ${res.summary.total_clusters} Global IDs!`);
      renderAnnotate();
      renderAnalytics();
    } catch (e) {
      toast("Need at least 1 completed camera first.");
    }
  });

  $("recluster-thresh").addEventListener("input", (e) => {
    $("recluster-thresh-val").textContent = Number(e.target.value).toFixed(2);
  });

  $("btn-recluster").addEventListener("click", async () => {
    const conf = state.clustersData?.summary?.confirmed_shoppers || 0;
    const msg = conf > 0
      ? `Re-cluster unverified tracklets at threshold ${$("recluster-thresh").value}?\n\nYour ${conf} Confirmed Shoppers (and Staff/Mannequin labels) will stay LOCKED and a backup will be saved first.`
      : `Re-cluster at threshold ${$("recluster-thresh").value}? (An automatic backup is saved first.)`;
    if (!confirm(msg)) return;
    toast("Re-clustering unverified tracklets (keeping your confirmed IDs locked)...", 2500);
    const res = await postJSON("/api/pipeline/recluster", {
      reid_threshold: Number($("recluster-thresh").value),
      topology_gating: $("recluster-topo").checked,
      reid_model: $("cfg-model").value,
      rerun_embeddings: false,
    });
    state.clustersData = { ready: true, ...res };
    toast(`Updated: ${res.summary.total_clusters} Global IDs (${res.summary.confirmed_shoppers} Confirmed preserved!)`);
    renderAnnotate();
    renderAnalytics();
  });

  $("ann-filter").addEventListener("change", renderClusterList);
  $("ann-search").addEventListener("input", renderClusterList);

  $("btn-bulk-clear").addEventListener("click", () => {
    state.checkedIds.clear();
    renderBulkBar();
    renderClusterList();
  });
  $("btn-bulk-merge").addEventListener("click", async () => {
    const ids = Array.from(state.checkedIds);
    if (ids.length < 2) return toast("Check at least 2 IDs to merge!");
    try {
      const res = await postJSON("/api/gt/merge_many", { cluster_ids: ids });
      state.clustersData = res;
      state.checkedIds.clear();
      state.selectedClusterId = res.merged_id;
      toast(`Merged ${ids.length} identities into ${res.merged_id}!`, 4500);
      renderBulkBar();
      renderAnnotate();
      renderAnalytics();
    } catch (e) {
      toast(`Merge error: ${e.message}`);
    }
  });
  $("btn-bulk-shopper").addEventListener("click", () => bulkLabel("shopper"));
  $("btn-bulk-staff").addEventListener("click", () => bulkLabel("staff"));
  $("btn-bulk-noise").addEventListener("click", () => bulkLabel("noise"));

  $("btn-clean-outliers").addEventListener("click", async () => {
    const btn = $("btn-clean-outliers");
    btn.disabled = true;
    btn.textContent = "Cleaning (~25s)...";
    toast("Running OSNet intra-tracklet medoid filter to strip BoT-SORT ID-switch crops...", 10000);
    try {
      const res = await postJSON("/api/pipeline/clean_outliers", { min_medoid_sim: 0.56 });
      state.clustersData = res;
      toast(`Cleaned ${res.pruned_crops} outlier ID-switch crops across ${res.affected_tracklets} tracklets!`, 5000);
      renderAnnotate();
      renderAnalytics();
    } catch (e) {
      toast(`Clean error: ${e.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "🧹 Clean ID-Switch Crops";
    }
  });

  // Lightbox controls + keyboard nav
  $("lb-close").addEventListener("click", closeLightbox);
  $("crop-lightbox").addEventListener("click", (e) => {
    if (e.target.id === "crop-lightbox") closeLightbox();
  });
  $("lb-prev").addEventListener("click", () => stepLightbox(-1));
  $("lb-next").addEventListener("click", () => stepLightbox(1));
  $("lb-toggle-scene").addEventListener("click", () => {
    state.lbSceneMode = !state.lbSceneMode;
    renderLightbox();
  });
  $("lb-remove-crop").addEventListener("click", async () => {
    const item = state.lbItems[state.lbIdx];
    if (!item) return;
    try {
      if (item.wizard) {
        const res = await postJSON("/api/live/wizard/remove_crop", {
          tracklet_id: item.tracklet_id,
          crop_rel: item.crop_rel,
        });
        toast(`Removed bad frame from ${item.tracklet_id}`);
        state.lbItems.splice(state.lbIdx, 1);
        if (!state.lbItems.length) closeLightbox();
        else {
          state.lbIdx = Math.min(state.lbIdx, state.lbItems.length - 1);
          renderLightbox();
        }
        if (typeof window.onWizardCropRemoved === "function") {
          window.onWizardCropRemoved(res);
        }
        return;
      }
      const res = await postJSON("/api/gt/remove_crop", {
        cluster_id: item.cluster_id,
        tracklet_id: item.tracklet_id,
        crop_rel: item.crop_rel,
      });
      state.clustersData = { ready: true, ...res };
      toast(`Removed outlier crop from ${item.cam_id.toUpperCase()}`);
      renderAnnotate();
      const cl = state.clustersData.clusters.find((x) => x.cluster_id === item.cluster_id);
      if (cl) {
        openLightboxForCluster(cl, Math.min(state.lbIdx, Math.max(0, state.lbItems.length - 2)));
      } else {
        closeLightbox();
      }
    } catch (err) {
      toast(err.message);
    }
  });
  window.addEventListener("keydown", (e) => {
    if ($("journey-modal").style.display !== "none" && e.key === "Escape") {
      closeJourneyModal();
      return;
    }
    if ($("crop-lightbox").style.display === "none") return;
    if (e.key === "Escape") closeLightbox();
    else if (e.key === "ArrowLeft") stepLightbox(-1);
    else if (e.key === "ArrowRight") stepLightbox(1);
  });

  $("jm-close").addEventListener("click", closeJourneyModal);
  $("journey-modal").addEventListener("click", (e) => {
    if (e.target.id === "journey-modal") closeJourneyModal();
  });
  $("jm-rerender").addEventListener("click", () => {
    if (state.journeyClusterId) playJourneyVideo(state.journeyClusterId, state.journeyOpts || {});
  });
}

// ==================== TAB 1: RENDER STATUS ====================
function renderStatus() {
  const s = state.status;
  if (!s) return;

  $("hdr-gpu").textContent = `${s.gpu} · ${s.vram_mb} MB`;
  const stPill = $("hdr-stage");
  stPill.textContent = s.paused ? "PAUSED" : s.stage.toUpperCase().replace("_", " ");
  stPill.className = `pill ${s.stage === "done" ? "pill-green" : s.running ? "pill-blue" : s.stage === "error" ? "pill-red" : "pill-slate"}`;

  $("btn-start").style.display = s.running ? "none" : "inline-flex";
  $("btn-pause").style.display = s.running ? "inline-flex" : "none";
  $("btn-stop").style.display = s.running ? "inline-flex" : "none";
  $("btn-pause").textContent = s.paused ? "▶ Resume" : "⏸ Pause";
  $("btn-start").textContent = s.done_cams > 0 && s.done_cams < s.total_cams
    ? `▶ Resume (${s.done_cams}/20 done)`
    : `▶ Start ${Math.round(Number($("cfg-duration").value) / 60)}-Min Pipeline`;

  // Live preview image
  if (s.preview_ver !== state.lastPreviewVer) {
    state.lastPreviewVer = s.preview_ver;
    $("live-preview-img").src = `/api/preview?v=${s.preview_ver}`;
  }
  if (s.current_cam) {
    const cm = s.cameras.find((x) => x.cam_id === s.current_cam);
    $("prev-caption").textContent = `Processing ${s.current_cam.toUpperCase()} (${cm?.short || ""}) · ${cm?.clock || ""} · ${cm?.proc_fps || 0} FPS`;
  } else if (s.stage === "stage2_embed") {
    $("prev-caption").textContent = `Stage 2: Extracting TransReID-SSL embeddings (${s.embed_progress.done}/${s.embed_progress.total} tracklets · ${s.embed_progress.pct}%)`;
  } else if (s.stage === "done") {
    $("prev-caption").textContent = "All 3 stages complete! Switch to Tab 2 (Verify & Annotate) or Tab 3 (2-Floor Journeys).";
  }

  // Stepper
  const s1 = $("st-1"), s2 = $("st-2"), s3 = $("st-3");
  [s1, s2, s3].forEach((el) => el.classList.remove("active", "done"));
  if (s.stage === "stage1_extract") s1.classList.add("active");
  else if (s.stage === "stage2_embed") { s1.classList.add("done"); s2.classList.add("active"); }
  else if (s.stage === "stage3_cluster") { s1.classList.add("done"); s2.classList.add("done"); s3.classList.add("active"); }
  else if (s.stage === "done") { s1.classList.add("done"); s2.classList.add("done"); s3.classList.add("done"); }

  $("overall-label").textContent = `${s.done_cams} / ${s.total_cams} cameras finished (${s.overall_pct}%)`;
  $("overall-eta").textContent = s.eta_sec !== null ? `ETA: ~${fmtSec(s.eta_sec)}` : s.stage === "done" ? "Completed ✓" : "ETA: —";
  $("overall-fill").style.width = `${s.overall_pct}%`;
  $("vram-label").textContent = `VRAM: ${s.vram_mb} MB`;

  // KPI strip
  $("mk-raw").textContent = String(s.total_tracklets_extracted || 0);
  if (s.summary) {
    $("mk-clusters").textContent = String(s.summary.total_clusters);
    $("mk-shoppers").textContent = String(s.summary.distinct_shoppers_est);
    $("mk-cross").textContent = String(s.summary.cross_floor_visitors);
    $("tab-id-pill").textContent = String(s.summary.distinct_shoppers_est);
  }

  // 20-camera matrix
  const mat = $("cam-matrix");
  mat.innerHTML = "";
  for (const c of s.cameras || []) {
    const div = document.createElement("div");
    div.className = `cm-cell ${c.state}`;
    div.innerHTML = `
      <div class="cm-top">
        <span>${c.cam_id.toUpperCase()} <small style="color:#64748b">${c.floor === 1 ? "F1" : "GF"}</small></span>
        <span>${c.state === "done" ? "✓" : c.state === "running" ? `${c.pct}%` : "—"}</span>
      </div>
      <div class="cm-short" title="${c.short}">${c.short}</div>
      <div class="muted-xs">${c.num_tracklets} tr · ${c.proc_fps || 0} fps</div>
      <div class="cm-bar"><div style="width:${c.pct}%"></div></div>
    `;
    mat.appendChild(div);
  }

  // Logs
  const lb = $("log-box");
  lb.innerHTML = (s.logs || []).map((l) => `<div>${l}</div>`).join("");
}

// ==================== TAB 2: VERIFY & ANNOTATE ====================
async function loadClusters() {
  const data = await (await fetch("/api/clusters")).json();
  if (!data.ready) return;
  state.clustersData = data;
  if (!state.selectedClusterId && data.clusters.length) {
    state.selectedClusterId = data.clusters[0].cluster_id;
  }
  renderAnnotate();
  renderAnalytics();
}

function renderAnnotate() {
  const d = state.clustersData;
  if (!d || !d.ready) return;
  const s = d.summary;
  $("ac-raw").textContent = String(s.raw_botsort_tracklets);
  $("ac-total").textContent = String(s.total_clusters);
  $("ac-shoppers").textContent = String(s.distinct_shoppers_est);
  $("ac-confirmed").textContent = String(s.confirmed_shoppers);
  $("ac-excl").textContent = String((s.staff || 0) + (s.mannequin || 0) + (s.noise || 0));
  $("tab-id-pill").textContent = String(s.distinct_shoppers_est);

  renderClusterList();
  renderClusterDetail();
}

function getFilteredClusters() {
  const d = state.clustersData;
  if (!d || !d.clusters) return [];
  const f = $("ann-filter").value;
  const q = $("ann-search").value.trim().toLowerCase();
  return d.clusters.filter((c) => {
    if (f === "unverified" && c.label !== "unverified") return false;
    if (f === "multicam" && c.unique_cameras.length < 2) return false;
    if (f === "crossfloor" && !c.visited_both_floors) return false;
    if (f === "shopper" && c.label !== "shopper") return false;
    if (f === "staff" && c.label !== "staff") return false;
    if (f === "mannequin" && c.label !== "mannequin" && c.label !== "noise") return false;
    if (q) {
      const hay = `${c.cluster_id} ${c.camera_path.join(" ")} ${c.label}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function renderBulkBar() {
  const bar = $("bulk-bar");
  const n = state.checkedIds.size;
  bar.style.display = n > 0 ? "flex" : "none";
  $("bulk-count").textContent = `${n} selected`;
  $("btn-bulk-merge").textContent = `🔗 Merge Selected (${n}) into 1`;
  $("btn-bulk-merge").disabled = n < 2;
}

async function bulkLabel(label) {
  const ids = Array.from(state.checkedIds);
  if (!ids.length) return;
  const res = await postJSON("/api/gt/label_many", { cluster_ids: ids, label });
  state.clustersData = { ready: true, ...res };
  state.checkedIds.clear();
  toast(`Marked ${ids.length} IDs as ${label.toUpperCase()}`);
  renderBulkBar();
  renderAnnotate();
  renderAnalytics();
}

function renderClusterList() {
  const list = $("cluster-list");
  const items = getFilteredClusters();
  list.innerHTML = "";
  renderBulkBar();
  for (const c of items) {
    const isChk = state.checkedIds.has(c.cluster_id);
    const div = document.createElement("div");
    div.className = `cl-item${c.cluster_id === state.selectedClusterId ? " selected" : ""}${isChk ? " checked" : ""}`;
    const lblCls = c.label === "shopper" ? "pill-green" : c.label === "staff" ? "pill-amber" : (c.label === "mannequin" || c.label === "noise") ? "pill-red" : "pill-slate";
    div.innerHTML = `
      <input type="checkbox" class="cl-chk" ${isChk ? "checked" : ""} title="Select for bulk merge / label" />
      <img src="/api/crop/${c.cover_crop}" alt="${c.cluster_id}" loading="lazy" />
      <div class="cl-meta">
        <div class="cl-head">
          <span>${c.cluster_id} ${c.visited_both_floors ? "↕F1" : ""}</span>
          <span class="pill ${lblCls}">${c.label}</span>
        </div>
        <div class="cl-path">${c.camera_path.join(" → ")}</div>
        <div class="muted-xs">${c.first_clock}–${c.last_clock} · ${c.num_tracklets} tracks</div>
      </div>
    `;
    const chk = div.querySelector(".cl-chk");
    chk.addEventListener("click", (e) => {
      e.stopPropagation();
      if (chk.checked) state.checkedIds.add(c.cluster_id);
      else state.checkedIds.delete(c.cluster_id);
      div.classList.toggle("checked", chk.checked);
      renderBulkBar();
    });
    div.addEventListener("click", () => {
      state.selectedClusterId = c.cluster_id;
      renderClusterList();
      renderClusterDetail();
    });
    list.appendChild(div);
  }
}

function renderClusterDetail() {
  const box = $("ann-detail");
  const d = state.clustersData;
  if (!d || !d.clusters) return;
  const c = d.clusters.find((x) => x.cluster_id === state.selectedClusterId) || d.clusters[0];
  if (!c) {
    box.innerHTML = '<div class="empty-msg">No identities match this filter.</div>';
    return;
  }
  state.selectedClusterId = c.cluster_id;

  let cropGlobalIdx = 0;
  const trackHtml = c.tracklets.map((tr) => {
    const imgsHtml = (tr.crops || []).map((rel, cIdx) => {
      const gIdx = cropGlobalIdx++;
      return `<img src="/api/crop/${rel}" loading="lazy" title="Click to enlarge & inspect full CCTV frame" onclick="openClusterLightbox(${gIdx})" />`;
    }).join("");
    return `
    <div class="tracklet-row">
      <div class="tr-head">
        <div>
          <strong>${tr.cam_id.toUpperCase()} (${tr.cam_short})</strong>
          <span class="pill ${tr.floor === 1 ? "pill-blue" : "pill-slate"}" style="margin-left:6px">${tr.floor === 1 ? "F1" : "GF"}</span>
          <span class="mono-xs" style="margin-left:8px;color:#475569">${tr.start_clock} → ${tr.end_clock} (${tr.duration_sec}s · ${tr.num_frames}f · span ${tr.motion_span_px}px)</span>
          ${tr.auto_flag !== "normal" ? `<span class="pill pill-amber" style="margin-left:6px">${tr.auto_flag}</span>` : ""}
        </div>
        ${c.tracklets.length > 1 ? `<button class="btn btn-outline btn-xs" onclick="splitTracklet('${c.cluster_id}','${tr.tracklet_id}')">✂ Split Out</button>` : ""}
      </div>
      <div class="crop-strip">${imgsHtml}</div>
    </div>`;
  }).join("");

  const sugHtml = (c.suggestions || []).length
    ? c.suggestions.map((sg) => `
      <div class="sug-card">
        <div class="sug-top">
          <img src="/api/crop/${sg.cover_crop}" loading="lazy" />
          <div>
            <strong>${sg.cluster_id}</strong>
            <div class="pill pill-blue">${sg.similarity}% match</div>
            <div class="muted-xs">${sg.camera_path.join("→")}</div>
          </div>
        </div>
        <button class="btn btn-navy btn-xs" onclick="mergeInto('${c.cluster_id}','${sg.cluster_id}')">🔗 Merge into ${c.cluster_id}</button>
      </div>
    `).join("")
    : '<span class="muted-xs">No high-similarity merge suggestions.</span>';

  box.innerHTML = `
    <div class="det-head">
      <div>
        <h2>${c.cluster_id} <span class="pill pill-blue">${c.unique_cameras.length} Cameras · ${c.dwell_sec}s dwell</span></h2>
        <div class="muted">Path: <strong>${c.camera_path.join(" → ")}</strong> · Window: ${c.first_clock} – ${c.last_clock}</div>
      </div>
      <div class="label-actions">
        <button class="btn btn-navy btn-xs" onclick="playJourneyVideo('${c.cluster_id}')">🎬 Play Journey Video</button>
        <button class="btn btn-green btn-xs" onclick="setClusterLabel('${c.cluster_id}','shopper')">✓ Confirm Shopper</button>
        <button class="btn btn-amber btn-xs" onclick="setClusterLabel('${c.cluster_id}','staff')">👔 Staff</button>
        <button class="btn btn-outline btn-xs" onclick="setClusterLabel('${c.cluster_id}','mannequin')">🗿 Mannequin</button>
        <button class="btn btn-danger btn-xs" onclick="setClusterLabel('${c.cluster_id}','noise')">✕ Noise</button>
      </div>
    </div>

    <h3 style="font-size:13px;margin-bottom:8px">Camera Tracklets (${c.tracklets.length})</h3>
    ${trackHtml}

    <h3 style="font-size:13px;margin:14px 0 6px">Merge with Another Identity</h3>
    <div class="manual-merge-row">
      <span class="muted-xs">Manual merge into <strong>${c.cluster_id}</strong>:</span>
      <input id="manual-merge-id" type="text" placeholder="e.g. P-2406" />
      <button class="btn btn-navy btn-xs" onclick="manualMergeCurrent('${c.cluster_id}')">🔗 Merge ID</button>
      <button class="btn btn-outline btn-xs" onclick="loadLiveSimilar('${c.cluster_id}')">🔍 Find Similar IDs (TransReID)</button>
    </div>
    <div class="sug-grid" id="live-sug-grid">${sugHtml}</div>
  `;
}

window.manualMergeCurrent = async (targetId) => {
  const raw = ($("manual-merge-id")?.value || "").trim().toUpperCase();
  if (!raw) return toast("Enter an ID like P-2406");
  const srcId = raw.startsWith("P-") ? raw : `P-${raw.padStart(4, "0")}`;
  try {
    await window.mergeInto(targetId, srcId);
  } catch (e) {
    toast(`Could not merge ${srcId}: ${e.message}`);
  }
};

window.loadLiveSimilar = async (clusterId) => {
  toast(`Searching TransReID-SSL matches for ${clusterId}...`, 2000);
  const res = await (await fetch(`/api/gt/similar/${clusterId}`)).json();
  const c = (state.clustersData?.clusters || []).find((x) => x.cluster_id === clusterId);
  if (c) {
    c.suggestions = res.suggestions || [];
    renderClusterDetail();
    toast(`Found ${c.suggestions.length} nearest matches for ${clusterId}!`);
  }
};

window.setClusterLabel = async (clusterId, label) => {
  const res = await postJSON("/api/gt/label", { cluster_id: clusterId, label });
  state.clustersData = { ready: true, ...res };
  toast(`${clusterId} marked as ${label.toUpperCase()}`);
  renderAnnotate();
  renderAnalytics();
};

window.mergeInto = async (targetId, sourceId) => {
  const res = await postJSON("/api/gt/merge", { target_id: targetId, source_id: sourceId });
  state.clustersData = { ready: true, ...res };
  toast(`Merged ${sourceId} → ${targetId}`);
  renderAnnotate();
  renderAnalytics();
};

window.splitTracklet = async (clusterId, trackletId) => {
  const res = await postJSON("/api/gt/split", { cluster_id: clusterId, tracklet_id: trackletId });
  state.clustersData = { ready: true, ...res };
  toast(`Split ${trackletId} into a new Global ID`);
  renderAnnotate();
  renderAnalytics();
};

function openLightboxForCluster(c, startIdx) {
  const items = [];
  for (const tr of c.tracklets || []) {
    const crops = tr.crops || [];
    const n = Math.max(1, crops.length);
    crops.forEach((rel, i) => {
      const frac = n === 1 ? 0.5 : i / (n - 1);
      const approxSec = tr.start_sec + frac * Math.max(0, tr.end_sec - tr.start_sec);
      items.push({
        cluster_id: c.cluster_id,
        tracklet_id: tr.tracklet_id,
        cam_id: tr.cam_id,
        cam_short: tr.cam_short,
        floor: tr.floor,
        crop_rel: rel,
        crop_pos: `${i + 1}/${n}`,
        start_clock: tr.start_clock,
        end_clock: tr.end_clock,
        approx_sec: approxSec,
      });
    });
  }
  if (!items.length) return;
  state.lbItems = items;
  state.lbIdx = Math.max(0, Math.min(items.length - 1, startIdx));
  state.lbSceneMode = false;
  $("lb-remove-crop").style.display = "inline-flex";
  $("crop-lightbox").style.display = "flex";
  renderLightbox();
}

window.openClusterLightbox = (globalIdx) => {
  const c = (state.clustersData?.clusters || []).find((x) => x.cluster_id === state.selectedClusterId);
  if (c) openLightboxForCluster(c, globalIdx);
};

window.openSimpleCropLightbox = (items, startIdx = 0, allowRemove = false) => {
  if (!items || !items.length) return;
  state.lbItems = items;
  state.lbIdx = Math.max(0, Math.min(startIdx, items.length - 1));
  state.lbSceneMode = false;
  $("lb-remove-crop").style.display = allowRemove ? "inline-flex" : "none";
  $("crop-lightbox").style.display = "flex";
  renderLightbox();
};

function stepLightbox(delta) {
  if (!state.lbItems.length) return;
  state.lbIdx = (state.lbIdx + delta + state.lbItems.length) % state.lbItems.length;
  renderLightbox();
}

function closeLightbox() {
  $("crop-lightbox").style.display = "none";
}

window.playJourneyVideo = async (clusterId, opts = {}) => {
  state.journeyClusterId = clusterId;
  state.journeyOpts = opts || {};
  const isLive = Boolean(state.journeyOpts.live);
  const cl = isLive
    ? state.journeyOpts.person
    : (state.clustersData?.clusters || []).find((x) => x.cluster_id === clusterId);
  $("journey-modal").style.display = "flex";
  $("jm-title").textContent = `${clusterId} — Real CCTV Journey Timeline (${cl ? cl.unique_cameras.length + " Cameras" : ""})`;
  $("jm-sub").textContent = cl ? `Path: ${cl.camera_path.join(" → ")} · ${cl.first_clock} – ${cl.last_clock}` : "Rendering...";
  const vid = $("jm-video");
  const load = $("jm-loading");
  const dl = $("jm-download");
  vid.pause();
  vid.style.display = "none";
  dl.style.display = "none";
  load.style.display = "block";
  load.innerHTML = `<div style="font-size:24px;margin-bottom:8px">🎬</div>Cutting & stitching real 711 CCTV footage for <strong>${clusterId}</strong> with Rev 5.0 Live Topology Radar... (usually 5–12s)`;

  try {
    const maxSec = Number($("jm-seg-cap").value);
    const url = isLive ? `/api/live/journey/render/${clusterId}` : `/api/journey/render/${clusterId}`;
    const res = await postJSON(url, { max_seg_sec: maxSec, fps: 10 });
    load.style.display = "none";
    vid.src = res.video_url;
    vid.style.display = "block";
    vid.play().catch(() => {});
    dl.href = res.video_url;
    dl.download = res.filename;
    dl.style.display = "inline-flex";
    $("jm-sub").textContent = `${res.segments} camera segments · ${res.duration_sec}s video · rendered in ${res.render_sec}s`;
  } catch (err) {
    load.innerHTML = `<div style="color:#f87171">Render error: ${err.message}</div>`;
  }
};

function closeJourneyModal() {
  const vid = $("jm-video");
  if (vid) vid.pause();
  $("journey-modal").style.display = "none";
}

function renderLightbox() {
  const item = state.lbItems[state.lbIdx];
  if (!item) return;
  $("lb-title").textContent = `${item.cluster_id} · ${item.cam_id.toUpperCase()} (${item.cam_short}) · Crop ${item.crop_pos}  [${state.lbIdx + 1} / ${state.lbItems.length}]`;
  $("lb-sub").textContent = `${item.floor === 1 ? "First Floor" : "Ground Floor"} · Tracklet ${item.tracklet_id} · ${item.start_clock} → ${item.end_clock} (Use ← / → keys)`;
  const btn = $("lb-toggle-scene");
  if (state.lbSceneMode) {
    btn.textContent = "🧍 Back to Person Crop";
    $("lb-img").src = `/api/scene/${item.cam_id}?sec=${item.approx_sec.toFixed(2)}`;
  } else {
    btn.textContent = "🎥 View Full CCTV Scene";
    $("lb-img").src = `/api/crop/${item.crop_rel}`;
  }
}

// ==================== TAB 3: 2-FLOOR STORE JOURNEYS ====================
function renderAnalytics() {
  if (!state.topology) return;
  const d = state.clustersData;
  const s = d?.summary;
  if (s) {
    $("ana-floor-stats").textContent = `GF: ${s.ground_floor_visitors} · F1: ${s.first_floor_visitors} · Both Floors: ${s.cross_floor_visitors}`;
  }
  const multi = (d?.clusters || []).filter((c) => c.unique_cameras.length >= 2 && c.label !== "mannequin" && c.label !== "noise");
  $("ana-multi-cnt").textContent = String(multi.length);

  const selCluster = (d?.clusters || []).find((c) => c.cluster_id === state.selectedClusterId) || multi[0] || null;
  if (selCluster) {
    $("ana-journey-sub").innerHTML = `Showing <strong>${selCluster.cluster_id}</strong> (${selCluster.first_clock}–${selCluster.last_clock}): ${selCluster.camera_path.join(" → ")} <button class="btn btn-navy btn-xs" style="margin-left:8px" onclick="playJourneyVideo('${selCluster.cluster_id}')">🎬 Play Real CCTV Video</button>`;
  }

  drawStoreSVG($("ana-svg-gf"), 0, selCluster, s?.per_camera_tracklets || {});
  drawStoreSVG($("ana-svg-f1"), 1, selCluster, s?.per_camera_tracklets || {});

  const list = $("ana-shopper-list");
  list.innerHTML = "";
  for (const c of multi.slice(0, 60)) {
    const div = document.createElement("div");
    div.className = `cl-item${selCluster && c.cluster_id === selCluster.cluster_id ? " selected" : ""}`;
    div.innerHTML = `
      <img src="/api/crop/${c.cover_crop}" loading="lazy" />
      <div class="cl-meta">
        <div class="cl-head"><span>${c.cluster_id} ${c.visited_both_floors ? "↕GF/F1" : ""}</span><span class="pill pill-blue">${c.unique_cameras.length} cams</span></div>
        <div class="cl-path">${c.camera_path.join(" → ")}</div>
        <div class="muted-xs">${c.first_clock} · ${c.dwell_sec}s</div>
      </div>
    `;
    div.addEventListener("click", () => {
      state.selectedClusterId = c.cluster_id;
      renderAnalytics();
    });
    list.appendChild(div);
  }
}

function drawStoreSVG(svg, floor, selCluster, camTraffic) {
  const cams = (state.topology.cameras || []).filter((c) => c.floor === floor);
  const camById = Object.fromEntries((state.topology.cameras || []).map((c) => [c.id, c]));
  const pathCams = selCluster ? selCluster.camera_path : [];
  const pathSet = new Set(pathCams);
  const maxTr = Math.max(1, ...Object.values(camTraffic || { x: 1 }));

  let h = `<rect width="1080" height="660" fill="#fafcff"/>`;
  if (floor === 0) {
    h += `<rect x="65" y="60" width="950" height="374" fill="#f8fafc" stroke="#1e293b" stroke-width="3"/>`;
    h += `<rect x="65" y="434" width="950" height="176" fill="#f6eee4" stroke="#1e293b" stroke-width="3"/>`;
    [[68, 30], [170, 38], [280, 36], [388, 30]].forEach(([y, sh]) => {
      h += `<rect x="130" y="${y}" width="520" height="${sh}" rx="4" fill="#e2e8f0" stroke="#94a3b8"/>`;
    });
    h += `<rect x="895" y="68" width="110" height="98" rx="5" fill="rgba(2,132,199,0.12)" stroke="#0284c7" stroke-width="1.5"/>`;
    h += `<text x="950" y="122" text-anchor="middle" font-size="10.5" font-weight="800" fill="#0284c7">DRINKS</text>`;
    h += `<rect x="788" y="420" width="26" height="24" rx="3" fill="#1e293b"/>`;
    h += `<rect x="845" y="442" width="110" height="78" rx="5" fill="rgba(2,132,199,0.14)" stroke="#0284c7" stroke-width="2"/>`;
    h += `<text x="900" y="484" text-anchor="middle" font-size="11" font-weight="800" fill="#0284c7">STAIRS UP</text>`;
    h += `<text x="618" y="638" text-anchor="middle" font-size="12" font-weight="800" fill="#d97706">▲ MAIN ENTRANCE ▲</text>`;
  } else {
    h += `<rect x="80" y="110" width="920" height="455" fill="#f8fafc" stroke="#1e293b" stroke-width="3"/>`;
    h += `<rect x="865" y="240" width="105" height="145" rx="5" fill="rgba(2,132,199,0.14)" stroke="#0284c7" stroke-width="2"/>`;
    h += `<text x="917" y="316" text-anchor="middle" font-size="11" font-weight="800" fill="#0284c7">STAIRS</text>`;
  }

  // Topology edges
  for (const e of state.topology.edges || []) {
    const cu = camById[e.u], cv = camById[e.v];
    if (!cu || !cv || cu.floor !== floor || cv.floor !== floor) continue;
    h += `<line x1="${cu.x}" y1="${cu.y}" x2="${cv.x}" y2="${cv.y}" stroke="#cbd5e1" stroke-width="2"/>`;
  }

  // Highlight selected shopper's consecutive trajectory on this floor
  for (let i = 0; i < pathCams.length - 1; i++) {
    const cu = camById[pathCams[i]], cv = camById[pathCams[i + 1]];
    if (cu && cv && cu.floor === floor && cv.floor === floor) {
      h += `<line x1="${cu.x}" y1="${cu.y}" x2="${cv.x}" y2="${cv.y}" stroke="#2563eb" stroke-width="5" stroke-dasharray="9 5"/>`;
    }
  }

  // Camera nodes sized subtly by traffic + numbered hop badges
  for (const c of cams) {
    const cnt = camTraffic[c.id] || 0;
    const heatR = 20 + Math.round(16 * (cnt / maxTr));
    const inPath = pathSet.has(c.id);
    if (cnt > 0) {
      h += `<circle cx="${c.x}" cy="${c.y}" r="${heatR}" fill="rgba(37,99,235,0.12)"/>`;
    }
    h += `<circle cx="${c.x}" cy="${c.y}" r="19" fill="${inPath ? "#2563eb" : "#fff"}" stroke="${inPath ? "#1d4ed8" : c.accent}" stroke-width="3"/>`;
    h += `<text x="${c.x}" y="${c.y + 4}" text-anchor="middle" font-size="11.5" font-weight="800" fill="${inPath ? "#fff" : "#0f172a"}">${c.id}</text>`;
    h += `<text x="${c.x}" y="${c.y + 33}" text-anchor="middle" font-size="10" font-weight="700" fill="#475569">${c.short}${cnt ? ` (${cnt})` : ""}</text>`;
  }

  svg.innerHTML = h;
}

init();
