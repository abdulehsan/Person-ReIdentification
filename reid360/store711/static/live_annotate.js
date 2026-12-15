/* ReID-360 Camera-by-Camera Annotation Wizard (Time Flow + Within-Cam BoT-SORT Merge)
 * Clean Linear Flow:
 *   1. Pick Camera 1 (e.g. C03 Main Entrance) from the 20-camera topology walk strip.
 *   2. Review tracklets in Time Flow (or Best Matches First): drop any bad ID-switch crop,
 *      check same-camera BoT-SORT splits (TransReID-SSL), and Register / Match / Skip / Noise.
 *   3. Mark Camera Done -> move to Camera 2 (C19 -> C07 -> C18 -> C02 ...) matching against
 *      your Registered Subjects with SRS/SDS Algo 4 Pre-Filter + Algo 3 Depth-1->2!
 *   4. Watch Clip modal plays H.264 + smooth 60 FPS live YOLO+BoT-SORT boxes ONLY on demand.
 */

const wz = {
  boot: null,
  state: null,
  cameras: [],
  topology: null,
  selectedCam: "c03",
  sortMode: "time",         // time | best_match
  filterMode: "pending",    // pending | assigned | skipped | noise | all
  minDur: 2,
  queue: null,              // { cam_id, camera, counts, items }
  selectedTid: null,
  matches: null,            // { tracklet, same_cam_matches, subject_top5, subject_more }
  checkedSameCam: new Set(),
  activeMatchTab: "subjects", // subjects | samecam
  showMoreSubjects: false,
  smChecked: new Set(),     // Multi-select checkboxes inside Subjects Merge Modal
  extractPoll: null,
  // Watch Clip Modal state
  cmOpen: false,
  cmCam: null,
  cmStart: 0,
  cmDur: 30,
  cmHighlightTid: null,
  cmBoxes: null,
  cmRaf: null,
};

function wzFmtClock(sec) {
  const tot = Math.max(0, Math.round(sec || 0));
  const h = 20 + Math.floor(tot / 3600);
  const m = Math.floor((tot % 3600) / 60);
  const s = tot % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

async function wzGet(url) {
  const r = await fetch(url);
  if (!r.ok) {
    let msg = await r.text();
    try { msg = JSON.parse(msg).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}

async function wzPost(url, body = {}) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    let msg = await r.text();
    try { msg = JSON.parse(msg).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}

async function wzDelete(url) {
  const r = await fetch(url, { method: "DELETE" });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

window.initLiveAnnotator = async function initLiveAnnotator(boot) {
  wz.boot = boot;
  wz.topology = boot.topology;
  wz.cameras = boot.cameras_meta || [];
  wz.state = boot.live_annotator;

  const rt = boot.runtime || {};
  const subEl = $("hdr-slice-sub");
  if (subEl && rt.slice_name) {
    subEl.textContent = `Slice: ${rt.slice_name} · Reviewer: ${rt.reviewer || "abdullah"} · Camera-by-Camera Wizard · Rev 5.0`;
  }

  const revSel = $("live-reviewer");
  if (revSel && wz.state?.reviewer) {
    if (![...revSel.options].some((o) => o.value === wz.state.reviewer)) {
      const opt = document.createElement("option");
      opt.value = wz.state.reviewer;
      opt.textContent = wz.state.reviewer;
      revSel.appendChild(opt);
    }
    revSel.value = wz.state.reviewer;
  }

  const setupSlice = $("setup-slice");
  if (setupSlice && boot.slice_presets) {
    setupSlice.innerHTML = boot.slice_presets
      .map((p) => `<option value="${p.slice_name}" ${p.slice_name === rt.slice_name ? "selected" : ""}>${p.label}</option>`)
      .join("");
  }
  if ($("setup-reviewer")) $("setup-reviewer").value = rt.reviewer || "abdullah";
  if ($("setup-vdir")) $("setup-vdir").value = rt.videos_dir || "";
  if ($("setup-odir")) $("setup-odir").value = rt.out_dir || "";

  // Pick first extracted non-done camera in walk order (default c03)
  const ov = wz.state?.cameras_overview || [];
  const firstActive = ov.find((c) => c.extracted && c.status !== "done") || ov[0];
  wz.selectedCam = firstActive ? firstActive.cam_id : "c03";

  wzBindEvents();
  wzUpdateEngineLabel();
  wzRenderHud();
  wzRenderCamStrip();
  await wzLoadCameraQueue(wz.selectedCam, true);
};

window.onWizardCropRemoved = async function onWizardCropRemoved(res) {
  if (res?.state) wz.state = res.state;
  wzRenderHud();
  await wzLoadCameraQueue(wz.selectedCam, false);
  if (wz.selectedTid) await wzLoadTrackletMatches(wz.selectedTid);
};

function wzUpdateEngineLabel() {
  const sc = $("lv-scope")?.value || "depth2";
  const scTxt = sc === "depth1" ? "1-Hop" : (sc === "depth2" ? "1–2 Hops" : "Global");
  const beta = Number($("lv-beta")?.value || 0).toFixed(2);
  const pf = $("lv-prefilter")?.checked ? "" : " · No-A4";
  $("lv-btn-algo").textContent = `⚙ Engine: ${scTxt} · β=${beta}${pf}`;
}

function wzSwitchMatchTab(tab) {
  wz.activeMatchTab = tab;
  $("wz-mtab-subj").classList.toggle("active", tab === "subjects");
  $("wz-mtab-same").classList.toggle("active", tab === "samecam");
  $("wz-pane-subjects").classList.toggle("active", tab === "subjects");
  $("wz-pane-samecam").classList.toggle("active", tab === "samecam");
}

function wzBindEvents() {
  if (wz._bound) return;
  wz._bound = true;

  // Reviewer switch
  $("live-reviewer").addEventListener("change", async () => {
    wz.state = await wzPost("/api/live/reviewer", { reviewer: $("live-reviewer").value });
    wz.selectedTid = null;
    wz.matches = null;
    wz.checkedSameCam.clear();
    wzRenderHud();
    wzRenderCamStrip();
    await wzLoadCameraQueue(wz.selectedCam, true);
    toast(`Switched reviewer to ${wz.state.reviewer}`);
  });

  // Engine popover
  $("lv-btn-algo").addEventListener("click", (ev) => {
    ev.stopPropagation();
    const p = $("lv-algo-pop");
    p.style.display = p.style.display === "none" ? "flex" : "none";
  });
  document.addEventListener("click", (ev) => {
    const p = $("lv-algo-pop");
    if (p && p.style.display !== "none" && !p.contains(ev.target) && ev.target.id !== "lv-btn-algo") {
      p.style.display = "none";
    }
  });
  ["lv-prefilter", "lv-scope", "lv-beta"].forEach((id) => {
    $(id).addEventListener("change", () => {
      wzUpdateEngineLabel();
      if (wz.selectedTid) wzLoadTrackletMatches(wz.selectedTid);
    });
  });

  // Queue sort & filter controls
  [$("wz-sort-time"), $("wz-sort-match")].forEach((b) => {
    b.addEventListener("click", async () => {
      wz.sortMode = b.dataset.sort;
      $("wz-sort-time").classList.toggle("active", wz.sortMode === "time");
      $("wz-sort-match").classList.toggle("active", wz.sortMode === "best_match");
      await wzLoadCameraQueue(wz.selectedCam, true);
    });
  });
  $("wz-filter").addEventListener("change", async () => {
    wz.filterMode = $("wz-filter").value;
    await wzLoadCameraQueue(wz.selectedCam, true);
  });
  $("wz-mindur").addEventListener("change", async () => {
    wz.minDur = Number($("wz-mindur").value);
    await wzLoadCameraQueue(wz.selectedCam, true);
  });

  // Match panel tabs & search
  $("wz-mtab-subj").addEventListener("click", () => wzSwitchMatchTab("subjects"));
  $("wz-mtab-same").addEventListener("click", () => wzSwitchMatchTab("samecam"));
  $("wz-subj-search").addEventListener("input", () => wzRenderSubjectMatches());
  $("wz-toggle-more").addEventListener("click", () => {
    wz.showMoreSubjects = !wz.showMoreSubjects;
    $("wz-subj-more").style.display = wz.showMoreSubjects ? "flex" : "none";
  });

  // Mark Camera Done & Extract Single Camera
  $("wz-btn-cam-done").addEventListener("click", async () => {
    const camOv = (wz.state?.cameras_overview || []).find((c) => c.cam_id === wz.selectedCam);
    const nextSt = camOv?.status === "done" ? "in_progress" : "done";
    const res = await wzPost("/api/live/wizard/camera_status", { cam_id: wz.selectedCam, status: nextSt });
    wz.state = res.state;
    wzRenderHud();
    wzRenderCamStrip();
    if (nextSt === "done") {
      toast(`${wz.selectedCam.toUpperCase()} marked DONE ✓`);
      // Auto-advance to next extracted non-done camera in walk order!
      const nextCam = (wz.state.cameras_overview || []).find((c) => c.extracted && c.status !== "done");
      if (nextCam && nextCam.cam_id !== wz.selectedCam) {
        wz.selectedCam = nextCam.cam_id;
        wzRenderCamStrip();
        await wzLoadCameraQueue(wz.selectedCam, true);
      }
    } else {
      toast(`${wz.selectedCam.toUpperCase()} reopened.`);
    }
  });

  $("wz-btn-cam-extract").addEventListener("click", async () => {
    const camOv = (wz.state?.cameras_overview || []).find((c) => c.cam_id === wz.selectedCam);
    const force = Boolean(camOv?.extracted);
    if (force && !confirm(`Re-extract ${wz.selectedCam.toUpperCase()} with YOLO26l + BoT-SORT + TransReID-SSL?`)) return;
    try {
      await wzPost(`/api/live/camera/${wz.selectedCam}/extract`, { force });
      toast(`Started single-camera extraction for ${wz.selectedCam.toUpperCase()}...`);
      wzStartExtractPoll();
    } catch (e) {
      toast(`Extract error: ${e.message}`, 5000);
    }
  });

  // Subjects Manager Modal (Merge & Journey Videos)
  $("lv-btn-subjects").addEventListener("click", () => wzOpenSubjectsModal());
  $("sm-close").addEventListener("click", () => { $("subjects-modal").style.display = "none"; });
  $("subjects-modal").addEventListener("click", (e) => {
    if (e.target.id === "subjects-modal") $("subjects-modal").style.display = "none";
  });
  $("sm-merge-selected").addEventListener("click", async () => {
    const ids = [...wz.smChecked];
    if (ids.length < 2) return;
    const targetId = ids[0];
    const sources = ids.slice(1);
    if (!confirm(`Merge ${sources.join(", ")} into ${targetId}?`)) return;
    const res = await wzPost("/api/live/person/merge", { target_id: targetId, source_ids: sources });
    wz.state = res.state;
    wz.smChecked.clear();
    toast(`Merged into ${targetId}!`);
    wzRenderHud();
    wzRenderSubjectsModal();
    if (wz.selectedTid) await wzLoadTrackletMatches(wz.selectedTid);
  });

  // Watch Clip Modal
  $("cm-close").addEventListener("click", wzCloseClipModal);
  $("clip-modal").addEventListener("click", (e) => { if (e.target.id === "clip-modal") wzCloseClipModal(); });
  $("cm-speed").addEventListener("change", () => { $("cm-video").playbackRate = Number($("cm-speed").value); });
  $("cm-video").addEventListener("loadedmetadata", () => {
    $("cm-video").playbackRate = Number($("cm-speed").value);
    wzResizeClipCanvas();
  });
  $("cm-video").addEventListener("timeupdate", () => {
    $("cm-clock").textContent = `${(wz.cmCam || "").toUpperCase()} · ${wzFmtClock(wz.cmStart + ($("cm-video").currentTime || 0))}`;
  });

  // Setup & Branch Sync Modals
  $("btn-open-setup").addEventListener("click", () => { $("setup-modal").style.display = "flex"; });
  $("setup-close").addEventListener("click", () => { $("setup-modal").style.display = "none"; });
  $("setup-apply").addEventListener("click", async () => {
    try {
      const newBoot = await wzPost("/api/runtime/switch", {
        slice_name: $("setup-slice").value,
        reviewer: $("setup-reviewer").value.trim() || null,
        videos_dir: $("setup-vdir").value.trim() || null,
        out_dir: $("setup-odir").value.trim() || null,
      });
      $("setup-modal").style.display = "none";
      toast(`Loaded slice ${newBoot.runtime.slice_name}!`);
      location.reload();
    } catch (e) {
      toast(`Switch failed: ${e.message}`, 5000);
    }
  });

  $("lv-btn-sync").addEventListener("click", () => {
    const s = wz.state;
    if (!s) return;
    const br = s.target_branch || `gt/${s.slice_name}`;
    const rel = s.annotation_rel_path || `reid360/store711/annotations/gt_${s.slice_name}_${s.reviewer}.json`;
    const r1 = s.live_eval?.rank1_pct != null ? `${s.live_eval.rank1_pct}%` : "n/a";
    const r5 = s.live_eval?.rank5_pct != null ? `${s.live_eval.rank5_pct}%` : "n/a";
    const bm = s.botsort_metrics || {};
    $("sync-summary").innerHTML = `
      <div><b>File:</b> <code>${rel}</code> (${s.annotation_size_kb} KB · pure JSON, zero videos)</div>
      <div><b>Target Branch:</b> <code>${br}</code> · <b>Subjects:</b> ${s.tracked_persons} (50+ goal) · <b>Cameras Done:</b> ${s.cameras_done}/20</div>
      <div><b>Cross-Cam Re-ID:</b> Rank-1 <b>${r1}</b> · Rank-5 <b>${r5}</b> · <b>BoT-SORT Splits Merged:</b> ${bm.splits_recovered || 0} (Frag ${bm.fragmentation_ratio || 1.0}×)</div>
    `;
    $("sync-cmds").textContent = [
      `git checkout -B ${br}`,
      `git add "${rel}"`,
      `git commit -m "data(${s.reviewer}): ${s.tracked_persons} verified subjects (${s.cameras_done}/20 cams) in ${s.slice_name}"`,
      `git push -u origin ${br}`,
    ].join("\n");
    $("sync-modal").style.display = "flex";
  });
  $("sync-close").addEventListener("click", () => { $("sync-modal").style.display = "none"; });
  $("sync-copy").addEventListener("click", async () => {
    await navigator.clipboard.writeText($("sync-cmds").textContent);
    toast("Copied git sync commands to clipboard!");
  });

  // Keyboard shortcuts for rapid review
  window.addEventListener("keydown", (e) => {
    if (state.activeTab !== "live") return;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (e.key === "Escape") {
      if (wz.cmOpen) wzCloseClipModal();
      $("subjects-modal").style.display = "none";
      $("lv-algo-pop").style.display = "none";
      return;
    }
    if (wz.cmOpen || $("subjects-modal").style.display !== "none" || $("crop-lightbox").style.display !== "none" || $("journey-modal").style.display !== "none") {
      return;
    }
    if (!wz.selectedTid) return;
    if (e.key === "n" || e.key === "N") { $("wz-act-new")?.click(); }
    else if (e.key === "s" || e.key === "S") { $("wz-act-skip")?.click(); }
    else if (e.key === "x" || e.key === "X") { $("wz-act-noise")?.click(); }
    else if (e.key === "w" || e.key === "W") { $("wz-act-watch")?.click(); }
    else if (e.key === "ArrowDown") { e.preventDefault(); wzStepQueue(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); wzStepQueue(-1); }
    else if (["1", "2", "3", "4", "5"].includes(e.key) && wz.activeMatchTab === "subjects") {
      const idx = Number(e.key) - 1;
      const btns = $("wz-subj-top5").querySelectorAll(".wz-confirm-subj");
      if (btns[idx]) btns[idx].click();
    }
  });
}

function wzStartExtractPoll() {
  clearInterval(wz.extractPoll);
  const msgEl = $("wz-extract-msg");
  msgEl.style.display = "inline";
  wz.extractPoll = setInterval(async () => {
    try {
      const st = await wzGet("/api/live/extract_status");
      msgEl.textContent = `${st.msg} (${st.pct}%)`;
      if (!st.running) {
        clearInterval(wz.extractPoll);
        if (st.phase === "done") {
          toast(st.msg);
          wz.state = await wzGet("/api/live/state");
          wzRenderHud();
          wzRenderCamStrip();
          await wzLoadCameraQueue(wz.selectedCam, true);
        } else if (st.phase === "error") {
          toast(st.msg, 6000);
        }
        setTimeout(() => { msgEl.style.display = "none"; }, 4000);
      }
    } catch (_) {
      clearInterval(wz.extractPoll);
    }
  }, 1000);
}

// ==================== HUD & 20-CAMERA TOPOLOGY STRIP ====================
function wzRenderHud() {
  const s = wz.state;
  if (!s) return;
  $("tab-live-pill").textContent = s.tracked_persons;
  $("lv-tracked").textContent = `${s.tracked_persons} / ${s.milestone_goal}+`;
  $("lv-cams-done").textContent = `${s.cameras_done || 0} / 20`;
  $("lv-r1").textContent = s.live_eval?.rank1_pct != null ? `${s.live_eval.rank1_pct}%` : "—";
  $("lv-r5").textContent = s.live_eval?.rank5_pct != null ? `${s.live_eval.rank5_pct}%` : "—";
  const bm = s.botsort_metrics || {};
  $("lv-bs-merges").textContent = `${bm.splits_recovered || 0} · ${(bm.fragmentation_ratio || 1.0).toFixed(2)}×`;
  $("lv-subj-cnt").textContent = s.tracked_persons;
}

function wzRenderCamStrip() {
  const strip = $("wz-cam-strip");
  const ov = wz.state?.cameras_overview || [];
  strip.innerHTML = ov
    .map((c) => {
      const act = c.cam_id === wz.selectedCam ? "active" : "";
      const cntTxt = !c.extracted
        ? "Not run"
        : (c.status === "done" ? `✓ ${c.assigned} subj` : `${c.pending} left`);
      return `
        <button class="wz-cam-pill ${c.status} ${act}" data-cam="${c.cam_id}" title="${c.cam_id.toUpperCase()} ${c.short}: ${c.assigned} assigned, ${c.pending} pending / ${c.total} total">
          <div class="wz-cp-top"><span>${c.cam_id.toUpperCase()}</span><span class="wz-cp-fl">${c.floor === 1 ? "F1" : "GF"}</span></div>
          <div class="wz-cp-sub">${c.short}</div>
          <div class="wz-cp-cnt">${cntTxt}</div>
        </button>
      `;
    })
    .join("");

  const cur = ov.find((c) => c.cam_id === wz.selectedCam);
  if (cur) {
    $("wz-btn-cam-done").textContent = cur.status === "done" ? `↺ Reopen ${cur.cam_id.toUpperCase()}` : `✓ Mark ${cur.cam_id.toUpperCase()} Done`;
    $("wz-btn-cam-extract").textContent = cur.extracted ? `↻ Re-Extract ${cur.cam_id.toUpperCase()}` : `⚡ Extract ${cur.cam_id.toUpperCase()} (YOLO+ReID)`;
  }

  strip.querySelectorAll(".wz-cam-pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      wz.selectedCam = btn.dataset.cam;
      wzRenderCamStrip();
      await wzLoadCameraQueue(wz.selectedCam, true);
    });
  });
}

// ==================== CAMERA QUEUE & TRACKLET SPOTLIGHT ====================
async function wzLoadCameraQueue(camId, autoPickFirst = false) {
  wz.checkedSameCam.clear();
  const q = await wzGet(
    `/api/live/camera/${camId}/queue?sort_mode=${wz.sortMode}&filter_mode=${wz.filterMode}&min_dur=${wz.minDur}`
  );
  wz.queue = q;
  const ct = q.counts || {};
  $("wz-q-summary").textContent = `${camId.toUpperCase()}: ${ct.pending || 0} pending · ${ct.assigned || 0} assigned · ${ct.skipped || 0} skip · ${ct.noise || 0} noise`;

  const list = $("wz-queue-list");
  if (!q.camera?.extracted) {
    list.innerHTML = `<div class="muted-xs" style="padding:14px;text-align:center">Camera ${camId.toUpperCase()} has not been extracted yet. Click <b>⚡ Extract ${camId.toUpperCase()}</b> above (~1–2 min on GPU).</div>`;
    wz.selectedTid = null;
    wzRenderEmptySpotlight(`Camera ${camId.toUpperCase()} Not Extracted Yet`, `Click <b>⚡ Extract ${camId.toUpperCase()} (YOLO+ReID)</b> above to run YOLO26l + BoT-SORT + TransReID-SSL on just this camera.`);
    return;
  }

  if (!q.items.length) {
    list.innerHTML = `<div class="muted-xs" style="padding:14px;text-align:center">Zero ${wz.filterMode} tracks in ${camId.toUpperCase()}! Click <b>✓ Mark ${camId.toUpperCase()} Done</b> above or switch filter to All.</div>`;
    wz.selectedTid = null;
    wzRenderEmptySpotlight(`All Done in ${camId.toUpperCase()}!`, `No ${wz.filterMode} tracklets remain here. Click <b>✓ Mark ${camId.toUpperCase()} Done</b> to move to the next camera in topology order.`);
    return;
  }

  if (autoPickFirst || !q.items.some((x) => x.tracklet_id === wz.selectedTid)) {
    wz.selectedTid = q.items[0].tracklet_id;
  }

  wzRenderQueueList();
  await wzLoadTrackletMatches(wz.selectedTid);
}

function wzRenderQueueList() {
  const list = $("wz-queue-list");
  const items = wz.queue?.items || [];
  list.innerHTML = items
    .map((t) => {
      const sel = t.tracklet_id === wz.selectedTid ? "selected" : "";
      const stTag = t.assigned_pid ? `✓ ${t.assigned_pid}` : (t.status === "noise" ? "✕ Noise" : (t.status === "skipped" ? "Skip" : `T-${t.local_id}`));
      const hint = (!t.assigned_pid && t.best_subject_id && t.best_subject_score >= 0.62)
        ? `<div class="wz-q-hint">≈ ${t.best_subject_id} (${Math.round(t.best_subject_score * 100)}%)</div>`
        : "";
      return `
        <div class="wz-q-item ${t.status} ${sel}" data-tid="${t.tracklet_id}">
          <img src="/api/crop/${t.best_crop}" loading="lazy" />
          <div class="wz-q-meta">
            <div class="wz-q-id"><span>${stTag}</span><span class="wz-q-tm">${Math.round(t.duration_sec)}s</span></div>
            <div class="wz-q-tm">${t.start_clock} → ${t.end_clock}</div>
            ${hint}
          </div>
        </div>
      `;
    })
    .join("");

  list.querySelectorAll(".wz-q-item").forEach((el) => {
    el.addEventListener("click", async () => {
      wz.selectedTid = el.dataset.tid;
      wz.checkedSameCam.clear();
      wzRenderQueueList();
      await wzLoadTrackletMatches(wz.selectedTid);
    });
  });

  const activeEl = list.querySelector(".wz-q-item.selected");
  if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
}

function wzStepQueue(delta) {
  const items = wz.queue?.items || [];
  if (!items.length) return;
  const idx = items.findIndex((x) => x.tracklet_id === wz.selectedTid);
  const nextIdx = Math.max(0, Math.min(items.length - 1, (idx < 0 ? 0 : idx) + delta));
  if (items[nextIdx] && items[nextIdx].tracklet_id !== wz.selectedTid) {
    wz.selectedTid = items[nextIdx].tracklet_id;
    wz.checkedSameCam.clear();
    wzRenderQueueList();
    wzLoadTrackletMatches(wz.selectedTid);
  }
}

function wzRenderEmptySpotlight(title, desc) {
  $("wz-spotlight").innerHTML = `
    <div class="lv-target-empty">
      <div style="font-size:28px;margin-bottom:6px">✅</div>
      <strong>${title}</strong>
      <p class="muted-xs">${desc}</p>
    </div>
  `;
  $("wz-subj-top5").innerHTML = "";
  $("wz-same-list").innerHTML = "";
  $("wz-more-bar").style.display = "none";
}

async function wzLoadTrackletMatches(tid) {
  const params = new URLSearchParams({
    beta: $("lv-beta").value,
    scope: $("lv-scope").value,
    prefilter_feasible: $("lv-prefilter").checked ? "true" : "false",
  });
  wz.matches = await wzGet(`/api/live/tracklet/${tid}/matches?${params.toString()}`);
  wz.showMoreSubjects = false;
  $("wz-subj-more").style.display = "none";

  // Smart default tab: if no Registered Subjects exist yet (Camera 1 start), open Same-Cam BoT-SORT Splits automatically!
  if (wz.matches.total_subjects_registered === 0) {
    wzSwitchMatchTab("samecam");
  }
  $("wz-pill-subj").textContent = (wz.matches.subject_top5?.length || 0) + (wz.matches.subject_more?.length || 0);
  $("wz-pill-same").textContent = wz.matches.same_cam_matches?.length || 0;

  wzRenderSpotlight();
  wzRenderSubjectMatches();
  wzRenderSameCamMatches();
}

function wzRenderSpotlight() {
  const tr = wz.matches?.tracklet;
  if (!tr) return;
  const crops = tr.crops || (tr.best_crop ? [tr.best_crop] : []);
  const nMerge = wz.checkedSameCam.size;
  const newLabel = nMerge > 0
    ? `🔗 Merge (${nMerge + 1} Tracks) & Register New Subject (N)`
    : `+ Register New Subject (N)`;
  const statusPill = tr.assigned_pid
    ? `<span class="pill pill-green">Assigned: ${tr.assigned_pid}</span>`
    : (tr.status === "noise" ? `<span class="pill pill-red">Marked Noise</span>` : (tr.status === "skipped" ? `<span class="pill pill-slate">Skipped</span>` : `<span class="pill pill-blue">Pending Review</span>`));

  const tiles = crops.length
    ? crops.map((cr, i) => `
        <div class="wz-crop-tile">
          <img src="/api/crop/${cr}" class="wz-spot-img" data-idx="${i}" data-rel="${cr}" title="Click to zoom / view full CCTV scene" />
          <button class="wz-crop-drop" data-rel="${cr}" title="Remove this bad / ID-switch frame">✕</button>
          <div class="wz-crop-cap">Frame ${i + 1}/${crops.length}</div>
        </div>
      `).join("")
    : `<div class="muted-xs" style="padding:14px">All crops removed from this tracklet — mark it as Noise (X).</div>`;

  const alreadyBanner = tr.assigned_pid
    ? `<div class="wz-same-banner" style="background:#ecfdf5;border-color:#a7f3d0">
         Currently linked to <b>${tr.assigned_pid}</b>.
         <button class="btn btn-outline btn-xs" id="wz-act-unlink" style="margin-left:8px">↩ Unlink Back to Pending</button>
       </div>`
    : "";

  $("wz-spotlight").innerHTML = `
    <div class="wz-spot-head">
      <div>
        <div class="wz-spot-title">${tr.cam_id.toUpperCase()} · ${tr.cam_short} <span class="pill pill-slate">${tr.floor === 1 ? "First Floor" : "Ground Floor"}</span> ${statusPill}</div>
        <div class="muted-xs" style="margin-top:3px">
          TrackTrack <b>T-${tr.local_id}</b> (${tr.tracklet_id}) · <b>${tr.start_clock} → ${tr.end_clock}</b> (${Math.round(tr.duration_sec)}s · ${tr.num_frames} frames)
        </div>
      </div>
      <div class="ctrl-row">
        <button class="btn btn-outline btn-xs" id="wz-act-watch" title="Shortcut: W">▶ Watch Clip &amp; YOLO Box (W)</button>
      </div>
    </div>

    ${alreadyBanner}

    <div>
      <div class="lv-strip-head">
        <strong>Captured Frames (${crops.length})</strong>
        <span class="muted-xs">Click any frame to zoom · Hover &amp; click <b>✕</b> to drop a bad/wrong frame</span>
      </div>
      <div class="wz-crop-gallery">${tiles}</div>
    </div>

    <div class="wz-decision-bar">
      ${!tr.assigned_pid ? `<button class="btn btn-navy" id="wz-act-new">${newLabel}</button>` : ""}
      <button class="btn btn-outline" id="wz-act-skip" title="Shortcut: S">⏭ Skip (S)</button>
      <button class="btn btn-danger" id="wz-act-noise" title="Shortcut: X">✕ Noise / Bad Track (X)</button>
      ${tr.status === "skipped" || tr.status === "noise" ? `<button class="btn btn-outline" id="wz-act-restore">↩ Restore Pending</button>` : ""}
    </div>

    <div class="wz-keys-bar">
      <b>Keyboard Flow:</b> <b>1–5</b> Match to Known Subject · <b>N</b> Register New · <b>S</b> Skip · <b>X</b> Noise · <b>W</b> Watch Clip · <b>↑/↓</b> Prev/Next Track
    </div>
  `;

  // Zoom / Full-Scene Lightbox (with Remove Bad Frame enabled!)
  $("wz-spotlight").querySelectorAll(".wz-spot-img").forEach((img) => {
    img.addEventListener("click", () => {
      const items = crops.map((cr, i) => {
        const frac = crops.length > 1 ? i / (crops.length - 1) : 0.5;
        return {
          wizard: true,
          cluster_id: tr.tracklet_id,
          tracklet_id: tr.tracklet_id,
          cam_id: tr.cam_id,
          cam_short: tr.cam_short,
          floor: tr.floor,
          start_clock: tr.start_clock,
          end_clock: tr.end_clock,
          approx_sec: tr.start_sec + (tr.end_sec - tr.start_sec) * frac,
          crop_rel: cr,
          crop_pos: `${i + 1}/${crops.length}`,
        };
      });
      if (typeof window.openSimpleCropLightbox === "function") {
        window.openSimpleCropLightbox(items, Number(img.dataset.idx || 0), true);
      }
    });
  });

  // Hover ✕ Drop Bad Frame
  $("wz-spotlight").querySelectorAll(".wz-crop-drop").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const res = await wzPost("/api/live/wizard/remove_crop", {
        tracklet_id: tr.tracklet_id,
        crop_rel: btn.dataset.rel,
      });
      wz.state = res.state;
      toast(`Dropped bad frame from ${tr.tracklet_id}`);
      await wzLoadTrackletMatches(tr.tracklet_id);
      await wzLoadCameraQueue(wz.selectedCam, false);
    });
  });

  // Watch Clip Modal
  $("wz-act-watch").addEventListener("click", () => {
    wzOpenClipModal(tr.cam_id, Math.max(0, tr.start_sec - 3), tr.tracklet_id, `${tr.cam_id.toUpperCase()} · T-${tr.local_id} (${tr.start_clock} → ${tr.end_clock})`);
  });

  // Unlink
  $("wz-act-unlink")?.addEventListener("click", async () => {
    const res = await wzPost("/api/live/person/remove_tracklet", {
      person_id: tr.assigned_pid,
      tracklet_id: tr.tracklet_id,
    });
    wz.state = res.state;
    toast(`Unlinked ${tr.tracklet_id} back to pending.`);
    wzRenderHud();
    wzRenderCamStrip();
    await wzLoadCameraQueue(wz.selectedCam, false);
    if (wz.selectedTid) await wzLoadTrackletMatches(wz.selectedTid);
  });

  // Register New Subject (+ any checked same-cam BoT-SORT splits!)
  $("wz-act-new")?.addEventListener("click", async () => {
    try {
      const top1 = wz.matches?.subject_top5?.[0];
      const res = await wzPost("/api/live/wizard/register_new", {
        tracklet_id: tr.tracklet_id,
        merge_tracklet_ids: [...wz.checkedSameCam],
        role: "shopper",
        top1_ai_score: top1 ? top1.final_score : null,
        top1_ai_pid: top1 ? top1.person_id : null,
      });
      wz.state = res.state;
      const nM = wz.checkedSameCam.size;
      wz.checkedSameCam.clear();
      toast(nM > 0 ? `Merged ${nM + 1} tracks & registered ${res.person.person_id}!` : `Registered new subject ${res.person.person_id}!`);
      wzRenderHud();
      wzRenderCamStrip();
      await wzAdvanceAfterDecision();
    } catch (e) {
      toast(e.message, 4500);
    }
  });

  // Skip / Noise / Restore
  $("wz-act-skip").addEventListener("click", async () => {
    const res = await wzPost("/api/live/wizard/mark", { tracklet_id: tr.tracklet_id, status: "skipped" });
    wz.state = res.state;
    wzRenderHud();
    wzRenderCamStrip();
    await wzAdvanceAfterDecision();
  });

  $("wz-act-noise").addEventListener("click", async () => {
    const res = await wzPost("/api/live/wizard/mark", { tracklet_id: tr.tracklet_id, status: "noise" });
    wz.state = res.state;
    toast(`Marked ${tr.tracklet_id} as Noise.`);
    wzRenderHud();
    wzRenderCamStrip();
    await wzAdvanceAfterDecision();
  });

  $("wz-act-restore")?.addEventListener("click", async () => {
    const res = await wzPost("/api/live/wizard/mark", { tracklet_id: tr.tracklet_id, status: "pending" });
    wz.state = res.state;
    toast(`Restored ${tr.tracklet_id} to Pending.`);
    wzRenderHud();
    wzRenderCamStrip();
    await wzLoadCameraQueue(wz.selectedCam, false);
  });
}

async function wzAdvanceAfterDecision() {
  const prevItems = wz.queue?.items || [];
  const prevIdx = prevItems.findIndex((x) => x.tracklet_id === wz.selectedTid);
  await wzLoadCameraQueue(wz.selectedCam, false);
  const nextItems = wz.queue?.items || [];
  if (!nextItems.length) return;
  if (wz.filterMode === "pending") {
    const pick = nextItems[Math.min(Math.max(0, prevIdx), nextItems.length - 1)];
    wz.selectedTid = pick.tracklet_id;
  } else if (prevIdx >= 0 && prevIdx + 1 < nextItems.length) {
    wz.selectedTid = nextItems[prevIdx + 1].tracklet_id;
  }
  wzRenderQueueList();
  await wzLoadTrackletMatches(wz.selectedTid);
}

// ==================== RIGHT PANEL A: REGISTERED SUBJECT MATCHES ====================
function wzSubjectCardHTML(m, source) {
  const hopTxt = m.hop === 0 ? "Same Cam (BoT-SORT Split)" : (m.hop <= 2 ? `${m.hop}-Hop` : `${m.hop}-Hop Global`);
  const hopCls = m.hop > 2 ? "global" : "";
  const dtTxt = m.delta_t >= 0 ? `+${Math.round(m.delta_t)}s` : `${Math.round(m.delta_t)}s`;
  const cropsHtml = (m.crops || [m.cover_crop])
    .filter(Boolean)
    .map((cr) => `<img src="/api/crop/${cr}" class="wz-sub-crop" data-rel="${cr}" data-pid="${m.person_id}" loading="lazy" />`)
    .join("");
  const nExtra = wz.checkedSameCam.size;
  const btnTxt = m.rank
    ? (nExtra > 0 ? `✓ Match #${m.rank} (+${nExtra} splits)` : `✓ Same as ${m.person_id} (#${m.rank})`)
    : `✓ Link to ${m.person_id}`;

  return `
    <div class="lv-cand-card ${m.rank === 1 ? "rank1" : ""}">
      <div class="lv-cand-top">
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
          <span class="lv-rank-badge ${m.rank === 1 ? "r1" : ""}">#${m.rank || "?"}</span>
          <strong>${m.person_id}</strong>
          <span class="lv-hop-pill ${hopCls}">${hopTxt}</span>
          <span class="lv-score-pill">${Math.round(m.final_score * 100)}% match</span>
        </div>
        <button class="btn ${m.rank === 1 ? "btn-green" : "btn-navy"} btn-xs wz-confirm-subj"
          data-pid="${m.person_id}" data-rank="${m.rank || ""}" data-src="${source}"
          data-anc="${m.anchor_tracklet_id || ""}" data-cos="${m.cos_sim}" data-score="${m.final_score}" data-stage="${m.stage || ""}">
          ${btnTxt}
        </button>
      </div>
      <div class="lv-cand-meta">
        <span>Path: <b>${m.camera_path.join(" → ")}</b> (${m.num_tracklets} tracks)</span>
        <span>· ${m.first_clock}–${m.last_clock} · Δt ${dtTxt}</span>
      </div>
      <div class="lv-cand-crops">${cropsHtml}</div>
    </div>
  `;
}

function wzRenderSubjectMatches() {
  const data = wz.matches;
  if (!data) return;
  const q = ($("wz-subj-search")?.value || "").trim().toLowerCase();
  const top5 = (data.subject_top5 || []).filter((m) => !q || m.person_id.toLowerCase().includes(q) || m.camera_path.join(" ").toLowerCase().includes(q));
  const more = (data.subject_more || []).filter((m) => !q || m.person_id.toLowerCase().includes(q) || m.camera_path.join(" ").toLowerCase().includes(q));

  $("wz-subj-sub").textContent = data.total_subjects_registered === 0
    ? "No registered subjects yet — use Same-Cam Splits tab or Register New (N) on Camera 1!"
    : `${top5.length + more.length} feasible out of ${data.total_subjects_registered} registered subjects`;

  const t5El = $("wz-subj-top5");
  if (!top5.length) {
    t5El.innerHTML = data.total_subjects_registered === 0
      ? `<div class="muted-xs" style="padding:14px">You are on your first camera! Check the <b>Same-Cam BoT-SORT Splits</b> tab to merge broken tracks in ${wz.selectedCam.toUpperCase()}, then click <b>+ Register New Subject (N)</b>.</div>`
      : `<div class="muted-xs" style="padding:14px">No feasible registered subject matches in current scope. Try <b>⚙ Engine → Global</b>, click <b>+ Register New Subject (N)</b>, or <b>⏭ Skip (S)</b>.</div>`;
  } else {
    t5El.innerHTML = top5.map((m) => wzSubjectCardHTML(m, "top5")).join("");
    wzBindSubjectButtons(t5El);
  }

  $("wz-more-cnt").textContent = more.length;
  $("wz-more-bar").style.display = more.length > 0 ? "flex" : "none";
  const moreEl = $("wz-subj-more");
  moreEl.innerHTML = more.map((m) => wzSubjectCardHTML(m, "top20")).join("");
  wzBindSubjectButtons(moreEl);
}

function wzBindSubjectButtons(container) {
  container.querySelectorAll(".wz-sub-crop").forEach((img) => {
    img.addEventListener("click", () => {
      const sibs = [...img.parentElement.querySelectorAll(".wz-sub-crop")];
      const items = sibs.map((s, i) => ({
        cluster_id: s.dataset.pid,
        tracklet_id: s.dataset.pid,
        cam_id: wz.selectedCam,
        cam_short: "Registered Subject",
        floor: 0,
        start_clock: "",
        end_clock: "",
        approx_sec: 0,
        crop_rel: s.dataset.rel,
        crop_pos: `${i + 1}/${sibs.length}`,
      }));
      if (typeof window.openSimpleCropLightbox === "function") {
        window.openSimpleCropLightbox(items, sibs.indexOf(img), false);
      }
    });
  });

  container.querySelectorAll(".wz-confirm-subj").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const res = await wzPost("/api/live/wizard/assign", {
          tracklet_id: wz.selectedTid,
          person_id: btn.dataset.pid,
          merge_tracklet_ids: [...wz.checkedSameCam],
          anchor_tracklet_id: btn.dataset.anc || null,
          confirmed_rank: btn.dataset.rank ? Number(btn.dataset.rank) : null,
          source: btn.dataset.src,
          cos_sim: Number(btn.dataset.cos),
          final_score: Number(btn.dataset.score),
          stage: btn.dataset.stage || null,
          beta: Number($("lv-beta").value),
        });
        wz.state = res.state;
        wz.checkedSameCam.clear();
        toast(`Linked ${wz.selectedTid} → ${btn.dataset.pid} (Rank #${btn.dataset.rank || "?"})!`);
        wzRenderHud();
        wzRenderCamStrip();
        await wzAdvanceAfterDecision();
      } catch (e) {
        toast(e.message, 4500);
      }
    });
  });
}

// ==================== RIGHT PANEL B: WITHIN-CAM BOT-SORT SPLIT MERGER ====================
function wzRenderSameCamMatches() {
  const list = $("wz-same-list");
  const matches = wz.matches?.same_cam_matches || [];
  if (!matches.length) {
    list.innerHTML = `<div class="muted-xs" style="padding:14px">No similar non-overlapping tracklets found in ${wz.selectedCam.toUpperCase()} (BoT-SORT kept this track cleanly intact!).</div>`;
    return;
  }

  list.innerHTML = matches
    .map((m) => {
      const checked = wz.checkedSameCam.has(m.tracklet_id);
      const dtTxt = m.delta_t >= 0 ? `+${Math.round(m.delta_t)}s later` : `${Math.round(Math.abs(m.delta_t))}s earlier`;
      const cropsHtml = (m.crops || [m.best_crop])
        .filter(Boolean)
        .map((cr) => `<img src="/api/crop/${cr}" loading="lazy" />`)
        .join("");

      const actionCtrl = m.assigned_pid
        ? `<button class="btn btn-green btn-xs wz-same-assign" data-pid="${m.assigned_pid}" data-cos="${m.cos_sim}">✓ Merge into ${m.assigned_pid}</button>`
        : `<label class="chk-inline" style="font-weight:800;color:#1d4ed8"><input type="checkbox" class="wz-same-chk" data-tid="${m.tracklet_id}" ${checked ? "checked" : ""} /> Merge Split</label>`;

      return `
        <div class="wz-same-card ${checked ? "checked" : ""}">
          <div class="wz-same-top">
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
              <strong>T-${m.local_id}</strong>
              <span class="lv-score-pill">${Math.round(m.cos_sim * 100)}% TransReID</span>
              <span class="muted-xs">${m.start_clock} → ${m.end_clock} (${dtTxt})</span>
            </div>
            <div class="ctrl-row">
              <button class="btn btn-outline btn-xs wz-same-watch" data-cam="${m.cam_id}" data-sec="${m.start_sec}" data-tid="${m.tracklet_id}">▶ Clip</button>
              ${actionCtrl}
            </div>
          </div>
          <div class="lv-cand-crops">${cropsHtml}</div>
        </div>
      `;
    })
    .join("");

  list.querySelectorAll(".wz-same-chk").forEach((chk) => {
    chk.addEventListener("change", () => {
      if (chk.checked) wz.checkedSameCam.add(chk.dataset.tid);
      else wz.checkedSameCam.delete(chk.dataset.tid);
      wzRenderSpotlight();
      wzRenderSubjectMatches();
      wzRenderSameCamMatches();
    });
  });

  list.querySelectorAll(".wz-same-watch").forEach((btn) => {
    btn.addEventListener("click", () => {
      wzOpenClipModal(btn.dataset.cam, Math.max(0, Number(btn.dataset.sec) - 3), btn.dataset.tid, `${btn.dataset.cam.toUpperCase()} · ${btn.dataset.tid}`);
    });
  });

  list.querySelectorAll(".wz-same-assign").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const res = await wzPost("/api/live/wizard/assign", {
          tracklet_id: wz.selectedTid,
          person_id: btn.dataset.pid,
          merge_tracklet_ids: [...wz.checkedSameCam],
          confirmed_rank: 1,
          source: "same_cam_merge",
          cos_sim: Number(btn.dataset.cos),
          final_score: Number(btn.dataset.cos),
          stage: "same_cam",
        });
        wz.state = res.state;
        wz.checkedSameCam.clear();
        toast(`Merged BoT-SORT split into ${btn.dataset.pid}!`);
        wzRenderHud();
        wzRenderCamStrip();
        await wzAdvanceAfterDecision();
      } catch (e) {
        toast(e.message, 4500);
      }
    });
  });
}

// ==================== WATCH CLIP MODAL (ON-DEMAND H.264 + 60 FPS YOLO BOXES) ====================
async function wzOpenClipModal(camId, startSec, highlightTid, title) {
  wz.cmOpen = true;
  wz.cmCam = camId;
  wz.cmStart = Math.max(0, Math.round(startSec / 5) * 5);
  wz.cmHighlightTid = highlightTid;
  wz.cmBoxes = null;

  $("clip-modal").style.display = "flex";
  $("cm-title").textContent = title || `${camId.toUpperCase()} Clip`;
  $("cm-clock").textContent = `${camId.toUpperCase()} · ${wzFmtClock(wz.cmStart)}`;
  $("cm-box-pill").textContent = "Loading YOLO + BoT-SORT boxes...";

  const vid = $("cm-video");
  vid.src = `/api/clip/${camId}?start=${wz.cmStart}&dur=${wz.cmDur}`;
  vid.load();
  vid.play().catch(() => {});
  wzStartClipRaf();

  try {
    const bd = await wzGet(`/api/live/camera/${camId}/clip_boxes?start=${wz.cmStart}&dur=${wz.cmDur}`);
    if (wz.cmOpen && wz.cmCam === camId && wz.cmStart === bd.start_sec) {
      wz.cmBoxes = bd;
      $("cm-box-pill").textContent = bd.frames?.length
        ? `YOLO + BoT-SORT Live (${bd.frames.length} frames)`
        : "No boxes in clip";
      wzResizeClipCanvas();
    }
  } catch (_) {
    $("cm-box-pill").textContent = "Boxes unavailable";
  }
}

function wzCloseClipModal() {
  wz.cmOpen = false;
  if (wz.cmRaf) cancelAnimationFrame(wz.cmRaf);
  wz.cmRaf = null;
  const vid = $("cm-video");
  if (vid) vid.pause();
  $("clip-modal").style.display = "none";
}

function wzResizeClipCanvas() {
  const st = $("cm-stage");
  const cv = $("cm-overlay");
  if (!st || !cv) return;
  cv.width = st.clientWidth;
  cv.height = Math.max(10, st.clientHeight - 44);
}

function wzStartClipRaf() {
  if (wz.cmRaf) cancelAnimationFrame(wz.cmRaf);
  const draw = () => {
    if (!wz.cmOpen) return;
    wzDrawClipOverlay();
    wz.cmRaf = requestAnimationFrame(draw);
  };
  wz.cmRaf = requestAnimationFrame(draw);
}

function wzDrawClipOverlay() {
  const cv = $("cm-overlay");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  const cb = wz.cmBoxes;
  if (!cb || !cb.frames || !cb.frames.length) return;

  const vid = $("cm-video");
  const tRel = vid.currentTime || 0;
  const frames = cb.frames;
  let lo = 0, hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t < tRel) lo = mid + 1;
    else hi = mid;
  }
  const f1 = frames[lo], f0 = frames[Math.max(0, lo - 1)];
  if (Math.min(Math.abs(f0.t - tRel), Math.abs(f1.t - tRel)) > 0.65) return;
  const useBoxes = (Math.abs(f0.t - tRel) <= Math.abs(f1.t - tRel)) ? f0.boxes : f1.boxes;

  const st = $("cm-stage");
  const sw = st.clientWidth, sh = st.clientHeight;
  const vw = vid.videoWidth || cb.frame_width || 960;
  const vh = vid.videoHeight || cb.frame_height || 540;
  const sc = Math.min(sw / vw, sh / vh);
  const ox = (sw - vw * sc) * 0.5, oy = (sh - vh * sc) * 0.5;
  const sx = (vw * sc) / cb.frame_width, sy = (vh * sc) / cb.frame_height;

  for (const b of useBoxes) {
    const rx = ox + b.bbox[0] * sx, ry = oy + b.bbox[1] * sy;
    const rw = (b.bbox[2] - b.bbox[0]) * sx, rh = (b.bbox[3] - b.bbox[1]) * sy;
    const isTarget = b.tracklet_id === wz.cmHighlightTid;
    const col = isTarget ? "#f59e0b" : (b.assigned_pid ? "#10b981" : "#3b82f6");
    ctx.strokeStyle = col;
    ctx.lineWidth = isTarget ? 3.5 : 2;
    ctx.strokeRect(rx, ry, rw, rh);
    const lbl = isTarget ? `★ TARGET T-${b.local_id}` : (b.assigned_pid ? `✓ ${b.assigned_pid}` : `T-${b.local_id}`);
    ctx.font = "bold 12px ui-monospace, monospace";
    const tw = ctx.measureText(lbl).width + 10;
    ctx.fillStyle = col;
    ctx.fillRect(rx, Math.max(2, ry - 20), tw, 19);
    ctx.fillStyle = "#fff";
    ctx.fillText(lbl, rx + 5, Math.max(15, ry - 6));
  }
}

// ==================== SUBJECTS MANAGER, MERGE & JOURNEY VIDEOS MODAL ====================
function wzOpenSubjectsModal() {
  $("subjects-modal").style.display = "flex";
  wzRenderSubjectsModal();
}

function wzRenderSubjectsModal() {
  const persons = wz.state?.persons || [];
  $("sm-count").textContent = persons.length;
  const valid = new Set(persons.map((p) => p.person_id));
  [...wz.smChecked].forEach((id) => { if (!valid.has(id)) wz.smChecked.delete(id); });
  $("sm-merge-selected").style.display = wz.smChecked.size >= 2 ? "inline-flex" : "none";
  $("sm-merge-cnt").textContent = wz.smChecked.size;

  const grid = $("sm-grid");
  if (!persons.length) {
    grid.innerHTML = `<div class="muted-xs" style="padding:18px">No subjects registered yet.</div>`;
    return;
  }

  grid.innerHTML = persons
    .map((p) => {
      const chk = wz.smChecked.has(p.person_id);
      const chips = p.tracklets
        .map((t) => `<span class="lv-hop-chip">${t.cam_id.toUpperCase()} · ${t.start_clock}<span class="chip-x sm-rm-tr" data-pid="${p.person_id}" data-tid="${t.tracklet_id}" title="Remove tracklet">×</span></span>`)
        .join("");
      return `
        <div class="sm-card ${chk ? "checked" : ""}">
          <div class="sm-top">
            <input type="checkbox" class="sm-chk" data-pid="${p.person_id}" ${chk ? "checked" : ""} />
            <img src="/api/crop/${p.cover_crop}" loading="lazy" />
            <div style="flex:1;min-width:0">
              <div style="display:flex;justify-content:space-between;align-items:center">
                <strong>${p.person_id} ${p.visited_both_floors ? "⇅F1" : ""}</strong>
                <span class="pill pill-blue">${p.unique_cameras.length} Cams · ${p.tracklets.length} tr</span>
              </div>
              <div class="muted-xs">${p.camera_path.join(" → ")}</div>
              <div class="muted-xs">${p.first_clock} → ${p.last_clock}</div>
            </div>
          </div>
          <div class="sm-chips">${chips}</div>
          <div class="ctrl-row" style="justify-content:flex-end">
            <button class="btn btn-navy btn-xs sm-jv" data-pid="${p.person_id}">🎬 Journey Video</button>
            <button class="btn btn-outline btn-xs sm-del" data-pid="${p.person_id}">🗑 Delete</button>
          </div>
        </div>
      `;
    })
    .join("");

  grid.querySelectorAll(".sm-chk").forEach((c) => {
    c.addEventListener("change", () => {
      if (c.checked) wz.smChecked.add(c.dataset.pid);
      else wz.smChecked.delete(c.dataset.pid);
      wzRenderSubjectsModal();
    });
  });

  grid.querySelectorAll(".sm-jv").forEach((b) => {
    b.addEventListener("click", () => {
      const p = persons.find((x) => x.person_id === b.dataset.pid);
      if (p && typeof window.playJourneyVideo === "function") {
        window.playJourneyVideo(p.person_id, { live: true, person: p });
      }
    });
  });

  grid.querySelectorAll(".sm-rm-tr").forEach((x) => {
    x.addEventListener("click", async () => {
      const res = await wzPost("/api/live/person/remove_tracklet", {
        person_id: x.dataset.pid,
        tracklet_id: x.dataset.tid,
      });
      wz.state = res.state;
      toast(`Unlinked ${x.dataset.tid} from ${x.dataset.pid}.`);
      wzRenderHud();
      wzRenderCamStrip();
      wzRenderSubjectsModal();
      await wzLoadCameraQueue(wz.selectedCam, false);
    });
  });

  grid.querySelectorAll(".sm-del").forEach((b) => {
    b.addEventListener("click", async () => {
      if (!confirm(`Delete ${b.dataset.pid} and unlock all its tracklets?`)) return;
      const res = await wzDelete(`/api/live/person/${b.dataset.pid}`);
      wz.state = res.state;
      toast(`Deleted ${b.dataset.pid}.`);
      wzRenderHud();
      wzRenderCamStrip();
      wzRenderSubjectsModal();
      await wzLoadCameraQueue(wz.selectedCam, false);
    });
  });
}
