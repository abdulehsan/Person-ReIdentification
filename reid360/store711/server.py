"""FastAPI server for the 711 Super Store 30-Minute Pipeline & Annotation Studio.

Provides:
  - Live Pipeline Monitor WebSocket (`/ws/status`) & live annotated CCTV JPEG preview (`/api/preview`)
  - Non-blocking background pipeline controller (Start / Pause / Resume / Stop / Re-cluster)
  - Human-in-the-Loop Tracklet Verification API (Label / Merge / Split / Export GT)
  - Crop image serving straight from `F:\\711_pipeline\\slice_30m\\crops\\`
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple

import torch
from fastapi import FastAPI, HTTPException, Query, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .clusterer import Store711Clusterer, VerifiedGTStore, prune_tracklet_outliers
from .journey_video import render_journey_video
from .live_annotator import LiveAnnotatorEngine
from .config import (
    DEFAULT_DURATION_SEC,
    DEFAULT_SAMPLE_FPS,
    DEFAULT_SLICE_NAME,
    SLICE_PRESETS,
    get_slice_paths,
    get_slice_preset,
    load_camera_catalog,
    load_topology_v4,
    resolve_videos_dir,
)
from .extractor import Store711Extractor

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


class StartConfig(BaseModel):
    duration_sec: int = DEFAULT_DURATION_SEC
    sample_fps: float = DEFAULT_SAMPLE_FPS
    reid_model: str = "transreid_ssl_vit_base_ics"
    reid_threshold: float = 0.65
    topology_gating: bool = True
    force_restart: bool = False


class ReclusterRequest(BaseModel):
    reid_threshold: float = 0.65
    topology_gating: bool = True
    reid_model: str = "transreid_ssl_vit_base_ics"
    rerun_embeddings: bool = False


class LabelRequest(BaseModel):
    cluster_id: str
    label: str  # shopper | staff | mannequin | noise | unverified


class MergeRequest(BaseModel):
    target_id: str
    source_id: str


class MergeManyRequest(BaseModel):
    cluster_ids: List[str]


class LabelManyRequest(BaseModel):
    cluster_ids: List[str]
    label: str


class SplitRequest(BaseModel):
    cluster_id: str
    tracklet_id: str


class RemoveCropRequest(BaseModel):
    cluster_id: str
    tracklet_id: str
    crop_rel: str


class CleanOutliersRequest(BaseModel):
    min_medoid_sim: float = 0.56


class JourneyRenderRequest(BaseModel):
    max_seg_sec: float = 6.0
    fps: int = 10


class StartPersonRequest(BaseModel):
    tracklet_id: str
    role: str = "shopper"
    note: str = ""


class ConfirmHopRequest(BaseModel):
    person_id: str
    candidate_tracklet_id: str
    anchor_tracklet_id: Optional[str] = None
    confirmed_rank: Optional[int] = None
    source: str = "top5"
    cos_sim: Optional[float] = None
    final_score: Optional[float] = None
    stage: Optional[str] = None
    beta: float = 0.0


class RemoveTrackletRequest(BaseModel):
    person_id: str
    tracklet_id: str


class UpdatePersonRequest(BaseModel):
    person_id: str
    status: Optional[str] = None
    role: Optional[str] = None
    note: Optional[str] = None


class MergePersonsRequest(BaseModel):
    target_id: str
    source_ids: List[str]


class WizardRegisterRequest(BaseModel):
    tracklet_id: str
    merge_tracklet_ids: List[str] = []
    role: str = "shopper"
    top1_ai_score: Optional[float] = None
    top1_ai_pid: Optional[str] = None


class WizardAssignRequest(BaseModel):
    tracklet_id: str
    person_id: str
    merge_tracklet_ids: List[str] = []
    anchor_tracklet_id: Optional[str] = None
    confirmed_rank: Optional[int] = None
    source: str = "top5"
    cos_sim: Optional[float] = None
    final_score: Optional[float] = None
    stage: Optional[str] = None
    beta: float = 0.0


class WizardMarkRequest(BaseModel):
    tracklet_id: str
    status: str  # skipped | noise | pending


class WizardRemoveCropRequest(BaseModel):
    tracklet_id: str
    crop_rel: str


class WizardCamStatusRequest(BaseModel):
    cam_id: str
    status: str  # done | in_progress | todo


class SingleCamExtractRequest(BaseModel):
    sample_fps: Optional[float] = None
    force: bool = False


class ReviewerSwitchRequest(BaseModel):
    reviewer: str


class RuntimePathsRequest(BaseModel):
    slice_name: str
    videos_dir: Optional[str] = None
    out_dir: Optional[str] = None
    reviewer: Optional[str] = None


class PipelineController:
    """Runs the 3-stage 711 store pipeline in a background worker thread with live UI state."""

    def __init__(
        self,
        slice_name: str = DEFAULT_SLICE_NAME,
        videos_dir: Optional[str] = None,
        out_dir: Optional[str] = None,
        reviewer: Optional[str] = None,
    ) -> None:
        self.slice_name = slice_name
        self.preset = get_slice_preset(slice_name)
        self.videos_dir = resolve_videos_dir(slice_name, explicit_dir=videos_dir)
        self.out_dir = out_dir
        self.paths = get_slice_paths(slice_name, out_dir=out_dir)
        self.cameras = load_camera_catalog(slice_name=slice_name, videos_dir=self.videos_dir)
        self.topology = load_topology_v4()
        self.gt_store = VerifiedGTStore(slice_name)
        self.gt_store.paths = self.paths
        self.annotator = LiveAnnotatorEngine(slice_name=slice_name, out_dir=out_dir, reviewer=reviewer)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        self.running: bool = False
        self.paused: bool = False
        self.stage: str = "idle"  # idle | stage1_extract | stage2_embed | stage3_cluster | done | error
        self.error_msg: Optional[str] = None
        self.current_cam: Optional[str] = None
        self.started_at: float = 0.0
        self.duration_sec: int = int(self.preset.get("duration_sec", DEFAULT_DURATION_SEC))
        self.sample_fps: float = float(self.preset.get("default_fps", DEFAULT_SAMPLE_FPS))
        self.reid_model: str = "transreid_ssl_vit_base_ics"
        self.reid_threshold: float = 0.65
        self.topology_gating: bool = True

        self.preview_jpeg: Optional[bytes] = None
        self.preview_ver: int = 0
        self.embed_progress: Dict = {"done": 0, "total": 0, "pct": 0.0}
        self.single_cam_job: Dict = {"running": False, "cam_id": None, "phase": "idle", "pct": 0.0, "msg": ""}
        self.logs: List[str] = []
        self.cam_status: Dict[str, Dict] = {}
        self._init_cam_status_from_disk()

    def _log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            self.logs.insert(0, f"[{stamp}] {msg}")
            if len(self.logs) > 80:
                self.logs.pop()

    def _init_cam_status_from_disk(self) -> None:
        done_count = 0
        for c in self.cameras:
            cid = c["cam_id"]
            p = os.path.join(self.paths["tracks_dir"], f"{cid}.json")
            if os.path.isfile(p):
                try:
                    d = json.load(open(p, "r", encoding="utf-8"))
                    if d.get("status") == "done":
                        done_count += 1
                        self.cam_status[cid] = {
                            "cam_id": cid,
                            "short": c["short"],
                            "floor": c["floor"],
                            "state": "done",
                            "pct": 100.0,
                            "proc_fps": d.get("avg_proc_fps", 0.0),
                            "num_tracklets": d.get("num_tracklets", 0),
                            "elapsed_sec": d.get("elapsed_sec", 0.0),
                            "clock": f"{int(d.get('duration_sec', 1800))//60}m done",
                        }
                        continue
                except Exception:
                    pass
            self.cam_status[cid] = {
                "cam_id": cid,
                "short": c["short"],
                "floor": c["floor"],
                "state": "queued",
                "pct": 0.0,
                "proc_fps": 0.0,
                "num_tracklets": 0,
                "elapsed_sec": 0.0,
                "clock": "20:00:00",
            }
        if done_count == len(self.cameras) and os.path.isfile(self.paths["clusters_json"]):
            self.stage = "done"

    def start(self, cfg: StartConfig) -> Dict:
        with self._lock:
            if self.running:
                return self.get_status()
            self.duration_sec = int(cfg.duration_sec)
            self.sample_fps = float(cfg.sample_fps)
            self.reid_model = cfg.reid_model
            self.reid_threshold = float(cfg.reid_threshold)
            self.topology_gating = bool(cfg.topology_gating)
            self.running = True
            self.paused = False
            self.error_msg = None
            self.started_at = time.time()
            self._stop_event.clear()
            self._pause_event.clear()

        if cfg.force_restart:
            for c in self.cameras:
                p = os.path.join(self.paths["tracks_dir"], f"{c['cam_id']}.json")
                if os.path.isfile(p):
                    os.remove(p)
            for k in ("clusters_json", "verified_gt_json"):
                if os.path.isfile(self.paths[k]):
                    os.remove(self.paths[k])
            self._init_cam_status_from_disk()

        self._worker = threading.Thread(target=self._run_all_stages, daemon=True)
        self._worker.start()
        return self.get_status()

    def start_single_camera_extract(self, cam_id: str, sample_fps: Optional[float] = None, force: bool = False) -> Dict:
        """Run YOLO26l + BoT-SORT + TransReID-SSL embeddings for ONE selected camera only."""
        with self._lock:
            if self.running or self.single_cam_job.get("running"):
                raise RuntimeError("Another extraction job is already running.")
            cam = next((c for c in self.cameras if c["cam_id"] == cam_id), None)
            if not cam:
                raise KeyError(f"Camera '{cam_id}' not found.")
            if not cam.get("video_available"):
                raise FileNotFoundError(f"Video file for {cam_id} not found in {self.videos_dir}.")
            fps_use = float(sample_fps if sample_fps is not None else self.preset.get("default_fps", 5.0))
            self.single_cam_job = {
                "running": True,
                "cam_id": cam_id,
                "phase": "yolo_botsort",
                "pct": 0.0,
                "msg": f"Starting {cam_id.upper()} @ {fps_use} FPS...",
            }

        def _worker():
            try:
                extractor = Store711Extractor(
                    slice_name=self.slice_name,
                    start_sec=int(self.preset.get("start_sec", 0)),
                    duration_sec=int(self.preset.get("duration_sec", DEFAULT_DURATION_SEC)),
                    sample_fps=fps_use,
                    out_dir=self.paths["base"],
                )
                stop_ev = threading.Event()
                pause_ev = threading.Event()
                if force or not extractor.is_camera_done(cam_id):
                    res = extractor.extract_camera(
                        cam,
                        stop_event=stop_ev,
                        pause_event=pause_ev,
                        on_progress=lambda p: self.single_cam_job.update(
                            {
                                "phase": "yolo_botsort",
                                "pct": round(float(p["pct"]) * 0.78, 1),
                                "msg": f"{cam_id.upper()} YOLO+TrackTrack {p['pct']}% ({p['clock']} · {p['proc_fps']} FPS · {p['active_tracks']} tracks)",
                            }
                        ),
                    )
                    if res.get("status") != "done":
                        raise RuntimeError("Single-camera extraction stopped early.")
                if extractor._yolo is not None:
                    del extractor._yolo
                    extractor._yolo = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                # Run Stage 2 TransReID-SSL embeddings for all completed cameras so new cam is indexed!
                self.single_cam_job.update({"phase": "transreid", "pct": 80.0, "msg": f"Extracting TransReID-SSL embeddings for {cam_id.upper()}..."})
                cl = Store711Clusterer(slice_name=self.slice_name, model_name="transreid_ssl_vit_base_ics")
                cl.paths = self.paths
                cl.run_stage2_embeddings(
                    on_progress=lambda p: self.single_cam_job.update(
                        {"pct": round(80.0 + float(p.get("pct", 0.0)) * 0.19, 1), "msg": f"TransReID-SSL {p.get('done',0)}/{p.get('total',0)}"}
                    )
                )
                self.annotator.reload_slice_data()
                self._init_cam_status_from_disk()
                self.single_cam_job.update({"running": False, "phase": "done", "pct": 100.0, "msg": f"{cam_id.upper()} ready for review!"})
            except Exception as exc:
                self.single_cam_job.update({"running": False, "phase": "error", "msg": f"Error: {exc}"})

        threading.Thread(target=_worker, daemon=True).start()
        return self.single_cam_job

    def toggle_pause(self) -> Dict:
        if not self.running:
            return self.get_status()
        if self._pause_event.is_set():
            self._pause_event.clear()
            self.paused = False
            self._log("Resumed pipeline.")
        else:
            self._pause_event.set()
            self.paused = True
            self._log("Paused pipeline.")
        return self.get_status()

    def stop(self) -> Dict:
        self._stop_event.set()
        self._pause_event.clear()
        self.paused = False
        self._log("Stop requested — finishing current batch cleanly...")
        return self.get_status()

    def _run_all_stages(self) -> None:
        try:
            self.stage = "stage1_extract"
            self._log(
                f"Stage 1 started: {self.duration_sec//60} min x 20 cams @ {self.sample_fps} FPS (NVDEC + YOLO26l + BoT-SORT)"
            )
            extractor = Store711Extractor(
                slice_name=self.slice_name,
                duration_sec=self.duration_sec,
                sample_fps=self.sample_fps,
            )

            for c in self.cameras:
                if self._stop_event.is_set():
                    break
                cid = c["cam_id"]
                if extractor.is_camera_done(cid):
                    self._log(f"{cid} ({c['short']}) already checkpointed — skipping.")
                    continue
                self.current_cam = cid
                self.cam_status[cid]["state"] = "running"
                self._log(f"Processing {cid} ({c['short']})...")

                def _on_prog(p: Dict, cam_id=cid) -> None:
                    st = self.cam_status[cam_id]
                    st["pct"] = p["pct"]
                    st["proc_fps"] = p["proc_fps"]
                    st["clock"] = p["clock"]
                    st["num_tracklets"] = p["active_tracks"]
                    st["current_persons"] = p["current_persons"]

                def _on_prev(jpeg_bytes: bytes, _cam_id: str) -> None:
                    self.preview_jpeg = jpeg_bytes
                    self.preview_ver += 1

                res = extractor.extract_camera(
                    c,
                    stop_event=self._stop_event,
                    pause_event=self._pause_event,
                    on_progress=_on_prog,
                    on_preview=_on_prev,
                )
                if res.get("status") == "done":
                    self.cam_status[cid].update(
                        {
                            "state": "done",
                            "pct": 100.0,
                            "proc_fps": res["avg_proc_fps"],
                            "num_tracklets": res["num_tracklets"],
                            "elapsed_sec": res["elapsed_sec"],
                            "clock": f"{self.duration_sec//60}m done",
                        }
                    )
                    self._log(
                        f"Finished {cid}: {res['num_tracklets']} tracklets in {res['elapsed_sec']}s ({res['avg_proc_fps']} FPS)"
                    )
                else:
                    self.cam_status[cid]["state"] = "stopped"
                    break

            # Free YOLO VRAM before Stage 2 TransReID-SSL!
            if extractor._yolo is not None:
                del extractor._yolo
                extractor._yolo = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if self._stop_event.is_set():
                self.stage = "idle"
                self.current_cam = None
                self._log("Pipeline stopped cleanly (completed cameras are saved).")
                return

            # Stage 2: TransReID-SSL ViT-B/16+ICS tracklet embeddings
            self.stage = "stage2_embed"
            self.current_cam = None
            self._log(f"Stage 2 started: Extracting {self.reid_model} embeddings for all tracklets...")
            clusterer = Store711Clusterer(
                slice_name=self.slice_name,
                model_name=self.reid_model,
                reid_threshold=self.reid_threshold,
                topology_gating=self.topology_gating,
            )
            clusterer.run_stage2_embeddings(on_progress=lambda p: setattr(self, "embed_progress", p))
            self._log("Stage 2 complete: Tracklet embeddings saved.")

            # Stage 3: Rev 4.0 Topology Clustering & Distinct Person Counting
            self.stage = "stage3_cluster"
            self._log("Stage 3 started: Rev 4.0 2-Floor Topology-Guided Global ID Clustering...")
            payload = clusterer.run_stage3_clustering()
            s = payload["summary"]
            self._log(
                f"ALL STAGES COMPLETE! {s['raw_botsort_tracklets']} raw tracks -> {s['total_clusters']} Global IDs "
                f"(~{s['distinct_shoppers_est']} distinct shoppers, {s['cross_floor_visitors']} visited both floors)."
            )
            self.stage = "done"
        except Exception as exc:
            self.stage = "error"
            self.error_msg = str(exc)
            self._log(f"ERROR: {exc}")
        finally:
            self.running = False
            self.paused = False
            self.current_cam = None

    def recluster_now(self, req: ReclusterRequest) -> Dict:
        # 1. Always take an automatic backup BEFORE re-clustering!
        self.gt_store.create_backup("pre_recluster")
        # 2. Lock every cluster the user has already labeled (shopper / staff / mannequin / noise)
        existing = self.gt_store.load()
        locked = []
        if existing:
            for c in existing.get("clusters", []):
                if c.get("label") in ("shopper", "staff", "mannequin", "noise") and c.get("label") != c.get("auto_suggested"):
                    locked.append(c)
                elif c.get("label") == "shopper":
                    locked.append(c)

        clusterer = Store711Clusterer(
            slice_name=self.slice_name,
            model_name=req.reid_model,
            reid_threshold=req.reid_threshold,
            topology_gating=req.topology_gating,
        )
        if req.rerun_embeddings:
            self._log(f"Re-extracting embeddings with {req.reid_model}...")
            clusterer.run_stage2_embeddings(on_progress=lambda p: setattr(self, "embed_progress", p))
        payload = clusterer.run_stage3_clustering(
            reid_threshold=req.reid_threshold,
            topology_gating=req.topology_gating,
            locked_clusters=locked,
        )
        self.gt_store.save(payload, skip_backup=True)
        self._log(
            f"Re-clustered unverified tracklets (preserved {len(locked)} verified clusters, "
            f"thresh={req.reid_threshold}, topo={req.topology_gating}): "
            f"{payload['summary']['total_clusters']} total clusters."
        )
        return payload

    def get_status(self) -> Dict:
        cams_list = [self.cam_status[c["cam_id"]] for c in self.cameras]
        done_cams = sum(1 for c in cams_list if c["state"] == "done")
        total_pct = sum(c["pct"] for c in cams_list) / max(1, len(cams_list))
        total_tracks = sum(int(c.get("num_tracklets", 0)) for c in cams_list)

        eta_sec = None
        if self.running and total_pct > 1.5 and self.stage == "stage1_extract":
            elapsed = time.time() - self.started_at
            done_frac = total_pct / 100.0
            # Estimate only remaining fraction based on active run rate
            rem = elapsed * (1.0 - done_frac) / max(done_frac, 0.01)
            eta_sec = int(round(rem))

        vram_mb = (
            round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
            if torch.cuda.is_available()
            else 0.0
        )
        gt = self.gt_store.load()
        return {
            "running": self.running,
            "paused": self.paused,
            "stage": self.stage,
            "error": self.error_msg,
            "current_cam": self.current_cam,
            "duration_sec": self.duration_sec,
            "sample_fps": self.sample_fps,
            "reid_model": self.reid_model,
            "reid_threshold": self.reid_threshold,
            "topology_gating": self.topology_gating,
            "done_cams": done_cams,
            "total_cams": len(cams_list),
            "overall_pct": round(total_pct, 1),
            "total_tracklets_extracted": total_tracks,
            "eta_sec": eta_sec,
            "preview_ver": self.preview_ver,
            "embed_progress": self.embed_progress,
            "vram_mb": vram_mb,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "cameras": cams_list,
            "has_clusters": gt is not None,
            "summary": gt["summary"] if gt else None,
            "logs": self.logs[:30],
        }


app = FastAPI(title="ReID-360 · 711 Super Store 30-Min Pipeline Studio")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_ctrl: Optional[PipelineController] = None


def get_ctrl() -> PipelineController:
    global _ctrl
    if _ctrl is None:
        _ctrl = PipelineController(
            slice_name=os.environ.get("STORE711_SLICE", DEFAULT_SLICE_NAME),
            videos_dir=os.environ.get("STORE711_VIDEOS_DIR"),
            out_dir=os.environ.get("STORE711_OUT_DIR"),
            reviewer=os.environ.get("STORE711_REVIEWER"),
        )
    return _ctrl


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/bootstrap")
def api_bootstrap():
    c = get_ctrl()
    return {
        "status": c.get_status(),
        "topology": c.topology,
        "cameras_meta": c.cameras,
        "slice_presets": list(SLICE_PRESETS.values()),
        "runtime": {
            "slice_name": c.slice_name,
            "videos_dir": c.videos_dir or "",
            "out_dir": c.paths["base"],
            "reviewer": c.annotator.reviewer,
        },
        "live_annotator": c.annotator.get_state_summary(),
    }


@app.post("/api/runtime/switch")
def api_runtime_switch(req: RuntimePathsRequest):
    global _ctrl
    if _ctrl is not None and _ctrl.running:
        raise HTTPException(status_code=409, detail="Stop active extraction before switching slice.")
    _ctrl = PipelineController(
        slice_name=req.slice_name,
        videos_dir=req.videos_dir or None,
        out_dir=req.out_dir or None,
        reviewer=req.reviewer or None,
    )
    return api_bootstrap()


# =====================================================================
# Live Track & Annotate Platform APIs (SRS/SDS Algorithms 1-6)
# =====================================================================
@app.get("/api/live/state")
def api_live_state():
    return get_ctrl().annotator.get_state_summary()


@app.post("/api/live/reviewer")
def api_live_reviewer(req: ReviewerSwitchRequest):
    return get_ctrl().annotator.set_reviewer(req.reviewer)


@app.post("/api/live/reload")
def api_live_reload():
    c = get_ctrl()
    info = c.annotator.reload_slice_data()
    return {"reloaded": info, "state": c.annotator.get_state_summary()}


@app.get("/api/live/camera/{cam_id}/timeline")
def api_live_camera_timeline(cam_id: str):
    return get_ctrl().annotator.get_camera_timeline(cam_id)


@app.get("/api/live/camera/{cam_id}/frame")
def api_live_camera_frame(cam_id: str, sec: float = Query(default=0.0)):
    return get_ctrl().annotator.get_frame_state(cam_id, sec)


@app.post("/api/live/person/start")
def api_live_start_person(req: StartPersonRequest):
    try:
        return get_ctrl().annotator.start_person(req.tracklet_id, role=req.role, note=req.note)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/live/person/{person_id}/candidates")
def api_live_candidates(
    person_id: str,
    anchor_tracklet_id: Optional[str] = Query(default=None),
    beta: float = Query(default=0.0),
    gamma: float = Query(default=0.5),
    prefilter_feasible: bool = Query(default=True),
    max_window_sec: float = Query(default=240.0),
    allow_same_cam: bool = Query(default=True),
    direction: str = Query(default="forward"),
    scope: str = Query(default="depth2"),
):
    try:
        return get_ctrl().annotator.get_candidates(
            person_id=person_id,
            anchor_tracklet_id=anchor_tracklet_id,
            beta=beta,
            gamma=gamma,
            prefilter_feasible=prefilter_feasible,
            max_window_sec=max_window_sec,
            allow_same_cam=allow_same_cam,
            direction=direction,
            scope=scope,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/live/person/confirm_hop")
def api_live_confirm_hop(req: ConfirmHopRequest):
    try:
        return get_ctrl().annotator.confirm_hop(
            person_id=req.person_id,
            candidate_tracklet_id=req.candidate_tracklet_id,
            anchor_tracklet_id=req.anchor_tracklet_id,
            confirmed_rank=req.confirmed_rank,
            source=req.source,
            cos_sim=req.cos_sim,
            final_score=req.final_score,
            stage=req.stage,
            beta=req.beta,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/live/person/remove_tracklet")
def api_live_remove_tracklet(req: RemoveTrackletRequest):
    try:
        return get_ctrl().annotator.remove_tracklet_from_person(req.person_id, req.tracklet_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/live/person/update")
def api_live_update_person(req: UpdatePersonRequest):
    try:
        return get_ctrl().annotator.update_person_status(
            req.person_id, status=req.status, role=req.role, note=req.note
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.delete("/api/live/person/{person_id}")
def api_live_delete_person(person_id: str):
    try:
        return get_ctrl().annotator.delete_person(person_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/live/person/merge")
def api_live_merge_persons(req: MergePersonsRequest):
    try:
        return get_ctrl().annotator.merge_persons(req.target_id, req.source_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# =====================================================================
# Camera-by-Camera Wizard Endpoints (Time Flow + Within-Cam BoT-SORT Merge)
# =====================================================================
@app.get("/api/live/camera/{cam_id}/queue")
def api_wizard_camera_queue(
    cam_id: str,
    sort_mode: str = Query(default="time"),
    filter_mode: str = Query(default="pending"),
    min_dur: float = Query(default=0.0),
):
    return get_ctrl().annotator.get_camera_queue(
        cam_id=cam_id,
        sort_mode=sort_mode,
        filter_mode=filter_mode,
        min_dur=min_dur,
    )


@app.get("/api/live/tracklet/{tracklet_id}/matches")
def api_wizard_tracklet_matches(
    tracklet_id: str,
    beta: float = Query(default=0.0),
    gamma: float = Query(default=0.5),
    scope: str = Query(default="depth2"),
    prefilter_feasible: bool = Query(default=True),
):
    try:
        return get_ctrl().annotator.get_tracklet_matches(
            tracklet_id=tracklet_id,
            beta=beta,
            gamma=gamma,
            scope=scope,
            prefilter_feasible=prefilter_feasible,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/live/wizard/register_new")
def api_wizard_register_new(req: WizardRegisterRequest):
    try:
        return get_ctrl().annotator.wizard_register_new(
            tracklet_id=req.tracklet_id,
            merge_tracklet_ids=req.merge_tracklet_ids,
            role=req.role,
            top1_ai_score=req.top1_ai_score,
            top1_ai_pid=req.top1_ai_pid,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/live/wizard/assign")
def api_wizard_assign(req: WizardAssignRequest):
    try:
        return get_ctrl().annotator.wizard_assign_to_subject(
            tracklet_id=req.tracklet_id,
            person_id=req.person_id,
            merge_tracklet_ids=req.merge_tracklet_ids,
            anchor_tracklet_id=req.anchor_tracklet_id,
            confirmed_rank=req.confirmed_rank,
            source=req.source,
            cos_sim=req.cos_sim,
            final_score=req.final_score,
            stage=req.stage,
            beta=req.beta,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/live/wizard/mark")
def api_wizard_mark(req: WizardMarkRequest):
    try:
        return get_ctrl().annotator.wizard_mark_tracklet(req.tracklet_id, req.status)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/live/wizard/remove_crop")
def api_wizard_remove_crop(req: WizardRemoveCropRequest):
    try:
        return get_ctrl().annotator.wizard_remove_crop(req.tracklet_id, req.crop_rel)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/live/wizard/camera_status")
def api_wizard_camera_status(req: WizardCamStatusRequest):
    try:
        return get_ctrl().annotator.wizard_set_camera_status(req.cam_id, req.status)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/live/camera/{cam_id}/extract")
def api_wizard_extract_camera(cam_id: str, req: SingleCamExtractRequest):
    try:
        return get_ctrl().start_single_camera_extract(cam_id, sample_fps=req.sample_fps, force=req.force)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/live/extract_status")
def api_wizard_extract_status():
    return get_ctrl().single_cam_job


@app.get("/api/live/browse/{cam_id}")
def api_live_browse(
    cam_id: str,
    center_sec: float = Query(default=0.0),
    before_sec: float = Query(default=15.0),
    after_sec: float = Query(default=180.0),
    person_id: Optional[str] = Query(default=None),
):
    return get_ctrl().annotator.browse_camera_window(
        cam_id=cam_id,
        center_sec=center_sec,
        before_sec=before_sec,
        after_sec=after_sec,
        person_id=person_id,
    )


@app.get("/api/live/export")
def api_live_export():
    c = get_ctrl()
    p = c.annotator.annotation_path()
    if not os.path.isfile(p):
        c.annotator._save_gt(c.annotator.load_gt())
    return FileResponse(p, media_type="application/json", filename=os.path.basename(p))


@app.post("/api/live/journey/render/{person_id}")
def api_live_render_journey(person_id: str, req: JourneyRenderRequest):
    """Render a 1440x810 HD split-screen Rev 5.0 Journey Video for any annotated person."""
    c = get_ctrl()
    gt = c.annotator.load_gt()
    person = next((x for x in gt.get("persons", []) if x["person_id"] == person_id), None)
    if not person:
        raise HTTPException(status_code=404, detail=f"Annotated person '{person_id}' not found.")
    cluster_like = {
        "cluster_id": person["person_id"],
        "cover_crop": person.get("cover_crop", ""),
        "tracklets": person.get("tracklets", []),
    }
    try:
        return render_journey_video(
            cluster=cluster_like,
            cameras_meta=c.cameras,
            slice_name=c.slice_name,
            max_seg_sec=req.max_seg_sec,
            out_fps=max(6, min(15, int(req.fps))),
            out_dir=c.paths["base"],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


def _ensure_h264_clip(c: PipelineController, cam_id: str, start: float, dur: float) -> Tuple[str, float, float]:
    cam = next((x for x in c.cameras if x["cam_id"] == cam_id), None)
    if not cam or not cam.get("video_available"):
        raise HTTPException(status_code=404, detail=f"Video not available for {cam_id}")
    ff = shutil.which("ffmpeg")
    if not ff:
        raise HTTPException(status_code=500, detail="ffmpeg not found")

    dur_clamped = max(4.0, min(120.0, float(dur)))
    q_start = max(0.0, round(float(start) / 5.0) * 5.0)
    seek_in_vid = max(0.0, q_start - float(cam.get("video_start_sec", 0.0)))

    cache_dir = os.path.join(c.paths["base"], "clip_cache")
    os.makedirs(cache_dir, exist_ok=True)
    fname = f"{cam_id}_s{int(q_start)}_d{int(dur_clamped)}.mp4"
    out_path = os.path.join(cache_dir, fname)

    if not os.path.isfile(out_path) or os.path.getsize(out_path) < 2000:
        tmp_path = out_path + f".{threading.get_ident()}.tmp.mp4"
        cmd = [
            ff, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{seek_in_vid:.2f}",
            "-i", cam["video_path"],
            "-t", f"{dur_clamped:.2f}",
            "-an",
            "-vf", "scale=960:540",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "24",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            tmp_path,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        if proc.returncode != 0 or not os.path.isfile(tmp_path):
            raise HTTPException(status_code=500, detail=f"Clip transcode failed: {proc.stderr.decode('utf-8', 'ignore')[:200]}")
        try:
            os.replace(tmp_path, out_path)
        except OSError:
            if os.path.isfile(tmp_path):
                os.remove(tmp_path)

    return out_path, q_start, dur_clamped


@app.get("/api/clip/{cam_id}")
def api_clip_h264(
    cam_id: str,
    start: float = Query(default=0.0),
    dur: float = Query(default=60.0),
):
    """Serve a browser-universal H.264 960x540 clip around store time `start` (cached)."""
    out_path, _qs, _dc = _ensure_h264_clip(get_ctrl(), cam_id, start, dur)
    return FileResponse(out_path, media_type="video/mp4", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/live/camera/{cam_id}/clip_boxes")
def api_live_clip_boxes(
    cam_id: str,
    start: float = Query(default=0.0),
    dur: float = Query(default=60.0),
):
    """Return all live YOLO + BoT-SORT bounding boxes for a 60s clip in ONE single fetch."""
    c = get_ctrl()
    # Try precomputed first (0ms), otherwise ensure clip exists and run cached on-demand GPU YOLO
    out_path = None
    if c.annotator._load_boxes_for_cam(cam_id) is None:
        out_path, start, dur = _ensure_h264_clip(c, cam_id, start, dur)
    else:
        dur = max(4.0, min(120.0, float(dur)))
        start = max(0.0, round(float(start) / 5.0) * 5.0)
    return c.annotator.get_clip_boxes(cam_id, start, dur, clip_mp4_path=out_path)


@app.get("/api/status")
def api_status():
    return get_ctrl().get_status()


@app.get("/api/preview")
def api_preview(v: int = Query(default=0)):
    c = get_ctrl()
    if c.preview_jpeg:
        return Response(
            content=c.preview_jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )
    # Show c01 reference frame before run starts
    ref = c.cameras[0]["ref_frame_path"] if c.cameras else ""
    if ref and os.path.isfile(ref):
        return FileResponse(ref, media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="No preview yet")


@app.get("/api/crop/{cam_id}/{filename}")
def api_crop(cam_id: str, filename: str):
    c = get_ctrl()
    safe_cam = os.path.basename(cam_id)
    safe_fn = os.path.basename(filename)
    p = os.path.join(c.paths["crops_dir"], safe_cam, safe_fn)
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail="Crop not found")
    return FileResponse(p, media_type="image/jpeg")


@app.post("/api/pipeline/start")
def api_start(cfg: StartConfig):
    return get_ctrl().start(cfg)


@app.post("/api/pipeline/pause")
def api_pause():
    return get_ctrl().toggle_pause()


@app.post("/api/pipeline/stop")
def api_stop():
    return get_ctrl().stop()


@app.post("/api/pipeline/recluster")
def api_recluster(req: ReclusterRequest):
    return get_ctrl().recluster_now(req)


@app.get("/api/clusters")
def api_clusters():
    gt = get_ctrl().gt_store.load()
    if not gt:
        return {"ready": False, "summary": None, "clusters": []}
    return {"ready": True, **gt}


@app.post("/api/gt/label")
def api_gt_label(req: LabelRequest):
    try:
        return get_ctrl().gt_store.set_label(req.cluster_id, req.label)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/gt/merge")
def api_gt_merge(req: MergeRequest):
    try:
        return get_ctrl().gt_store.merge_clusters(req.target_id, req.source_id)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/gt/merge_many")
def api_gt_merge_many(req: MergeManyRequest):
    try:
        res = get_ctrl().gt_store.merge_many(req.cluster_ids)
        return {"merged_id": res["merged_id"], "ready": True, **res["data"]}
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/gt/label_many")
def api_gt_label_many(req: LabelManyRequest):
    try:
        return get_ctrl().gt_store.label_many(req.cluster_ids, req.label)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/gt/similar/{cluster_id}")
def api_gt_similar(cluster_id: str):
    return {"cluster_id": cluster_id, "suggestions": get_ctrl().gt_store.find_similar(cluster_id, top_k=8)}


@app.post("/api/gt/split")
def api_gt_split(req: SplitRequest):
    try:
        return get_ctrl().gt_store.split_tracklet(req.cluster_id, req.tracklet_id)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/gt/remove_crop")
def api_gt_remove_crop(req: RemoveCropRequest):
    try:
        return get_ctrl().gt_store.remove_crop(req.cluster_id, req.tracklet_id, req.crop_rel)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/pipeline/clean_outliers")
def api_clean_outliers(req: CleanOutliersRequest):
    res = prune_tracklet_outliers(
        slice_name=get_ctrl().slice_name,
        min_medoid_sim=req.min_medoid_sim,
    )
    return {
        "pruned_crops": res["pruned_crops"],
        "affected_tracklets": res["affected_tracklets"],
        "ready": True,
        **res["data"],
    }


@app.get("/api/scene/{cam_id}")
def api_scene_frame(cam_id: str, sec: float = Query(default=0.0)):
    """Extract the full 1280x720 wide-angle CCTV frame at `sec` from the read-only video."""
    c = get_ctrl()
    cam = next((x for x in c.cameras if x["cam_id"] == cam_id), None)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    ff = shutil.which("ffmpeg")
    if not ff:
        raise HTTPException(status_code=500, detail="ffmpeg not found")
    t = max(0.0, float(sec) - float(cam.get("video_start_sec", 0.0)))
    cmd = [
        ff, "-hide_banner", "-loglevel", "error",
        "-ss", f"{t:.2f}",
        "-i", cam["video_path"],
        "-frames:v", "1",
        "-vf", "scale=1280:720",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-q:v", "3",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=12)
    if proc.returncode != 0 or len(proc.stdout) < 1000:
        raise HTTPException(status_code=500, detail="Could not extract scene frame")
    return Response(content=proc.stdout, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/gt/export/json")
def api_export_json():
    p = get_ctrl().paths["verified_gt_json"]
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail="Verified GT not ready yet")
    return FileResponse(p, media_type="application/json", filename="711_store_30m_verified_gt.json")


@app.post("/api/gt/restore_backup")
def api_restore_backup():
    try:
        return {"ready": True, **get_ctrl().gt_store.restore_latest_backup()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/journey/render/{cluster_id}")
def api_render_journey(cluster_id: str, req: JourneyRenderRequest):
    c = get_ctrl()
    gt = c.gt_store.load()
    if not gt:
        raise HTTPException(status_code=404, detail="No clusters loaded.")
    cl = next((x for x in gt.get("clusters", []) if x["cluster_id"] == cluster_id), None)
    if not cl:
        raise HTTPException(status_code=404, detail=f"Cluster {cluster_id} not found.")
    try:
        return render_journey_video(
            cluster=cl,
            cameras_meta=c.cameras,
            slice_name=c.slice_name,
            max_seg_sec=req.max_seg_sec,
            out_fps=max(6, min(15, int(req.fps))),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/journey/video/{filename}")
def api_serve_journey_video(filename: str):
    c = get_ctrl()
    safe = os.path.basename(filename)
    p = os.path.join(c.paths["base"], "journeys", safe)
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail="Journey video not found")
    return FileResponse(p, media_type="video/mp4", filename=safe)


@app.websocket("/ws/status")
async def ws_status(ws: WebSocket):
    await ws.accept()
    c = get_ctrl()
    try:
        while True:
            await ws.send_json(c.get_status())
            await asyncio.sleep(0.6)
    except Exception:
        return
