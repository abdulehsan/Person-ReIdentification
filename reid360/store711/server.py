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
from typing import Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException, Query, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .clusterer import Store711Clusterer, VerifiedGTStore, prune_tracklet_outliers
from .journey_video import render_journey_video
from .config import (
    DEFAULT_DURATION_SEC,
    DEFAULT_SAMPLE_FPS,
    DEFAULT_SLICE_NAME,
    get_slice_paths,
    load_camera_catalog,
    load_topology_v4,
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


class PipelineController:
    """Runs the 3-stage 711 store pipeline in a background worker thread with live UI state."""

    def __init__(self, slice_name: str = DEFAULT_SLICE_NAME) -> None:
        self.slice_name = slice_name
        self.paths = get_slice_paths(slice_name)
        self.cameras = load_camera_catalog()
        self.topology = load_topology_v4()
        self.gt_store = VerifiedGTStore(slice_name)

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
        self.duration_sec: int = DEFAULT_DURATION_SEC
        self.sample_fps: float = DEFAULT_SAMPLE_FPS
        self.reid_model: str = "transreid_ssl_vit_base_ics"
        self.reid_threshold: float = 0.65
        self.topology_gating: bool = True

        self.preview_jpeg: Optional[bytes] = None
        self.preview_ver: int = 0
        self.embed_progress: Dict = {"done": 0, "total": 0, "pct": 0.0}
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
        _ctrl = PipelineController()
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
    }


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
    t = max(0.0, float(sec))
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
