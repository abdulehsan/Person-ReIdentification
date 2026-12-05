"""FastAPI backend for ReID-360 Live Surveillance Command Center.

Provides:
  - Clean Verkada/BriefCam web frontend at `/`
  - Per-camera live JPEG frame endpoints (`/api/frame/{cam_id}`) & smooth playback loop
  - WebSocket real-time state stream (`/ws/stream`) pushing detections, BoT-SORT -> ReID
    global ID handoffs, active identities, predicted next camera, alerts & telemetry
  - REST endpoints for subject switching, model hot-swap, HD Enhance toggle, Topology
    Gating toggle, click-to-lock Target of Interest, Query by Image, and MP4 Clip Export
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .feed_manager import CAMERA_NAMES, REPO_ROOT, SAIVTFeedManager
from .tracker_pipeline import MultiCamReIDPipeline

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
EXPORTS_DIR = os.path.join(REPO_ROOT, "reid360", "studio", "exports")
os.makedirs(EXPORTS_DIR, exist_ok=True)


class SettingsPatch(BaseModel):
    enhance_video: Optional[bool] = None
    topology_gating: Optional[bool] = None
    strict_topology: Optional[bool] = None
    reid_threshold: Optional[float] = None
    yolo_conf: Optional[float] = None
    show_gt_box: Optional[bool] = None
    timeout_frames: Optional[int] = None
    reid_model: Optional[str] = None


class PlaybackPatch(BaseModel):
    playing: Optional[bool] = None
    stride: Optional[int] = None
    target_fps: Optional[float] = None


class TargetPatch(BaseModel):
    global_id: Optional[str] = None


class StudioRuntime:
    """Manages background playback worker thread and WebSocket subscribers."""

    def __init__(self) -> None:
        self.feeds = SAIVTFeedManager()
        self.pipeline = MultiCamReIDPipeline(self.feeds, reid_model="osnet_ain_x1_0")
        self.playing: bool = False
        self.stride: int = 2
        self.target_fps: float = 12.0
        self.frame_version: int = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        # Advance 1 initial frame on boot so Cam 6 / initial subject frame is live immediately
        try:
            self.pipeline.step_next(frame_stride=1)
            self.frame_version += 1
        except Exception:
            pass

        while not self._stop.is_set():
            if not self.playing:
                time.sleep(0.04)
                continue
            t0 = time.perf_counter()
            try:
                self.pipeline.step_next(frame_stride=self.stride)
                self.frame_version += 1
            except Exception as exc:
                print(f"[ReID-360 Worker Error] {exc}")
                time.sleep(0.2)
                continue
            elapsed = time.perf_counter() - t0
            budget = 1.0 / max(1.0, self.target_fps)
            if elapsed < budget:
                time.sleep(budget - elapsed)

    def get_snapshot(self) -> dict:
        snap = self.pipeline.get_state_snapshot()
        snap["playback"] = {
            "playing": self.playing,
            "stride": self.stride,
            "target_fps": self.target_fps,
            "frame_version": self.frame_version,
        }
        return snap


app = FastAPI(title="ReID-360 Command Center", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_runtime: Optional[StudioRuntime] = None


def get_runtime() -> StudioRuntime:
    global _runtime
    if _runtime is None:
        _runtime = StudioRuntime()
    return _runtime


@app.on_event("startup")
def _on_startup() -> None:
    get_runtime()


@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/bootstrap")
def api_bootstrap():
    rt = get_runtime()
    return {
        "subjects": rt.feeds.list_subjects(),
        "cameras": [{"id": c, "name": CAMERA_NAMES[c]} for c in range(1, 9)],
        "topology": rt.feeds.topology,
        "transition_probs": rt.feeds.transition_probs,
        "models": rt.pipeline.reid.list_models(),
        "state": rt.get_snapshot(),
    }


@app.get("/api/state")
def api_state():
    return get_runtime().get_snapshot()


@app.get("/api/frame/{cam_id}")
def api_frame(cam_id: int, v: int = Query(default=0)):
    if cam_id < 1 or cam_id > 8:
        raise HTTPException(status_code=404, detail="Camera ID must be 1..8")
    jb = get_runtime().pipeline.get_cam_jpeg(cam_id)
    if not jb:
        raise HTTPException(status_code=404, detail="No frame ready")
    return Response(
        content=jb,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.post("/api/session/{subject_id}")
def api_select_subject(subject_id: int, autoplay: bool = True):
    rt = get_runtime()
    rt.playing = False
    try:
        rt.pipeline.reset_session(subject_id)
        rt.pipeline.step_next(frame_stride=1)
        rt.frame_version += 1
        rt.playing = autoplay
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return rt.get_snapshot()


@app.post("/api/playback")
def api_playback(patch: PlaybackPatch):
    rt = get_runtime()
    if patch.playing is not None:
        rt.playing = patch.playing
    if patch.stride is not None:
        rt.stride = max(1, min(10, int(patch.stride)))
    if patch.target_fps is not None:
        rt.target_fps = max(1.0, min(30.0, float(patch.target_fps)))
    return rt.get_snapshot()


@app.post("/api/step")
def api_step(stride: int = 2):
    rt = get_runtime()
    rt.playing = False
    rt.pipeline.step_next(frame_stride=max(1, stride))
    rt.frame_version += 1
    return rt.get_snapshot()


@app.post("/api/seek")
def api_seek(step_idx: int = 0):
    rt = get_runtime()
    rt.pipeline.seek_to_step(step_idx)
    rt.frame_version += 1
    return rt.get_snapshot()


@app.post("/api/reset")
def api_reset():
    rt = get_runtime()
    was_playing = rt.playing
    rt.playing = False
    rt.pipeline.reset_session(rt.pipeline.subject_id)
    rt.pipeline.step_next(frame_stride=1)
    rt.frame_version += 1
    rt.playing = was_playing
    return rt.get_snapshot()


@app.post("/api/target")
def api_set_target(patch: TargetPatch):
    rt = get_runtime()
    rt.pipeline.set_target(patch.global_id)
    return rt.get_snapshot()


@app.post("/api/settings")
def api_settings(patch: SettingsPatch):
    rt = get_runtime()
    p = rt.pipeline
    if patch.enhance_video is not None:
        p.enhance_video = patch.enhance_video
    if patch.topology_gating is not None:
        p.topology_gating = patch.topology_gating
    if patch.strict_topology is not None:
        p.strict_topology = patch.strict_topology
    if patch.reid_threshold is not None:
        p.reid_threshold = max(0.30, min(0.95, float(patch.reid_threshold)))
    if patch.yolo_conf is not None:
        p.yolo_conf = max(0.15, min(0.85, float(patch.yolo_conf)))
    if patch.show_gt_box is not None:
        p.show_gt_box = patch.show_gt_box
    if patch.timeout_frames is not None:
        p.timeout_frames = max(25, min(500, int(patch.timeout_frames)))
    if patch.reid_model is not None and patch.reid_model != p.reid.model_name:
        was_playing = rt.playing
        rt.playing = False
        p.switch_reid_model(patch.reid_model)
        p.step_next(frame_stride=1)
        rt.frame_version += 1
        rt.playing = was_playing
    return {
        "state": rt.get_snapshot(),
        "models": p.reid.list_models(),
    }


@app.post("/api/query/image")
async def api_query_image(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    rt = get_runtime()
    results = rt.pipeline.query_by_image(data)
    return {"matches": results, "state": rt.get_snapshot()}


@app.post("/api/export/mp4")
def api_export_mp4(stride: int = 3, fps: int = 12):
    rt = get_runtime()
    rt.playing = False
    sid = rt.pipeline.subject_id
    fname = f"reid360_subject_{sid:03d}_{rt.pipeline.reid.model_name}.mp4"
    out_path = os.path.join(EXPORTS_DIR, fname)
    info = rt.pipeline.export_annotated_mp4(out_path, frame_stride=stride, fps=fps)
    rt.frame_version += 1
    return {
        **info,
        "download_url": f"/api/export/download/{fname}",
        "filename": fname,
    }


@app.get("/api/export/download/{filename}")
def api_download_mp4(filename: str):
    safe = os.path.basename(filename)
    path = os.path.join(EXPORTS_DIR, safe)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Export not found")
    return FileResponse(path, media_type="video/mp4", filename=safe)


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket):
    await ws.accept()
    rt = get_runtime()
    last_sent_ver = -1
    try:
        while True:
            if rt.frame_version != last_sent_ver:
                last_sent_ver = rt.frame_version
                await ws.send_json(rt.get_snapshot())
            else:
                await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        return
    except Exception:
        return
