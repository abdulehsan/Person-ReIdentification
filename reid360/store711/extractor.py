"""Stage 1: Fast, Resumable Multi-Camera YOLO26l + TrackTrack (CVPR 2025) Extractor.

Uses:
  - Overlapped FFmpeg CUDA NVDEC decoding (`1280x720 @ 5.0 FPS` default)
  - Batched GPU `YOLO26l` + **TrackTrack (CVPR 2025)** (`tracktrack_711.yaml`):
      * Track-Perspective Association (TPA) + NMS-deleted occlusion recovery (`dets_del`)
      * Track-Aware Initialization (TAI) to curb duplicate fragmented tracks
      * Native YOLO ReID features (`with_reid: True, model: auto`) to prevent crossover ID switches
      * Static ceiling CCTV (`gmc_method: none`)
  - Saves rich crops (`max_crops=20`), compact per-frame boxes (`tracks/cXX_boxes.json`) for
    smooth 60 FPS clickable overlays, and atomic per-camera checkpoints (`tracks/cXX.json`) so
    any teammate can pause/resume anytime with Ctrl+C.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import signal
import subprocess
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .config import (
    DEFAULT_SLICE_NAME,
    MODULE_DIR,
    YOLO_WEIGHTS,
    fmt_store_clock,
    get_slice_paths,
    get_slice_preset,
    load_camera_catalog,
)

DECODE_W = 1280
DECODE_H = 720
TRACKTRACK_YAML = os.path.join(MODULE_DIR, "tracktrack_711.yaml")


def _blur_score(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class _TrackAccumulator:
    """Collects bbox trajectory + top-K sharpest diverse crops for one TrackTrack ID."""

    __slots__ = (
        "cam_id",
        "local_id",
        "first_sec",
        "last_sec",
        "num_frames",
        "conf_sum",
        "centers",
        "areas",
        "best_crops",
        "last_box",
    )

    def __init__(self, cam_id: str, local_id: int, t_sec: float) -> None:
        self.cam_id = cam_id
        self.local_id = local_id
        self.first_sec = t_sec
        self.last_sec = t_sec
        self.num_frames = 0
        self.conf_sum = 0.0
        self.centers: List[Tuple[float, float]] = []
        self.areas: List[float] = []
        self.best_crops: List[Tuple[float, float, Tuple[int, int, int, int], np.ndarray]] = []
        self.last_box: Tuple[int, int, int, int] = (0, 0, 0, 0)

    def update(
        self,
        t_sec: float,
        box: Tuple[int, int, int, int],
        conf: float,
        frame_bgr: np.ndarray,
        max_crops: int = 20,
    ) -> None:
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        area = float(bw * bh)
        self.last_sec = t_sec
        self.num_frames += 1
        self.conf_sum += conf
        self.centers.append(((x1 + x2) * 0.5, (y1 + y2) * 0.5))
        self.areas.append(area)
        self.last_box = box

        if bw < 28 or bh < 60:
            return
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return
        sharp = min(800.0, _blur_score(crop))
        aspect = bh / max(float(bw), 1.0)
        aspect_bonus = 1.0 if 1.4 <= aspect <= 3.8 else 0.72
        quality = conf * (area ** 0.35) * (0.45 + 0.55 * (sharp / 300.0)) * aspect_bonus

        if len(self.best_crops) < max_crops:
            if not self.best_crops or (t_sec - self.best_crops[-1][1]) >= 0.45 or quality > self.best_crops[-1][0] * 1.25:
                self.best_crops.append((quality, t_sec, box, crop.copy()))
        else:
            min_idx = min(range(len(self.best_crops)), key=lambda i: self.best_crops[i][0])
            if quality > self.best_crops[min_idx][0] * 1.12:
                self.best_crops[min_idx] = (quality, t_sec, box, crop.copy())

    def finalize_and_save(self, crops_cam_dir: str) -> Optional[Dict]:
        if self.num_frames < 3 or not self.best_crops:
            return None
        os.makedirs(crops_cam_dir, exist_ok=True)
        kept = sorted(self.best_crops, key=lambda x: x[1])
        saved_rel_paths = []
        crop_boxes = []
        best_q = -1.0
        best_crop_rel = ""
        for idx, (q, ts, box, crop_bgr) in enumerate(kept):
            fname = f"{self.cam_id}_T{self.local_id:04d}_{idx}.jpg"
            abs_p = os.path.join(crops_cam_dir, fname)
            ch, cw = crop_bgr.shape[:2]
            if ch > 384:
                sc = 384.0 / ch
                crop_bgr = cv2.resize(crop_bgr, (max(1, int(cw * sc)), 384), interpolation=cv2.INTER_AREA)
            cv2.imwrite(abs_p, crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            rel = f"{self.cam_id}/{fname}"
            saved_rel_paths.append(rel)
            crop_boxes.append({"t": round(ts, 2), "box": list(box)})
            if q > best_q:
                best_q = q
                best_crop_rel = rel

        xs = [p[0] for p in self.centers]
        ys = [p[1] for p in self.centers]
        span_px = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))
        dur = max(0.0, self.last_sec - self.first_sec)

        auto_flag = "normal"
        if dur >= 40.0 and span_px < 18.0:
            auto_flag = "static_candidate"
        elif dur >= 120.0 and span_px < 60.0:
            auto_flag = "staff_candidate"

        return {
            "tracklet_id": f"{self.cam_id}_T{self.local_id:04d}",
            "cam_id": self.cam_id,
            "local_id": self.local_id,
            "start_sec": round(self.first_sec, 2),
            "end_sec": round(self.last_sec, 2),
            "start_clock": fmt_store_clock(self.first_sec),
            "end_clock": fmt_store_clock(self.last_sec),
            "duration_sec": round(dur, 2),
            "num_frames": self.num_frames,
            "avg_conf": round(self.conf_sum / max(1, self.num_frames), 3),
            "avg_area": round(float(np.mean(self.areas)), 1),
            "motion_span_px": round(span_px, 1),
            "auto_flag": auto_flag,
            "best_crop": best_crop_rel,
            "crops": saved_rel_paths,
            "crop_meta": crop_boxes,
        }


class Store711Extractor:
    """Runs resumable Stage 1 extraction (YOLO26l + TrackTrack @ 5 FPS) per camera."""

    def __init__(
        self,
        slice_name: str = DEFAULT_SLICE_NAME,
        start_sec: Optional[int] = None,
        duration_sec: Optional[int] = None,
        sample_fps: Optional[float] = None,
        out_dir: Optional[str] = None,
        batch_size: int = 8,
        yolo_conf: float = 0.25,  # Low floor so TrackTrack's TPA + TAI can recover occluded shoppers!
        max_crops: int = 20,
        tracker_name: str = "tracktrack",
    ) -> None:
        preset = get_slice_preset(slice_name)
        self.slice_name = slice_name
        self.paths = get_slice_paths(slice_name, out_dir=out_dir)
        self.start_sec = int(preset["start_sec"] if start_sec is None else start_sec)
        self.duration_sec = int(preset["duration_sec"] if duration_sec is None else duration_sec)
        self.sample_fps = float(preset["default_fps"] if sample_fps is None else sample_fps)
        self.batch_size = int(batch_size)
        self.yolo_conf = float(yolo_conf)
        self.max_crops = int(max_crops)
        self.tracker_name = tracker_name
        self.tracker_yaml = TRACKTRACK_YAML if tracker_name == "tracktrack" else f"{tracker_name}.yaml"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ffmpeg = shutil.which("ffmpeg")
        self._yolo: Optional[YOLO] = None

    def _fresh_yolo_for_camera(self) -> YOLO:
        """Return YOLO model with cleanly reset TrackTrack state (IDs start at T-0001 per camera)."""
        if self._yolo is None:
            self._yolo = YOLO(YOLO_WEIGHTS)
        elif getattr(self._yolo, "predictor", None) is not None:
            trackers = getattr(self._yolo.predictor, "trackers", None)
            if trackers:
                for trk in trackers:
                    trk.reset()
        return self._yolo

    def camera_checkpoint_path(self, cam_id: str) -> str:
        return os.path.join(self.paths["tracks_dir"], f"{cam_id}.json")

    def camera_boxes_path(self, cam_id: str) -> str:
        return os.path.join(self.paths["tracks_dir"], f"{cam_id}_boxes.json")

    def is_camera_done(self, cam_id: str) -> bool:
        p = self.camera_checkpoint_path(cam_id)
        if not os.path.isfile(p):
            return False
        try:
            d = json.load(open(p, "r", encoding="utf-8"))
            return (
                d.get("status") == "done"
                and int(d.get("start_sec", 0)) == self.start_sec
                and int(d.get("duration_sec", 0)) == self.duration_sec
                and abs(float(d.get("sample_fps", 0)) - self.sample_fps) < 0.05
                and d.get("tracker", "botsort") == self.tracker_name
            )
        except Exception:
            return False

    def extract_camera(
        self,
        cam: Dict,
        stop_event: threading.Event,
        pause_event: threading.Event,
        on_progress: Optional[Callable[[Dict], None]] = None,
        on_preview: Optional[Callable[[bytes, str], None]] = None,
    ) -> Dict:
        """Process one camera video for `[start_sec, start_sec + duration_sec]` @ `sample_fps`."""
        cam_id = cam["cam_id"]
        vid_path = cam["video_path"]
        if not vid_path or not os.path.isfile(vid_path):
            raise FileNotFoundError(f"Video file missing for {cam_id}: {vid_path}")

        video_start_sec = float(cam.get("video_start_sec", 0.0))
        seek_in_video = max(0.0, float(self.start_sec) - video_start_sec)
        expected_frames = int(round(self.duration_sec * self.sample_fps))

        crops_cam_dir = os.path.join(self.paths["crops_dir"], cam_id)
        if os.path.isdir(crops_cam_dir):
            shutil.rmtree(crops_cam_dir, ignore_errors=True)
        os.makedirs(crops_cam_dir, exist_ok=True)

        yolo = self._fresh_yolo_for_camera()
        tracks: Dict[int, _TrackAccumulator] = {}
        frame_boxes_log: Dict[str, List[List]] = {}

        frame_q: "queue.Queue[Optional[Tuple[int, float, np.ndarray]]]" = queue.Queue(maxsize=24)
        decode_err: List[str] = []

        def _producer() -> None:
            try:
                if self.ffmpeg:
                    hw_args = ["-hwaccel", "cuda"] if self.device == "cuda" else ["-threads", "0"]
                    ss_args = ["-ss", f"{seek_in_video:.2f}"] if seek_in_video > 0.05 else []
                    cmd = [
                        self.ffmpeg,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        *hw_args,
                        *ss_args,
                        "-i",
                        vid_path,
                        "-t",
                        str(self.duration_sec),
                        "-vf",
                        f"fps={self.sample_fps},scale={DECODE_W}:{DECODE_H}",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "bgr24",
                        "-",
                    ]
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    frame_bytes = DECODE_W * DECODE_H * 3
                    idx = 0
                    try:
                        while not stop_event.is_set():
                            while pause_event.is_set() and not stop_event.is_set():
                                time.sleep(0.1)
                            raw = proc.stdout.read(frame_bytes)
                            if len(raw) < frame_bytes:
                                break
                            arr = np.frombuffer(raw, dtype=np.uint8).reshape((DECODE_H, DECODE_W, 3)).copy()
                            t_store_sec = float(self.start_sec) + (idx / self.sample_fps)
                            frame_q.put((idx, t_store_sec, arr))
                            idx += 1
                    finally:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                        proc.wait()
                else:
                    cap = cv2.VideoCapture(vid_path)
                    if seek_in_video > 0.05:
                        cap.set(cv2.CAP_PROP_POS_MSEC, seek_in_video * 1000.0)
                    src_fps = cap.get(cv2.CAP_PROP_FPS) or float(cam.get("true_fps", 15))
                    stride = max(1, int(round(src_fps / self.sample_fps)))
                    max_raw = int(round(self.duration_sec * src_fps))
                    idx = 0
                    for r_i in range(max_raw):
                        if stop_event.is_set():
                            break
                        while pause_event.is_set() and not stop_event.is_set():
                            time.sleep(0.1)
                        if r_i % stride == 0:
                            ok, fr = cap.read()
                            if not ok:
                                break
                            fr = cv2.resize(fr, (DECODE_W, DECODE_H), interpolation=cv2.INTER_AREA)
                            t_store_sec = float(self.start_sec) + (r_i / src_fps)
                            frame_q.put((idx, t_store_sec, fr))
                            idx += 1
                        else:
                            if not cap.grab():
                                break
                    cap.release()
            except Exception as exc:
                decode_err.append(str(exc))
            finally:
                frame_q.put(None)

        prod = threading.Thread(target=_producer, daemon=True)
        prod.start()

        t_start = time.perf_counter()
        last_ui_ts = 0.0
        frames_done = 0
        last_frame_boxes: List[Tuple[int, Tuple[int, int, int, int], float]] = []
        last_frame_img: Optional[np.ndarray] = None
        last_t_sec = float(self.start_sec)

        def _consume_batch(batch: List[Tuple[int, float, np.ndarray]]) -> None:
            nonlocal frames_done, last_ui_ts, last_frame_boxes, last_frame_img, last_t_sec
            if not batch:
                return
            imgs = [b[2] for b in batch]
            results = yolo.track(
                imgs,
                persist=True,
                tracker=self.tracker_yaml,
                classes=[0],
                conf=self.yolo_conf,
                iou=0.55,
                imgsz=640,
                device=self.device,
                verbose=False,
            )
            for (_idx, t_sec, img), res in zip(batch, results):
                cur_boxes = []
                compact_boxes = []
                boxes = res.boxes
                if boxes is not None and boxes.id is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.cpu().numpy()
                    tids = boxes.id.int().cpu().tolist()
                    confs = boxes.conf.cpu().tolist()
                    for (fx1, fy1, fx2, fy2), tid, conf in zip(xyxy, tids, confs):
                        x1 = max(0, min(DECODE_W - 1, int(round(float(fx1)))))
                        y1 = max(0, min(DECODE_H - 1, int(round(float(fy1)))))
                        x2 = max(0, min(DECODE_W, int(round(float(fx2)))))
                        y2 = max(0, min(DECODE_H, int(round(float(fy2)))))
                        if (x2 - x1) < 22 or (y2 - y1) < 46:
                            continue
                        acc = tracks.get(tid)
                        if acc is None:
                            acc = _TrackAccumulator(cam_id, tid, t_sec)
                            tracks[tid] = acc
                        acc.update(t_sec, (x1, y1, x2, y2), float(conf), img, max_crops=self.max_crops)
                        cur_boxes.append((tid, (x1, y1, x2, y2), float(conf)))
                        compact_boxes.append([tid, x1, y1, x2, y2, round(float(conf), 2)])
                if compact_boxes:
                    frame_boxes_log[f"{t_sec:.2f}"] = compact_boxes
                frames_done += 1
                last_frame_boxes = cur_boxes
                last_frame_img = img
                last_t_sec = t_sec

            now = time.perf_counter()
            if (now - last_ui_ts) >= 0.45:
                last_ui_ts = now
                elapsed = max(0.05, now - t_start)
                proc_fps = frames_done / elapsed
                pct = min(99.5, 100.0 * frames_done / max(1, expected_frames))
                if on_progress:
                    on_progress(
                        {
                            "cam_id": cam_id,
                            "frames_done": frames_done,
                            "expected_frames": expected_frames,
                            "pct": round(pct, 1),
                            "proc_fps": round(proc_fps, 1),
                            "clock": fmt_store_clock(last_t_sec),
                            "active_tracks": len(tracks),
                            "current_persons": len(last_frame_boxes),
                        }
                    )
                if on_preview and last_frame_img is not None:
                    prev = cv2.resize(last_frame_img, (640, 360), interpolation=cv2.INTER_AREA)
                    sx, sy = 640.0 / DECODE_W, 360.0 / DECODE_H
                    for tid, (x1, y1, x2, y2), conf in last_frame_boxes:
                        px1, py1 = int(x1 * sx), int(y1 * sy)
                        px2, py2 = int(x2 * sx), int(y2 * sy)
                        cv2.rectangle(prev, (px1, py1), (px2, py2), (16, 185, 129), 2, cv2.LINE_AA)
                        lbl = f"T-{tid:03d} {conf:.2f}"
                        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                        cv2.rectangle(prev, (px1, max(0, py1 - th - 5)), (px1 + tw + 6, py1), (15, 23, 42), -1)
                        cv2.putText(prev, lbl, (px1 + 3, max(th, py1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.rectangle(prev, (8, 8), (360, 34), (15, 23, 42), -1)
                    cv2.putText(
                        prev,
                        f"{cam_id.upper()} · {cam['short']} · TrackTrack · {fmt_store_clock(last_t_sec)}",
                        (14, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    ok, buf = cv2.imencode(".jpg", prev, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                    if ok:
                        on_preview(buf.tobytes(), cam_id)

        batch_buf: List[Tuple[int, float, np.ndarray]] = []
        while True:
            item = frame_q.get()
            if item is None:
                break
            batch_buf.append(item)
            if len(batch_buf) >= self.batch_size:
                _consume_batch(batch_buf)
                batch_buf.clear()
        if batch_buf and not stop_event.is_set():
            _consume_batch(batch_buf)
        prod.join(timeout=5.0)

        if stop_event.is_set():
            return {"cam_id": cam_id, "status": "stopped", "frames_done": frames_done}

        finalized = []
        valid_tids = set()
        for tid in sorted(tracks.keys()):
            rec = tracks[tid].finalize_and_save(crops_cam_dir)
            if rec is not None:
                finalized.append(rec)
                valid_tids.add(tid)

        clean_frame_boxes: Dict[str, List[List]] = {}
        for ts_key, blist in frame_boxes_log.items():
            kept_b = [b for b in blist if b[0] in valid_tids]
            if kept_b:
                clean_frame_boxes[ts_key] = kept_b

        boxes_payload = {
            "cam_id": cam_id,
            "tracker": self.tracker_name,
            "start_sec": self.start_sec,
            "duration_sec": self.duration_sec,
            "sample_fps": self.sample_fps,
            "width": DECODE_W,
            "height": DECODE_H,
            "frames": clean_frame_boxes,
        }
        bpath = self.camera_boxes_path(cam_id)
        with open(bpath + ".tmp", "w", encoding="utf-8") as f:
            json.dump(boxes_payload, f, separators=(",", ":"))
        os.replace(bpath + ".tmp", bpath)

        elapsed_total = time.perf_counter() - t_start
        ckpt = {
            "cam_id": cam_id,
            "name": cam["name"],
            "short": cam["short"],
            "floor": cam["floor"],
            "status": "done",
            "tracker": self.tracker_name,
            "start_sec": self.start_sec,
            "duration_sec": self.duration_sec,
            "sample_fps": self.sample_fps,
            "frames_processed": frames_done,
            "elapsed_sec": round(elapsed_total, 2),
            "avg_proc_fps": round(frames_done / max(0.05, elapsed_total), 1),
            "num_raw_tracks": len(tracks),
            "num_tracklets": len(finalized),
            "has_frame_boxes": True,
            "decode_error": decode_err[0] if decode_err else None,
            "tracklets": finalized,
        }
        ckpt_path = self.camera_checkpoint_path(cam_id)
        tmp_path = ckpt_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(ckpt, f, indent=2)
        os.replace(tmp_path, ckpt_path)
        return ckpt


def main() -> None:
    """Standalone resumable CLI for Abdullah, Taha, and Arham to extract their 40-min slice."""
    parser = argparse.ArgumentParser(description="Extract 711 slice (YOLO26l + TrackTrack @ 5 FPS + TransReID-SSL)")
    parser.add_argument("--slice", default="slice_1_abdullah", help="Slice preset (slice_1_abdullah | slice_2_taha | slice_3_arham)")
    parser.add_argument("--videos-dir", default=None, help="Path to folder containing c01..c20 .mp4 files")
    parser.add_argument("--out-dir", default=None, help="Output folder for extracted tracks/crops/embeddings")
    parser.add_argument("--fps", type=float, default=5.0, help="Sampling FPS (default: 5.0)")
    parser.add_argument("--tracker", default="tracktrack", help="Tracker backend (default: tracktrack)")
    parser.add_argument("--start-sec", type=int, default=None, help="Override store-clock start sec")
    parser.add_argument("--duration-sec", type=int, default=None, help="Override duration sec")
    parser.add_argument("--cameras", default=None, help="Optional comma-separated subset e.g. c03,c19")
    parser.add_argument("--run-embeddings", action="store_true", help="Also run TransReID-SSL Stage 2 embeddings after extraction")
    args = parser.parse_args()

    cams = load_camera_catalog(slice_name=args.slice, videos_dir=args.videos_dir)
    if args.cameras:
        wanted = {c.strip().lower() for c in args.cameras.split(",") if c.strip()}
        cams = [c for c in cams if c["cam_id"] in wanted]

    extractor = Store711Extractor(
        slice_name=args.slice,
        start_sec=args.start_sec,
        duration_sec=args.duration_sec,
        sample_fps=args.fps,
        out_dir=args.out_dir,
        tracker_name=args.tracker,
    )
    stop_ev = threading.Event()
    pause_ev = threading.Event()

    def _sigint(_signum, _frame):
        print("\n[Ctrl+C] Pausing cleanly after current batch — completed cameras are saved!")
        stop_ev.set()

    signal.signal(signal.SIGINT, _sigint)

    print(
        f"=== 711 Extractor | slice={args.slice} | tracker={args.tracker} | "
        f"window={fmt_store_clock(extractor.start_sec)}->{fmt_store_clock(extractor.start_sec + extractor.duration_sec)} | "
        f"fps={extractor.sample_fps} | device={extractor.device} ==="
    )
    print(f"Output dir: {extractor.paths['base']}")

    for cam in cams:
        if stop_ev.is_set():
            break
        cid = cam["cam_id"]
        if extractor.is_camera_done(cid):
            print(f"  [SKIP] {cid} ({cam['short']}) already checkpointed.")
            continue
        if not cam.get("video_available"):
            print(f"  [MISS] {cid}: no .mp4 found in videos dir — skipping.")
            continue
        print(f"  [RUN ] {cid} ({cam['short']}) <- {os.path.basename(cam['video_path'])}")

        def _prog(p: Dict):
            print(
                f"\r         {p['cam_id']} {p['pct']:5.1f}% | {p['clock']} | "
                f"{p['proc_fps']:4.1f} FPS | tracks={p['active_tracks']}",
                end="",
                flush=True,
            )

        res = extractor.extract_camera(cam, stop_ev, pause_ev, on_progress=_prog)
        print()
        if res.get("status") == "done":
            print(f"  [DONE] {cid}: {res['num_tracklets']} tracklets in {res['elapsed_sec']}s ({res['avg_proc_fps']} FPS)")
        else:
            print(f"  [STOP] {cid} paused cleanly.")
            break

    if extractor._yolo is not None:
        del extractor._yolo
        extractor._yolo = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.run_embeddings and not stop_ev.is_set():
        from .clusterer import Store711Clusterer

        print("\n=== Stage 2: Extracting TransReID-SSL embeddings ===")
        cl = Store711Clusterer(slice_name=args.slice, model_name="transreid_ssl_vit_base_ics")
        cl.paths = extractor.paths
        cl.run_stage2_embeddings(
            on_progress=lambda p: print(f"\r  TransReID-SSL: {p['done']}/{p['total']} ({p['pct']}%)", end="", flush=True)
        )
        print("\nStage 2 complete! Launch the annotation UI with:")
        print(f"  python -m reid360.store711.run_store711 --slice {args.slice}")


if __name__ == "__main__":
    main()
