"""Stage 1: Fast, Resumable 30-Minute Multi-Camera YOLO26l + BoT-SORT Tracklet Extractor.

Uses overlapped FFmpeg CUDA NVDEC decoding (1280x720 @ 2.0 FPS) + batched GPU
YOLO26l inference (batch=8) + per-camera static-CCTV BoT-SORT tracking.
Writes atomic per-camera JSON checkpoints and top-5 sharp crops per tracklet
under F:\\711_pipeline\\slice_30m\\ so progress is 100% resumable.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml

from .config import (
    DEFAULT_DURATION_SEC,
    DEFAULT_SAMPLE_FPS,
    YOLO_WEIGHTS,
    fmt_store_clock,
    get_slice_paths,
)

DECODE_W = 1280
DECODE_H = 720


def _blur_score(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class _TrackAccumulator:
    """Collects bbox trajectory + top-K sharpest diverse crops for one BoT-SORT track."""

    __slots__ = (
        "cam_id",
        "local_id",
        "first_sec",
        "last_sec",
        "num_frames",
        "conf_sum",
        "centers",
        "areas",
        "best_crops",  # list of (quality, t_sec, box, bgr_copy)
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
        max_crops: int = 5,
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

        # Only compute sharpness & consider keeping crop if reasonable size
        if bw < 28 or bh < 60:
            return
        # Keep temporal diversity: skip if last kept crop was < 1.0s ago unless way higher quality
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return
        sharp = min(800.0, _blur_score(crop))
        aspect = bh / max(float(bw), 1.0)
        aspect_bonus = 1.0 if 1.4 <= aspect <= 3.8 else 0.72
        quality = conf * (area ** 0.35) * (0.45 + 0.55 * (sharp / 300.0)) * aspect_bonus

        if len(self.best_crops) < max_crops:
            if not self.best_crops or (t_sec - self.best_crops[-1][1]) >= 0.9 or quality > self.best_crops[-1][0] * 1.25:
                self.best_crops.append((quality, t_sec, box, crop.copy()))
        else:
            min_idx = min(range(len(self.best_crops)), key=lambda i: self.best_crops[i][0])
            if quality > self.best_crops[min_idx][0] * 1.12:
                self.best_crops[min_idx] = (quality, t_sec, box, crop.copy())

    def finalize_and_save(self, crops_cam_dir: str) -> Optional[Dict]:
        if self.num_frames < 3 or not self.best_crops:
            return None
        os.makedirs(crops_cam_dir, exist_ok=True)
        # Sort saved crops chronologically for clean filmstrip display
        kept = sorted(self.best_crops, key=lambda x: x[1])
        saved_rel_paths = []
        best_q = -1.0
        best_crop_rel = ""
        for idx, (q, _ts, _box, crop_bgr) in enumerate(kept):
            fname = f"{self.cam_id}_T{self.local_id:04d}_{idx}.jpg"
            abs_p = os.path.join(crops_cam_dir, fname)
            # Resize overly huge crops down to max height 384 to save disk & speed Re-ID loading
            ch, cw = crop_bgr.shape[:2]
            if ch > 384:
                sc = 384.0 / ch
                crop_bgr = cv2.resize(crop_bgr, (max(1, int(cw * sc)), 384), interpolation=cv2.INTER_AREA)
            cv2.imwrite(abs_p, crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            rel = f"{self.cam_id}/{fname}"
            saved_rel_paths.append(rel)
            if q > best_q:
                best_q = q
                best_crop_rel = rel

        xs = [p[0] for p in self.centers]
        ys = [p[1] for p in self.centers]
        span_px = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))
        dur = max(0.0, self.last_sec - self.first_sec)

        # Heuristic flag for mannequins / motionless seated cashiers (still kept for human review!)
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
        }


class Store711Extractor:
    """Runs resumable Stage 1 extraction across all 20 cameras with live preview callbacks."""

    def __init__(
        self,
        slice_name: str = "slice_30m",
        duration_sec: int = DEFAULT_DURATION_SEC,
        sample_fps: float = DEFAULT_SAMPLE_FPS,
        batch_size: int = 8,
        yolo_conf: float = 0.36,
    ) -> None:
        self.slice_name = slice_name
        self.paths = get_slice_paths(slice_name)
        self.duration_sec = int(duration_sec)
        self.sample_fps = float(sample_fps)
        self.batch_size = int(batch_size)
        self.yolo_conf = float(yolo_conf)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ffmpeg = shutil.which("ffmpeg")
        self._yolo: Optional[YOLO] = None

        cfg = YAML.load(check_yaml("botsort.yaml"))
        cfg["gmc_method"] = None  # Static ceiling CCTV -> fast & drift-free
        cfg["track_high_thresh"] = 0.32
        cfg["track_low_thresh"] = 0.12
        cfg["new_track_thresh"] = 0.35
        cfg["track_buffer"] = max(8, int(round(self.sample_fps * 6.0)))  # 6s occlusion buffer
        cfg["match_thresh"] = 0.80
        cfg["with_reid"] = False
        self._botsort_cfg = cfg

    def _get_yolo(self) -> YOLO:
        if self._yolo is None:
            self._yolo = YOLO(YOLO_WEIGHTS)
        return self._yolo

    def camera_checkpoint_path(self, cam_id: str) -> str:
        return os.path.join(self.paths["tracks_dir"], f"{cam_id}.json")

    def is_camera_done(self, cam_id: str) -> bool:
        p = self.camera_checkpoint_path(cam_id)
        if not os.path.isfile(p):
            return False
        try:
            d = json.load(open(p, "r", encoding="utf-8"))
            return (
                d.get("status") == "done"
                and int(d.get("duration_sec", 0)) == self.duration_sec
                and abs(float(d.get("sample_fps", 0)) - self.sample_fps) < 0.05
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
        """Process one camera video for `duration_sec` @ `sample_fps` and save checkpoint."""
        cam_id = cam["cam_id"]
        vid_path = cam["video_path"]
        expected_frames = int(round(self.duration_sec * self.sample_fps))
        crops_cam_dir = os.path.join(self.paths["crops_dir"], cam_id)
        if os.path.isdir(crops_cam_dir):
            shutil.rmtree(crops_cam_dir, ignore_errors=True)
        os.makedirs(crops_cam_dir, exist_ok=True)

        yolo = self._get_yolo()
        tracker = BOTSORT(IterableSimpleNamespace(**self._botsort_cfg))
        tracks: Dict[int, _TrackAccumulator] = {}

        frame_q: "queue.Queue[Optional[Tuple[int, float, np.ndarray]]]" = queue.Queue(maxsize=24)
        decode_err: List[str] = []

        def _producer() -> None:
            try:
                if self.ffmpeg:
                    hw_args = ["-hwaccel", "cuda"] if self.device == "cuda" else ["-threads", "0"]
                    cmd = [
                        self.ffmpeg,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        *hw_args,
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
                            t_sec = idx / self.sample_fps
                            frame_q.put((idx, t_sec, arr))
                            idx += 1
                    finally:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                        proc.wait()
                else:
                    # Fallback OpenCV decoder
                    cap = cv2.VideoCapture(vid_path)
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
                            frame_q.put((idx, r_i / src_fps, fr))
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
        last_t_sec = 0.0

        def _consume_batch(batch: List[Tuple[int, float, np.ndarray]]) -> None:
            nonlocal frames_done, last_ui_ts, last_frame_boxes, last_frame_img, last_t_sec
            if not batch:
                return
            imgs = [b[2] for b in batch]
            results = yolo.predict(
                imgs,
                classes=[0],
                conf=self.yolo_conf,
                iou=0.55,
                imgsz=640,
                device=self.device,
                verbose=False,
            )
            for (idx, t_sec, img), res in zip(batch, results):
                boxes_obj = res.boxes.cpu()
                tracked = tracker.update(boxes_obj, img)
                cur_boxes = []
                if tracked is not None and len(tracked) > 0:
                    for row in tracked:
                        x1 = max(0, min(DECODE_W - 1, int(round(float(row[0])))))
                        y1 = max(0, min(DECODE_H - 1, int(round(float(row[1])))))
                        x2 = max(0, min(DECODE_W, int(round(float(row[2])))))
                        y2 = max(0, min(DECODE_H, int(round(float(row[3])))))
                        tid = int(row[4])
                        conf = float(row[5])
                        if (x2 - x1) < 22 or (y2 - y1) < 46:
                            continue
                        acc = tracks.get(tid)
                        if acc is None:
                            acc = _TrackAccumulator(cam_id, tid, t_sec)
                            tracks[tid] = acc
                        acc.update(t_sec, (x1, y1, x2, y2), conf, img)
                        cur_boxes.append((tid, (x1, y1, x2, y2), conf))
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
                    cv2.rectangle(prev, (8, 8), (320, 34), (15, 23, 42), -1)
                    cv2.putText(
                        prev,
                        f"{cam_id.upper()} · {cam['short']} · {fmt_store_clock(last_t_sec)}",
                        (14, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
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

        # Finalize tracklets and save atomic JSON checkpoint
        finalized = []
        for tid in sorted(tracks.keys()):
            rec = tracks[tid].finalize_and_save(crops_cam_dir)
            if rec is not None:
                finalized.append(rec)

        elapsed_total = time.perf_counter() - t_start
        ckpt = {
            "cam_id": cam_id,
            "name": cam["name"],
            "short": cam["short"],
            "floor": cam["floor"],
            "status": "done",
            "duration_sec": self.duration_sec,
            "sample_fps": self.sample_fps,
            "frames_processed": frames_done,
            "elapsed_sec": round(elapsed_total, 2),
            "avg_proc_fps": round(frames_done / max(0.05, elapsed_total), 1),
            "num_raw_tracks": len(tracks),
            "num_tracklets": len(finalized),
            "decode_error": decode_err[0] if decode_err else None,
            "tracklets": finalized,
        }
        ckpt_path = self.camera_checkpoint_path(cam_id)
        tmp_path = ckpt_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(ckpt, f, indent=2)
        os.replace(tmp_path, ckpt_path)
        return ckpt
