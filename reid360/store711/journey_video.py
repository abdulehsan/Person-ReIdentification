"""Render a real-footage Multi-Camera Shopper Journey MP4 with architectural transitions.

Given any Global Identity cluster (e.g. P-0014), cuts the actual 711 Super Store
CCTV segments via hardware-accelerated FFmpeg, inserts crisp 0.85s camera-handoff
transition cards (showing FROM -> TO camera, floor change, and clock timestamp),
overlays a clean BriefCam/Verkada HUD + target PiP crop + timeline bar, and
encodes browser-native H.264 MP4 (`yuv420p +faststart`) under
`F:\\711_pipeline\\slice_30m\\journeys\\` (read-only on `F:\\711_organized\\`).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from .config import fmt_store_clock, get_slice_paths

OUT_W = 1280
OUT_H = 720


def _coalesce_segments(tracklets: List[Dict], merge_gap_sec: float = 6.0) -> List[Dict]:
    """Merge consecutive tracklets in the SAME camera separated by <= merge_gap_sec."""
    if not tracklets:
        return []
    ordered = sorted(tracklets, key=lambda t: (t["start_sec"], t["cam_id"]))
    segs: List[Dict] = []
    for tr in ordered:
        if (
            segs
            and segs[-1]["cam_id"] == tr["cam_id"]
            and (tr["start_sec"] - segs[-1]["end_sec"]) <= merge_gap_sec
        ):
            segs[-1]["end_sec"] = max(segs[-1]["end_sec"], tr["end_sec"])
            segs[-1]["tracklet_ids"].append(tr["tracklet_id"])
            if not segs[-1]["crop"] and tr.get("best_crop"):
                segs[-1]["crop"] = tr["best_crop"]
        else:
            segs.append(
                {
                    "cam_id": tr["cam_id"],
                    "cam_short": tr.get("cam_short", tr["cam_id"]),
                    "floor": int(tr.get("floor", 0)),
                    "start_sec": float(tr["start_sec"]),
                    "end_sec": float(tr["end_sec"]),
                    "crop": tr.get("best_crop", ""),
                    "tracklet_ids": [tr["tracklet_id"]],
                }
            )
    return segs


def _load_crop_thumb(crops_dir: str, rel_path: str, max_h: int = 156, max_w: int = 112) -> Optional[np.ndarray]:
    if not rel_path:
        return None
    p = os.path.join(crops_dir, rel_path.replace("/", os.sep))
    if not os.path.isfile(p):
        return None
    im = cv2.imread(p)
    if im is None or im.size == 0:
        return None
    h, w = im.shape[:2]
    sc = min(max_h / float(h), max_w / float(w))
    return cv2.resize(im, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)


def _draw_transition_card(
    cluster_id: str,
    step_idx: int,
    total_steps: int,
    prev_seg: Optional[Dict],
    cur_seg: Dict,
    cover_thumb: Optional[np.ndarray],
) -> np.ndarray:
    """Clean Midnight-Navy architectural transition slate between cameras."""
    card = np.full((OUT_H, OUT_W, 3), (32, 20, 12), dtype=np.uint8)  # Deep navy BGR
    # Subtle architectural grid
    for gx in range(0, OUT_W, 40):
        cv2.line(card, (gx, 0), (gx, OUT_H), (44, 30, 19), 1)
    for gy in range(0, OUT_H, 40):
        cv2.line(card, (0, gy), (OUT_W, gy), (44, 30, 19), 1)

    # Top accent bar
    cv2.rectangle(card, (0, 0), (OUT_W, 6), (235, 99, 37), -1)

    # Center card frame
    cv2.rectangle(card, (130, 140), (1150, 580), (42, 28, 18), -1)
    cv2.rectangle(card, (130, 140), (1150, 580), (96, 70, 50), 2)

    is_floor_change = prev_seg is not None and prev_seg["floor"] != cur_seg["floor"]
    badge_txt = (
        "STAIRCASE FLOOR TRANSITION (GF <-> F1)"
        if is_floor_change
        else ("JOURNEY START · INITIAL LOCK" if prev_seg is None else "CROSS-CAMERA RE-ID HANDOFF")
    )
    badge_col = (245, 158, 11) if is_floor_change else ((16, 185, 129) if prev_seg else (235, 99, 37))
    cv2.rectangle(card, (170, 175), (640, 212), badge_col, -1)
    cv2.putText(card, badge_txt, (186, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(
        card,
        f"IDENTITY {cluster_id}   |   HOP {step_idx + 1} OF {total_steps}",
        (170, 258),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (226, 232, 240),
        2,
        cv2.LINE_AA,
    )

    cur_fl = "FIRST FLOOR" if cur_seg["floor"] == 1 else "GROUND FLOOR"
    if prev_seg is None:
        title_line = f"ENTERED {cur_seg['cam_id'].upper()} · {cur_seg['cam_short']}"
        sub_line = f"{cur_fl}   |   TIME: {fmt_store_clock(cur_seg['start_sec'])} -> {fmt_store_clock(cur_seg['end_sec'])}"
    else:
        prev_fl = "F1" if prev_seg["floor"] == 1 else "GF"
        cur_fl_s = "F1" if cur_seg["floor"] == 1 else "GF"
        gap = max(0.0, cur_seg["start_sec"] - prev_seg["end_sec"])
        title_line = f"{prev_seg['cam_id'].upper()} ({prev_fl})   --->   {cur_seg['cam_id'].upper()} ({cur_fl_s})"
        sub_line = (
            f"NEXT: {cur_seg['cam_short']} ({cur_fl})   |   "
            f"AT {fmt_store_clock(cur_seg['start_sec'])}   |   GAP: {gap:.1f}s"
        )

    cv2.putText(card, title_line, (170, 340), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(card, sub_line, (170, 392), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (248, 189, 56), 2, cv2.LINE_AA)

    # Progress bar inside card
    bx1, by1, bx2, by2 = 170, 480, 930, 494
    cv2.rectangle(card, (bx1, by1), (bx2, by2), (70, 52, 38), -1)
    fill_x = bx1 + int((bx2 - bx1) * ((step_idx + 1) / max(1, total_steps)))
    cv2.rectangle(card, (bx1, by1), (fill_x, by2), (235, 99, 37), -1)
    cv2.putText(
        card,
        "711 SUPER STORE · ReID-360 REAL CCTV JOURNEY RECONSTRUCTION",
        (170, 535),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )

    if cover_thumb is not None:
        th, tw = cover_thumb.shape[:2]
        tx = 1110 - tw
        ty = 200
        cv2.rectangle(card, (tx - 6, ty - 6), (tx + tw + 6, ty + th + 32), (255, 255, 255), -1)
        card[ty : ty + th, tx : tx + tw] = cover_thumb
        cv2.putText(card, cluster_id, (tx + 6, ty + th + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 23, 42), 2, cv2.LINE_AA)

    return card


def _overlay_live_hud(
    frame: np.ndarray,
    cluster_id: str,
    seg_idx: int,
    total_segs: int,
    seg: Dict,
    cur_sec: float,
    all_segs: List[Dict],
    pip_crop: Optional[np.ndarray],
) -> np.ndarray:
    """Overlay crisp top telemetry bar, PiP target crop, and bottom camera timeline."""
    # Top translucent dark header bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (OUT_W, 54), (15, 23, 42), -1)
    cv2.rectangle(overlay, (0, OUT_H - 46), (OUT_W, OUT_H), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    # Top-left identity pill
    cv2.rectangle(frame, (14, 11), (140, 42), (235, 99, 37), -1)
    cv2.putText(frame, cluster_id, (26, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

    fl_tag = "FIRST FLOOR" if seg["floor"] == 1 else "GROUND FLOOR"
    cam_txt = f"{seg['cam_id'].upper()} · {seg['cam_short']}  ({fl_tag})"
    cv2.putText(frame, cam_txt, (158, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

    # Top-right live ticking store clock + hop counter
    clock_txt = f"14/11/2026  {fmt_store_clock(cur_sec)}   |   HOP {seg_idx + 1}/{total_segs}"
    (tw, _), _ = cv2.getTextSize(clock_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.64, 2)
    cv2.putText(frame, clock_txt, (OUT_W - tw - 18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (134, 239, 172), 2, cv2.LINE_AA)

    # Bottom camera hop breadcrumb strip
    x_cur = 16
    start_show = max(0, seg_idx - 5)
    end_show = min(total_segs, start_show + 11)
    for idx in range(start_show, end_show):
        s_i = all_segs[idx]
        lbl = f"{idx + 1}:{s_i['cam_id'].upper()}"
        is_now = idx == seg_idx
        is_past = idx < seg_idx
        bg = (235, 99, 37) if is_now else ((16, 185, 129) if is_past else (51, 65, 85))
        (lw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        bw = lw + 14
        if x_cur + bw > OUT_W - 140:
            break
        cv2.rectangle(frame, (x_cur, OUT_H - 35), (x_cur + bw, OUT_H - 11), bg, -1)
        cv2.putText(frame, lbl, (x_cur + 7, OUT_H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        x_cur += bw + 6
        if idx < end_show - 1:
            cv2.putText(frame, ">", (x_cur - 3, OUT_H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1, cv2.LINE_AA)
            x_cur += 10

    # Bottom-right PiP Target Reference Crop
    if pip_crop is not None:
        ph, pw = pip_crop.shape[:2]
        px = OUT_W - pw - 16
        py = OUT_H - ph - 60
        cv2.rectangle(frame, (px - 4, py - 24), (px + pw + 4, py + ph + 4), (15, 23, 42), -1)
        cv2.rectangle(frame, (px - 4, py - 24), (px + pw + 4, py + ph + 4), (235, 99, 37), 2)
        cv2.putText(frame, "TARGET CROP", (px + 2, py - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        frame[py : py + ph, px : px + pw] = pip_crop

    return frame


def render_journey_video(
    cluster: Dict,
    cameras_meta: List[Dict],
    slice_name: str = "slice_30m",
    max_seg_sec: float = 6.0,
    out_fps: int = 10,
) -> Dict:
    """Stitch real 711 CCTV video clips for `cluster` into a browser-playable H.264 MP4."""
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg is required to render journey videos.")

    paths = get_slice_paths(slice_name)
    journeys_dir = os.path.join(paths["base"], "journeys")
    os.makedirs(journeys_dir, exist_ok=True)

    cam_by_id = {c["cam_id"]: c for c in cameras_meta}
    segs = _coalesce_segments(cluster.get("tracklets", []), merge_gap_sec=6.0)
    if not segs:
        raise ValueError("Cluster has no tracklets to render.")

    # Cap total segments to 22 so even huge staff clusters render swiftly (< 15s)
    segs = segs[:22]
    cid = cluster["cluster_id"]
    ts_tag = int(time.time())
    fname = f"journey_{cid}_{ts_tag}.mp4"
    out_path = os.path.join(journeys_dir, fname)

    cover_thumb = _load_crop_thumb(paths["crops_dir"], cluster.get("cover_crop", ""), max_h=220, max_w=155)

    # Start H.264 browser-native encoder pipe
    enc_cmd = [
        ff, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{OUT_W}x{OUT_H}",
        "-r", str(out_fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        out_path,
    ]
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = time.perf_counter()
    frames_written = 0
    slate_frames = max(6, int(round(out_fps * 0.85)))
    frame_bytes = OUT_W * OUT_H * 3

    try:
        for idx, seg in enumerate(segs):
            prev_seg = segs[idx - 1] if idx > 0 else None
            # 1. Write crisp 0.85s camera transition card
            slate = _draw_transition_card(cid, idx, len(segs), prev_seg, seg, cover_thumb)
            slate_bytes = slate.tobytes()
            for _ in range(slate_frames):
                enc.stdin.write(slate_bytes)
                frames_written += 1

            # 2. Decode real CCTV footage for this segment (add 0.8s context padding!)
            cam_info = cam_by_id.get(seg["cam_id"])
            if not cam_info or not os.path.isfile(cam_info["video_path"]):
                continue
            clip_start = max(0.0, seg["start_sec"] - 0.5)
            raw_dur = max(2.0, (seg["end_sec"] - seg["start_sec"]) + 1.0)
            clip_dur = raw_dur if max_seg_sec <= 0 else min(raw_dur, float(max_seg_sec))

            pip_crop = _load_crop_thumb(paths["crops_dir"], seg.get("crop") or cluster.get("cover_crop", ""), max_h=148, max_w=104)

            dec_cmd = [
                ff, "-hide_banner", "-loglevel", "error",
                "-ss", f"{clip_start:.2f}",
                "-i", cam_info["video_path"],
                "-t", f"{clip_dur:.2f}",
                "-vf", f"fps={out_fps},scale={OUT_W}:{OUT_H}",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
            ]
            dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            f_i = 0
            try:
                while True:
                    raw = dec.stdout.read(frame_bytes)
                    if len(raw) < frame_bytes:
                        break
                    fr = np.frombuffer(raw, dtype=np.uint8).reshape((OUT_H, OUT_W, 3)).copy()
                    cur_sec = clip_start + (f_i / float(out_fps))
                    _overlay_live_hud(fr, cid, idx, len(segs), seg, cur_sec, segs, pip_crop)
                    enc.stdin.write(fr.tobytes())
                    frames_written += 1
                    f_i += 1
            finally:
                dec.wait()
    finally:
        if enc.stdin:
            enc.stdin.close()
        err = enc.stderr.read().decode("utf-8", errors="ignore").strip() if enc.stderr else ""
        rc = enc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed (rc={rc}): {err}")

    elapsed = time.perf_counter() - t0
    return {
        "cluster_id": cid,
        "filename": fname,
        "video_url": f"/api/journey/video/{fname}",
        "segments": len(segs),
        "frames": frames_written,
        "duration_sec": round(frames_written / float(out_fps), 1),
        "render_sec": round(elapsed, 1),
    }
