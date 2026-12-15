"""Broadcast-grade Multi-Camera Shopper Journey Video with Live 2-Floor Rev 4.0 Topology Panel.

Output layout (1440 x 810, 16:9 HD H.264 browser-native MP4):
  - Top Header Bar (1440 x 52): ReID-360 branding, Identity badge, Active Camera & Zone,
    Live ticking store clock (14/11/2026 HH:MM:SS), and Hop counter.
  - Left Video Pane (940 x 704): Real 711 CCTV footage + crisp transition cards between
    camera handoffs (keeping the right-hand 2-floor topology panel LIVE throughout!).
  - Right Live Topology Panel (500 x 704):
      * Target portrait crop + live status + explicit "NEXT POSSIBLE CAMERAS (1-Hop)" chips
      * Ground Floor & First Floor Rev 4.0 CAD Blueprints rendered cleanly with PIL:
          - Pulsing RED current camera + live directional FOV cone
          - AMBER glowing 1-Hop Next Possible Neighbor cameras + dashed candidate edges
          - EMERALD visited breadcrumb trail across the store
          - Active Floor highlight badge (GROUND FLOOR vs FIRST FLOOR)
  - Bottom Timeline Bar (1440 x 54): Chronological hop breadcrumb strip & journey progress bar.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import time
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import fmt_store_clock, get_slice_paths, load_topology_v4

OUT_W = 1440
OUT_H = 810
HDR_H = 52
FTR_H = 54
MAIN_H = OUT_H - HDR_H - FTR_H  # 704
VID_W = 940
PANEL_W = OUT_W - VID_W  # 500


def _load_font(size: int = 14, bold: bool = False, mono: bool = False):
    if mono:
        cands = [r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf"]
    elif bold:
        cands = [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
    else:
        cands = [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    for p in cands:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


F_XL = _load_font(26, bold=True)
F_LG = _load_font(18, bold=True)
F_MD = _load_font(14, bold=True)
F_SM = _load_font(12, bold=True)
F_SM_R = _load_font(12, bold=False)
F_XS = _load_font(10, bold=True)
F_MONO = _load_font(15, bold=True, mono=True)
F_MONO_SM = _load_font(12, bold=True, mono=True)


def _coalesce_segments(tracklets: List[Dict], merge_gap_sec: float = 6.0) -> List[Dict]:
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


def _load_crop_pil(crops_dir: str, rel_path: str, box_w: int, box_h: int) -> Optional[Image.Image]:
    if not rel_path:
        return None
    p = os.path.join(crops_dir, rel_path.replace("/", os.sep))
    if not os.path.isfile(p):
        return None
    try:
        with Image.open(p) as im:
            im = im.convert("RGB")
            w, h = im.size
            sc = min(box_w / float(w), box_h / float(h))
            return im.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.Resampling.LANCZOS)
    except Exception:
        return None


def _draw_dashed_pil(draw: ImageDraw.ImageDraw, p1: Tuple[int, int], p2: Tuple[int, int], fill, width: int = 2, dash: int = 7) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1:
        return
    steps = max(1, int(dist / (dash * 1.75)))
    for i in range(steps):
        t0 = (i * dash * 1.75) / dist
        t1 = min(1.0, (i * dash * 1.75 + dash) / dist)
        draw.line([(x1 + (x2 - x1) * t0, y1 + (y2 - y1) * t0), (x1 + (x2 - x1) * t1, y1 + (y2 - y1) * t1)], fill=fill, width=width)


def _render_topology_panel_bgr(
    topo: Dict,
    cluster_id: str,
    cur_seg: Dict,
    next_actual_seg: Optional[Dict],
    visited_cams: List[str],
    target_crop_pil: Optional[Image.Image],
    pulse_phase: float = 0.5,
) -> np.ndarray:
    """Render the crisp 500 x 704 Right-Hand Live 2-Floor Rev 4.0 Topology Panel (BGR)."""
    img = Image.new("RGBA", (PANEL_W, MAIN_H), (248, 250, 252, 255))
    ov = Image.new("RGBA", (PANEL_W, MAIN_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    od = ImageDraw.Draw(ov)

    cam_by_id = {c["id"]: c for c in topo.get("cameras", [])}
    adj = topo.get("adjacency", {})
    cur_id = cur_seg["cam_id"]
    cur_cam = cam_by_id.get(cur_id, {})
    cur_floor = int(cur_seg["floor"])
    neighbors = adj.get(cur_id, [])
    nbr_set = set(neighbors)
    visited_set = set(visited_cams)
    next_actual_id = next_actual_seg["cam_id"] if next_actual_seg else None

    # Left vertical separator hairline
    d.line([(0, 0), (0, MAIN_H)], fill=(203, 213, 225, 255), width=2)

    # ---------- 1. TOP TARGET PROFILE + NEXT POSSIBLE CAMERAS CARD (y: 10..158) ----------
    d.rounded_rectangle([12, 10, PANEL_W - 12, 160], radius=10, fill=(255, 255, 255, 255), outline=(203, 213, 225, 255), width=2)
    # Portrait frame
    px0, py0, pw, ph = 22, 20, 74, 100
    d.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=6, fill=(15, 23, 42, 255), outline=(220, 38, 38, 255), width=2)
    if target_crop_pil is not None:
        cw, ch = target_crop_pil.size
        img.paste(target_crop_pil, (px0 + (pw - cw) // 2, py0 + (ph - ch) // 2))
    d.text((px0 + 10, py0 + ph + 5), cluster_id, fill=(15, 23, 42, 255), font=F_SM)

    # Current location text
    tx = 108
    d.rounded_rectangle([tx, 20, tx + 114, 40], radius=4, fill=(220, 38, 38, 255))
    d.text((tx + 8, 23), "● CURRENT CAM", fill=(255, 255, 255, 255), font=F_XS)
    fl_pill_bg = (37, 99, 235, 255) if cur_floor == 1 else (15, 23, 42, 255)
    d.rounded_rectangle([tx + 120, 20, tx + 216, 40], radius=4, fill=fl_pill_bg)
    d.text((tx + 128, 23), "FIRST FLOOR" if cur_floor == 1 else "GROUND FLOOR", fill=(255, 255, 255, 255), font=F_XS)

    d.text((tx, 46), f"{cur_id.upper()} · {cur_seg['cam_short']}", fill=(15, 23, 42, 255), font=F_LG)
    d.text((tx, 70), "NEXT POSSIBLE CAMERAS (1-HOP TOPOLOGY):", fill=(100, 116, 139, 255), font=F_XS)

    # Neighbor pills (Next Possible!)
    nx, ny = tx, 88
    for nb in neighbors[:6]:
        nb_raw = cam_by_id.get(nb, {}).get("short", nb)
        nb_clean = nb_raw.replace("Front Cross-Walkway", "Walkway").replace("Behind Stairs Lobby", "Lobby").replace("Staircase & PetCare", "Stairs").replace("Express Counter", "Express").replace("Drinks & Frozen", "Drinks").replace("Dolphin Bakery", "Bakery").replace("Cosmetics Island", "Cosmetics").replace("Cosmetics & Tiger", "Cosmetics").replace("Toys & Jewelry", "Toys").replace("Garments Floor", "Garments").replace("Counters 1 & 2", "Counters")
        is_stairs = (cur_id == "c18" and nb == "c02") or (cur_id == "c02" and nb == "c18")
        is_next_hit = (nb == next_actual_id)
        lbl = f"{nb.upper()} {nb_clean[:10]}" + (" ↕" if is_stairs else "")
        bw = max(84, len(lbl) * 6 + 14)
        if nx + bw > PANEL_W - 20:
            nx = tx
            ny += 25
        if ny > 136:
            break
        fill_c = (217, 119, 6, 255) if is_next_hit else ((2, 132, 199, 255) if is_stairs else (254, 243, 199, 255))
        txt_c = (255, 255, 255, 255) if (is_next_hit or is_stairs) else (146, 64, 14, 255)
        out_c = (180, 83, 9, 255) if is_next_hit else (245, 158, 11, 255)
        d.rounded_rectangle([nx, ny, nx + bw, ny + 21], radius=4, fill=fill_c, outline=out_c, width=1)
        d.text((nx + 7, ny + 4), lbl, fill=txt_c, font=F_XS)
        nx += bw + 6

    # ---------- HELPER TO DRAW EACH FLOOR MINI-BLUEPRINT ----------
    def draw_floor_map(box: Tuple[int, int, int, int], floor_num: int, title: str) -> None:
        x0, y0, x1, y1 = box
        is_active_fl = (cur_floor == floor_num)
        border_c = (37, 99, 235, 255) if is_active_fl else (203, 213, 225, 255)
        d.rounded_rectangle(box, radius=8, fill=(255, 255, 255, 255), outline=border_c, width=3 if is_active_fl else 1)
        hdr_bg = (15, 23, 42, 255) if is_active_fl else (71, 85, 105, 255)
        d.rounded_rectangle([x0, y0, x1, y0 + 26], radius=6, fill=hdr_bg)
        d.rectangle([x0, y0 + 18, x1, y0 + 26], fill=hdr_bg)
        d.text((x0 + 10, y0 + 6), title, fill=(255, 255, 255, 255), font=F_SM)
        if is_active_fl:
            d.rounded_rectangle([x1 - 96, y0 + 4, x1 - 8, y0 + 22], radius=4, fill=(220, 38, 38, 255))
            d.text((x1 - 89, y0 + 7), "ACTIVE FLOOR", fill=(255, 255, 255, 255), font=F_XS)

        # Map 1080x660 topology coordinates cleanly into inner box
        ix0, iy0 = x0 + 8, y0 + 30
        iw, ih = (x1 - x0) - 16, (y1 - y0) - 36
        sx = iw / 1080.0
        sy = ih / 660.0

        def pt(x: float, y: float) -> Tuple[int, int]:
            return (int(round(ix0 + x * sx)), int(round(iy0 + y * sy)))

        # Architectural walls & fixtures (Rev 5.0 — East c17 walkway, Back-Right c08, 3 horizontal aisles!)
        if floor_num == 0:
            d.rectangle([*pt(65, 60), *pt(1015, 434)], fill=(248, 250, 252, 255), outline=(51, 65, 85, 255), width=2)
            d.rectangle([*pt(65, 434), *pt(1015, 610)], fill=(247, 239, 229, 255), outline=(51, 65, 85, 255), width=2)
            for sy1, sy2 in [(68, 98), (170, 208), (280, 316), (388, 418)]:
                d.rectangle([*pt(130, sy1), *pt(650, sy2)], fill=(226, 232, 240, 255), outline=(148, 163, 184, 255), width=1)
            # Back-Right Drinks bay beside c08
            d.rectangle([*pt(895, 68), *pt(1005, 165)], fill=(224, 242, 254, 255), outline=(2, 132, 199, 255), width=1)
            d.text(pt(905, 102), "DRINKS", fill=(3, 105, 161, 255), font=F_XS)
            # Shared pillar (c17/c18) & stairs right
            d.rectangle([*pt(788, 420), *pt(814, 444)], fill=(30, 41, 59, 255))
            d.rectangle([*pt(845, 442), *pt(955, 520)], fill=(219, 234, 254, 255), outline=(2, 132, 199, 255), width=1)
            d.text(pt(856, 470), "STAIRS", fill=(3, 105, 161, 255), font=F_XS)
            d.text(pt(545, 616), "▲ ENTRANCE", fill=(180, 83, 9, 255), font=F_XS)
        else:
            d.rectangle([*pt(80, 110), *pt(1000, 565)], fill=(248, 250, 255, 255), outline=(51, 65, 85, 255), width=2)
            d.rectangle([*pt(865, 240), *pt(970, 385)], fill=(219, 234, 254, 255), outline=(2, 132, 199, 255), width=1)
            d.text(pt(872, 300), "STAIRS", fill=(3, 105, 161, 255), font=F_XS)

        # Draw FOV cone for CURRENT camera (and faint cones for next possible neighbors!)
        for c in topo.get("cameras", []):
            if c["floor"] != floor_num:
                continue
            cid_i = c["id"]
            if cid_i != cur_id and cid_i not in nbr_set:
                continue
            cx, cy = pt(c["x"], c["y"])
            r_px = c["radius"] * min(sx, sy) * (1.08 if cid_i == cur_id else 0.72)
            half = c["fov_deg"] / 2.0
            pts = [(cx, cy)]
            for k in range(17):
                ang = math.radians(c["yaw_deg"] - half + (c["fov_deg"] * k / 16.0))
                pts.append((int(round(cx + r_px * math.cos(ang))), int(round(cy + r_px * math.sin(ang)))))
            if cid_i == cur_id:
                od.polygon(pts, fill=(220, 38, 38, 82), outline=(220, 38, 38, 210))
            else:
                od.polygon(pts, fill=(245, 158, 11, 46), outline=(217, 119, 6, 155))

        # Base topology edges
        for e in topo.get("edges", []):
            cu, cv = cam_by_id.get(e["u"]), cam_by_id.get(e["v"])
            if not cu or not cv or cu["floor"] != floor_num or cv["floor"] != floor_num:
                continue
            p1, p2 = pt(cu["x"], cu["y"]), pt(cv["x"], cv["y"])
            touches_cur = (e["u"] == cur_id or e["v"] == cur_id)
            if touches_cur:
                _draw_dashed_pil(d, p1, p2, fill=(217, 119, 6, 255), width=3, dash=6)
            else:
                d.line([p1, p2], fill=(203, 213, 225, 255), width=1)

        # Emerald visited breadcrumb path on this floor
        for i in range(len(visited_cams) - 1):
            cu, cv = cam_by_id.get(visited_cams[i]), cam_by_id.get(visited_cams[i + 1])
            if cu and cv and cu["floor"] == floor_num and cv["floor"] == floor_num:
                d.line([pt(cu["x"], cu["y"]), pt(cv["x"], cv["y"])], fill=(5, 150, 105, 255), width=3)

        # Camera nodes
        for c in topo.get("cameras", []):
            if c["floor"] != floor_num:
                continue
            cid_i = c["id"]
            cx, cy = pt(c["x"], c["y"])
            is_cur = cid_i == cur_id
            is_nbr = cid_i in nbr_set
            is_vis = cid_i in visited_set

            if is_cur:
                pulse_r = int(round(17 + 7 * pulse_phase))
                od.ellipse([cx - pulse_r, cy - pulse_r, cx + pulse_r, cy + pulse_r], fill=(220, 38, 38, int(95 * (1.15 - pulse_phase * 0.5))), outline=(220, 38, 38, 220), width=2)
                d.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=(220, 38, 38, 255), outline=(255, 255, 255, 255), width=2)
                d.text((cx - 9, cy - 6), cid_i, fill=(255, 255, 255, 255), font=F_XS)
            elif is_nbr:
                d.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=(245, 158, 11, 255), outline=(255, 255, 255, 255), width=2)
                d.text((cx - 9, cy - 6), cid_i, fill=(255, 255, 255, 255), font=F_XS)
            elif is_vis:
                d.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=(16, 185, 129, 255), outline=(255, 255, 255, 255), width=2)
                d.text((cx - 9, cy - 6), cid_i, fill=(255, 255, 255, 255), font=F_XS)
            else:
                d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=(255, 255, 255, 255), outline=(148, 163, 184, 255), width=2)
                d.text((cx - 8, cy - 6), cid_i, fill=(71, 85, 105, 255), font=F_XS)

    # ---------- 2. GROUND FLOOR MAP (y: 170..452) ----------
    draw_floor_map((12, 170, PANEL_W - 12, 456), 0, "GROUND FLOOR · 15 Cameras")

    # ---------- 3. FIRST FLOOR MAP (y: 466..670) ----------
    draw_floor_map((12, 466, PANEL_W - 12, 668), 1, "FIRST FLOOR · 5 Cameras (Up c18→c02)")

    # ---------- 4. LEGEND STRIP (y: 674..698) ----------
    lx = 16
    for col, txt in [
        ((220, 38, 38, 255), "Current Cam"),
        ((245, 158, 11, 255), "Next Possible (1-Hop)"),
        ((16, 185, 129, 255), "Visited Trail"),
    ]:
        d.ellipse([lx, 679, lx + 11, 690], fill=col)
        d.text((lx + 15, 678), txt, fill=(51, 65, 85, 255), font=F_XS)
        lx += len(txt) * 6 + 34

    comp = Image.alpha_composite(img, ov).convert("RGB")
    return cv2.cvtColor(np.array(comp), cv2.COLOR_RGB2BGR)


def _render_header_bgr(cluster_id: str, seg: Dict, cur_sec: float, seg_idx: int, total_segs: int) -> np.ndarray:
    im = Image.new("RGB", (OUT_W, HDR_H), (15, 23, 42))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 6, HDR_H], fill=(37, 99, 235))
    d.text((18, 14), "ReID-360", fill=(255, 255, 255), font=F_LG)
    d.text((108, 18), "· 711 SUPER STORE", fill=(148, 163, 184), font=F_MD)

    d.rounded_rectangle([268, 10, 358, 42], radius=6, fill=(220, 38, 38))
    d.text((284, 17), cluster_id, fill=(255, 255, 255), font=F_MD)

    fl = "FIRST FLOOR" if seg["floor"] == 1 else "GROUND FLOOR"
    d.text((374, 16), f"{seg['cam_id'].upper()} · {seg['cam_short']}  ({fl})", fill=(241, 245, 249), font=F_LG)

    clk = f"14/11/2026   {fmt_store_clock(cur_sec)}   |   HOP {seg_idx + 1} / {total_segs}"
    d.text((OUT_W - 360, 17), clk, fill=(134, 239, 172), font=F_MONO)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _render_footer_bgr(all_segs: List[Dict], seg_idx: int, seg_frac: float) -> np.ndarray:
    im = Image.new("RGB", (OUT_W, FTR_H), (15, 23, 42))
    d = ImageDraw.Draw(im)
    total = max(1, len(all_segs))
    # Overall thin journey progress bar along top edge of footer
    prog = min(1.0, (seg_idx + seg_frac) / float(total))
    d.rectangle([0, 0, OUT_W, 4], fill=(30, 41, 59))
    d.rectangle([0, 0, int(OUT_W * prog), 4], fill=(37, 99, 235))

    x_cur = 18
    start_show = max(0, seg_idx - 5)
    end_show = min(len(all_segs), start_show + 14)
    for idx in range(start_show, end_show):
        s_i = all_segs[idx]
        fl_s = "F1" if s_i["floor"] == 1 else "GF"
        lbl = f"{idx + 1}. {s_i['cam_id'].upper()} ({fl_s})"
        is_now = idx == seg_idx
        is_past = idx < seg_idx
        bg = (220, 38, 38) if is_now else ((5, 150, 105) if is_past else (30, 41, 59))
        bw = len(lbl) * 7 + 16
        if x_cur + bw > OUT_W - 24:
            break
        d.rounded_rectangle([x_cur, 15, x_cur + bw, 41], radius=5, fill=bg)
        d.text((x_cur + 8, 21), lbl, fill=(255, 255, 255), font=F_SM)
        x_cur += bw + 6
        if idx < end_show - 1:
            d.text((x_cur - 2, 20), "→", fill=(148, 163, 184), font=F_SM)
            x_cur += 14
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _render_left_transition_bgr(
    cluster_id: str,
    step_idx: int,
    total_steps: int,
    prev_seg: Optional[Dict],
    cur_seg: Dict,
    cover_pil: Optional[Image.Image],
) -> np.ndarray:
    """Clean architectural handoff card filling ONLY the left 940 x 704 video pane."""
    im = Image.new("RGB", (VID_W, MAIN_H), (15, 23, 42))
    d = ImageDraw.Draw(im)
    for gx in range(0, VID_W, 36):
        d.line([(gx, 0), (gx, MAIN_H)], fill=(24, 34, 54), width=1)
    for gy in range(0, MAIN_H, 36):
        d.line([(0, gy), (VID_W, gy)], fill=(24, 34, 54), width=1)

    d.rounded_rectangle([66, 145, VID_W - 66, MAIN_H - 145], radius=14, fill=(22, 33, 54), outline=(59, 130, 246), width=2)

    is_floor = prev_seg is not None and prev_seg["floor"] != cur_seg["floor"]
    b_txt = (
        "STAIRCASE FLOOR TRANSITION (GF ↔ F1)"
        if is_floor
        else ("JOURNEY START · INITIAL LOCK" if prev_seg is None else "CROSS-CAMERA RE-ID HANDOFF")
    )
    b_col = (217, 119, 6) if is_floor else ((5, 150, 105) if prev_seg else (37, 99, 235))
    d.rounded_rectangle([104, 182, 470, 214], radius=6, fill=b_col)
    d.text((118, 190), b_txt, fill=(255, 255, 255), font=F_MD)

    d.text((104, 234), f"IDENTITY {cluster_id}  ·  HOP {step_idx + 1} OF {total_steps}", fill=(148, 163, 184), font=F_MD)

    cur_fl = "FIRST FLOOR" if cur_seg["floor"] == 1 else "GROUND FLOOR"
    if prev_seg is None:
        main_line = f"ENTERED {cur_seg['cam_id'].upper()} · {cur_seg['cam_short']}"
        sub_line = f"{cur_fl}   ·   TIME {fmt_store_clock(cur_seg['start_sec'])} → {fmt_store_clock(cur_seg['end_sec'])}"
    else:
        p_fl = "F1" if prev_seg["floor"] == 1 else "GF"
        c_fl = "F1" if cur_seg["floor"] == 1 else "GF"
        gap = max(0.0, cur_seg["start_sec"] - prev_seg["end_sec"])
        main_line = f"{prev_seg['cam_id'].upper()} ({p_fl})   ───▶   {cur_seg['cam_id'].upper()} ({c_fl})"
        sub_line = f"NEXT: {cur_seg['cam_short']} ({cur_fl})   ·   AT {fmt_store_clock(cur_seg['start_sec'])}   ·   GAP {gap:.1f}s"

    d.text((104, 290), main_line, fill=(255, 255, 255), font=F_XL)
    d.text((104, 336), sub_line, fill=(96, 165, 250), font=F_MD)
    d.text((104, 488), "Watch the live 2-Floor Rev 5.0 Topology Radar on the right →", fill=(148, 163, 184), font=F_SM_R)

    if cover_pil is not None:
        cw, ch = cover_pil.size
        cx = VID_W - 104 - cw
        cy = 210
        d.rounded_rectangle([cx - 6, cy - 6, cx + cw + 6, cy + ch + 30], radius=8, fill=(255, 255, 255))
        im.paste(cover_pil, (cx, cy))
        d.text((cx + 8, cy + ch + 6), cluster_id, fill=(15, 23, 42), font=F_MD)

    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def render_journey_video(
    cluster: Dict,
    cameras_meta: List[Dict],
    slice_name: str = "slice_30m",
    max_seg_sec: float = 8.0,
    out_fps: int = 10,
    out_dir: Optional[str] = None,
) -> Dict:
    """Render 1440x810 split-screen real-CCTV + Live 2-Floor Rev 5.0 Topology MP4."""
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg is required to render journey videos.")

    paths = get_slice_paths(slice_name, out_dir=out_dir)
    journeys_dir = os.path.join(paths["base"], "journeys")
    os.makedirs(journeys_dir, exist_ok=True)

    topo = load_topology_v4()
    cam_by_id = {c["cam_id"]: c for c in cameras_meta}
    segs = _coalesce_segments(cluster.get("tracklets", []), merge_gap_sec=6.0)
    if not segs:
        raise ValueError("Cluster has no tracklets to render.")

    segs = segs[:22]
    cid = cluster["cluster_id"]
    ts_tag = int(time.time())
    fname = f"journey_{cid}_{ts_tag}.mp4"
    out_path = os.path.join(journeys_dir, fname)

    cover_pil_card = _load_crop_pil(paths["crops_dir"], cluster.get("cover_crop", ""), 140, 200)
    cover_pil_small = _load_crop_pil(paths["crops_dir"], cluster.get("cover_crop", ""), 70, 96)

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
    vid_bytes = VID_W * MAIN_H * 3

    visited_so_far: List[str] = []
    canvas = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)

    try:
        for idx, seg in enumerate(segs):
            prev_seg = segs[idx - 1] if idx > 0 else None
            next_seg = segs[idx + 1] if idx + 1 < len(segs) else None
            if not visited_so_far or visited_so_far[-1] != seg["cam_id"]:
                visited_so_far.append(seg["cam_id"])

            seg_crop_pil = (
                _load_crop_pil(paths["crops_dir"], seg.get("crop", ""), 70, 96)
                or cover_pil_small
            )

            # Pre-render 4 smooth pulse frames of the Right 2-Floor Topology Panel (~15ms total!)
            topo_panels = [
                _render_topology_panel_bgr(
                    topo=topo,
                    cluster_id=cid,
                    cur_seg=seg,
                    next_actual_seg=next_seg,
                    visited_cams=visited_so_far,
                    target_crop_pil=seg_crop_pil,
                    pulse_phase=ph,
                )
                for ph in (0.15, 0.55, 0.95, 0.55)
            ]

            # 1. Left transition card while Right 2-Floor Topology Panel is LIVE!
            left_slate = _render_left_transition_bgr(cid, idx, len(segs), prev_seg, seg, cover_pil_card)
            hdr_slate = _render_header_bgr(cid, seg, seg["start_sec"], idx, len(segs))
            ftr_slate = _render_footer_bgr(segs, idx, 0.0)
            canvas[:HDR_H, :] = hdr_slate
            canvas[HDR_H : HDR_H + MAIN_H, :VID_W] = left_slate
            canvas[HDR_H + MAIN_H :, :] = ftr_slate
            for sf in range(slate_frames):
                canvas[HDR_H : HDR_H + MAIN_H, VID_W:] = topo_panels[(sf // 2) % 4]
                enc.stdin.write(canvas.tobytes())
                frames_written += 1

            # 2. Decode real 711 CCTV footage (letterbox-clean 940x704 fit with subtle LIVE badge)
            cam_info = cam_by_id.get(seg["cam_id"])
            if not cam_info or not os.path.isfile(cam_info["video_path"]):
                continue
            clip_start = max(0.0, seg["start_sec"] - 0.4)
            seek_in_vid = max(0.0, clip_start - float(cam_info.get("video_start_sec", 0.0)))
            raw_dur = max(2.0, (seg["end_sec"] - seg["start_sec"]) + 0.8)
            clip_dur = raw_dur if max_seg_sec <= 0 else min(raw_dur, float(max_seg_sec))
            est_clip_frames = max(1, int(round(clip_dur * out_fps)))

            # Fit 16:9 CCTV cleanly inside 940 x 704 (940 x 528 centered vertically on dark cinema matte)
            vf_str = (
                f"fps={out_fps},"
                f"scale={VID_W}:{MAIN_H}:force_original_aspect_ratio=decrease,"
                f"pad={VID_W}:{MAIN_H}:(ow-iw)/2:(oh-ih)/2:color=#0b1220"
            )
            dec_cmd = [
                ff, "-hide_banner", "-loglevel", "error",
                "-ss", f"{seek_in_vid:.2f}",
                "-i", cam_info["video_path"],
                "-t", f"{clip_dur:.2f}",
                "-vf", vf_str,
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
            ]
            dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            f_i = 0
            last_sec_int = -1
            cur_hdr = hdr_slate
            try:
                while True:
                    raw = dec.stdout.read(vid_bytes)
                    if len(raw) < vid_bytes:
                        break
                    fr = np.frombuffer(raw, dtype=np.uint8).reshape((MAIN_H, VID_W, 3)).copy()
                    cur_sec = clip_start + (f_i / float(out_fps))

                    # Subtle top-left LIVE REC pill on the CCTV feed
                    cv2.rectangle(fr, (16, 16), (168, 44), (15, 23, 42), -1)
                    cv2.circle(fr, (32, 30), 6, (52, 68, 239), -1)
                    cv2.putText(fr, f"LIVE  {seg['cam_id'].upper()}", (46, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

                    # Re-render top header once per integer second for live ticking clock
                    sec_int = int(cur_sec)
                    if sec_int != last_sec_int:
                        last_sec_int = sec_int
                        cur_hdr = _render_header_bgr(cid, seg, cur_sec, idx, len(segs))

                    canvas[:HDR_H, :] = cur_hdr
                    canvas[HDR_H : HDR_H + MAIN_H, :VID_W] = fr
                    canvas[HDR_H : HDR_H + MAIN_H, VID_W:] = topo_panels[(f_i // 3) % 4]
                    if f_i % 3 == 0:
                        canvas[HDR_H + MAIN_H :, :] = _render_footer_bgr(segs, idx, f_i / float(est_clip_frames))

                    enc.stdin.write(canvas.tobytes())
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
