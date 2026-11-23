#!/usr/bin/env python3
"""
generate_explainer.py - Generates a static PNG visual artboard for a given model's
embeddings/results and a self-contained tabbed HTML visual explainer comparing all
benchmarked models in results_leaderboard.json.
"""

import argparse
import base64
import csv
import html
import io
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_EMB_DIR = os.path.join(REPO_ROOT, "reid360", "benchmark", "embeddings", "clipreid_vit_b_16")
DEFAULT_CROPS_DIR = os.path.join(REPO_ROOT, "reid360", "benchmark", "yolo26l_crops")
DEFAULT_LEADERBOARD = os.path.join(REPO_ROOT, "reid360", "benchmark", "results_leaderboard.json")
DEFAULT_TOPO_JSON = os.path.join(REPO_ROOT, "reid360", "benchmark", "saivt_topology.json")
DEFAULT_TOPO_BOARD = os.path.join(REPO_ROOT, "reid360", "benchmark", "topology_leaderboard.json")
DEFAULT_OUT_HTML = os.path.join(REPO_ROOT, "reid360", "benchmark", "visual_explainer.html")
DEFAULT_OUT_PNG = os.path.join(REPO_ROOT, "reid360", "benchmark", "clipreid_vit_b_16_artboard.png")


VARIANT_DISPLAY = {
    "vit_b_16": "ViT-B-16",
    "vit_b_16_sie_olp": "ViT-B-16 (SIE+OLP)",
    "rn50": "RN50",
    "osnet_ibn_x1_0": "IBN-x1.0",
    "osnet_ain_x1_0": "AIN-x1.0",
    "vit_base": "ViT-B (Baseline)",
    "vit_jpm_sie": "ViT-B (JPM+SIE)",
    "vit_ssl_ics": "ViT-B (SSL+ICS)",
}


def format_model_name(model_id, stats):
    """Return a clean human-readable model name from stats or model_id."""
    family = stats.get("family", "")
    variant = stats.get("variant", "")
    v_disp = VARIANT_DISPLAY.get(variant, variant)
    if family and v_disp:
        return f"{family} {v_disp}"
    return model_id


def load_font(size=14, bold=False, mono=False):
    """Load clean Windows TrueType font with fallback to Pillow default."""
    if mono:
        candidates = [r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf"]
    elif bold:
        candidates = [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
    else:
        candidates = [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def vec_to_rgb_colors(vec, n_dims=64):
    """Map first n_dims of an embedding vector to blue-white-orange RGB tuples."""
    sub = vec[:n_dims].astype(np.float32)
    scale = max(float(np.percentile(np.abs(sub), 98)), 0.04)
    normed = np.clip(sub / scale, -1.0, 1.0)
    colors = []
    for v in normed:
        if v >= 0:
            r = int(round(235 + (245 - 235) * v))
            g = int(round(238 + (95 - 238) * v))
            b = int(round(245 + (45 - 245) * v))
        else:
            t = -v
            r = int(round(235 + (40 - 235) * t))
            g = int(round(238 + (120 - 238) * t))
            b = int(round(245 + (245 - 245) * t))
        colors.append((r, g, b))
    return colors


def make_barcode_svg(vec, n_dims=64, width=160, height=16):
    """Render an inline SVG barcode strip for the first n_dims of a vector."""
    colors = vec_to_rgb_colors(vec, n_dims=n_dims)
    w_bar = width / n_dims
    rects = []
    for i, (r, g, b) in enumerate(colors):
        x = i * w_bar
        rects.append(
            f'<rect x="{x:.2f}" y="0" width="{w_bar + 0.3:.2f}" height="{height}" '
            f'fill="rgb({r},{g},{b})"><title>dim[{i}] = {vec[i]:+.4f}</title></rect>'
        )
    return (
        f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="none" style="border-radius:3px;display:block;">'
        + "".join(rects)
        + "</svg>"
    )


def crop_to_data_uri(img_path, max_h=170):
    """Resize crop preserving aspect ratio and return base64 JPEG data URI."""
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if h > max_h:
            new_w = max(1, int(round(w * (max_h / h))))
            im = im.resize((new_w, max_h), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"


def fit_crop_box(img_path, box_w, box_h, bg=(22, 25, 34)):
    """Load crop and fit/letterbox neatly into (box_w, box_h)."""
    canvas = Image.new("RGB", (box_w, box_h), bg)
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        iw, ih = im.size
        scale = min(box_w / iw, box_h / ih)
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
        ox = (box_w - nw) // 2
        oy = (box_h - nh) // 2
        canvas.paste(resized, (ox, oy))
    return canvas


def select_illustrative_cases(eval_data):
    """Select 3 real, complementary query cases from per_query_top_k."""
    queries = eval_data["per_query_top_k"]

    # Case 1: Strong / Perfect Hit (prefer Subject 1 with >=3 positives)
    s1_hits = [q for q in queries if q["subject_id"] == 1 and q["rank1_hit"] and q["num_positives"] >= 3]
    if s1_hits:
        case1 = max(s1_hits, key=lambda q: (q["ap"], q["num_positives"], q["num_frames"]))
    else:
        strong_hits = [q for q in queries if q["rank1_hit"] and q["num_positives"] >= 4]
        case1 = max(strong_hits or queries, key=lambda q: (q["ap"], q["num_positives"]))

    # Case 2: Rank-5 Recovery (Rank-1 wrong, true match found at rank 2..5)
    r5_candidates = [
        q
        for q in queries
        if (not q["rank1_hit"])
        and any(t["is_match"] for t in q["top_k"][1:5])
        and q["num_positives"] >= 2
    ]
    if not r5_candidates:
        r5_candidates = [q for q in queries if (not q["rank1_hit"]) and any(t["is_match"] for t in q["top_k"][1:5])]
    case2 = max(r5_candidates, key=lambda q: (q["ap"], q["num_frames"]))

    # Case 3: Hard Case / Look-Alike (prefer Camera 4 Rank-1 miss)
    used = {(case1["subject_id"], case1["camera_id"]), (case2["subject_id"], case2["camera_id"])}
    c4_misses = [
        q
        for q in queries
        if q["camera_id"] == 4
        and (not q["rank1_hit"])
        and (q["subject_id"], q["camera_id"]) not in used
    ]
    if not c4_misses:
        c4_misses = [
            q
            for q in queries
            if (not q["rank1_hit"]) and (q["subject_id"], q["camera_id"]) not in used
        ]
    r10_c4 = [q for q in c4_misses if any(t["is_match"] for t in q["top_k"][5:10])]
    if r10_c4:
        case3 = max(r10_c4, key=lambda q: q["top_k"][0]["score"])
    else:
        case3 = max(c4_misses, key=lambda q: q["top_k"][0]["score"])

    cam4_r1 = eval_data["per_camera"].get("4", {}).get("rank1", 0.0)
    return [
        ("Case 1 — Clean Rank-1 Hit", "Why Rank-1 succeeds: distinctive outfit & steady tracklet pooling", case1),
        ("Case 2 — Rank-5 Recovery", "Why Rank-5 > Rank-1: #1 was a distractor, true person was #2-#5", case2),
        (f"Case 3 — Hard Look-Alike (Camera 4)", f"Why Camera 4 is harder ({cam4_r1:.2f}% R1): steep angle + similar clothing", case3),
    ]


def compute_exact_positive_ranks(q_pid, q_cam, tracklet_embs, tracklet_index):
    """Compute exact 1-based cross-camera ranks of all true matches for (q_pid, q_cam)."""
    q_idx = tracklet_index[(q_pid, q_cam)]
    q_vec = tracklet_embs[q_idx]
    gal_items = []
    for (pid, cam), g_idx in tracklet_index.items():
        if cam == q_cam:
            continue
        score = float(np.dot(q_vec, tracklet_embs[g_idx]))
        gal_items.append((score, pid, cam))
    gal_items.sort(key=lambda x: -x[0])

    pos_ranks = []
    for rank_0, (score, pid, cam) in enumerate(gal_items):
        if pid == q_pid:
            pos_ranks.append((rank_0 + 1, cam, score))
    precisions = []
    for tp_i, (r, cam, sc) in enumerate(pos_ranks, start=1):
        precisions.append((tp_i, r, tp_i / r, cam, sc))
    ap_val = 100.0 * sum(p[2] for p in precisions) / len(precisions) if precisions else 0.0
    return pos_ranks, precisions, ap_val


def draw_barcode_pil(draw, x, y, w, h, vec, n_dims=64):
    """Draw a 64-dim vector fingerprint barcode directly on a Pillow canvas."""
    colors = vec_to_rgb_colors(vec, n_dims=n_dims)
    step = w / n_dims
    for i, col in enumerate(colors):
        x1 = int(round(x + i * step))
        x2 = int(round(x + (i + 1) * step))
        draw.rectangle([x1, y, max(x1 + 1, x2), y + h], fill=col)


def load_model_bundle(emb_dir):
    """Load everything needed to visualize a single benchmarked model."""
    with open(os.path.join(emb_dir, "eval_results.json"), "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    tracklet_embs = np.load(os.path.join(emb_dir, "tracklet_embeddings.npy")).astype(np.float32)
    tracklet_index = {}
    with open(os.path.join(emb_dir, "tracklet_metadata.csv"), "r", newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            tracklet_index[(int(row["subject_id"]), int(row["camera_id"]))] = idx

    frame_embs = np.load(os.path.join(emb_dir, "frame_embeddings.npy")).astype(np.float32)
    frame_rows = []
    with open(os.path.join(emb_dir, "frame_metadata.csv"), "r", newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            frame_rows.append(
                {
                    "idx": idx,
                    "subject_id": int(row["subject_id"]),
                    "camera_id": int(row["camera_id"]),
                    "frame_id": int(row["frame_id"]),
                    "crop_file": row["crop_file"],
                }
            )

    cases = select_illustrative_cases(eval_data)
    c1 = cases[0][2]
    c1_frames = [
        r for r in frame_rows if r["subject_id"] == c1["subject_id"] and r["camera_id"] == c1["camera_id"]
    ]
    c1_frames.sort(key=lambda r: r["frame_id"])

    if len(c1_frames) >= 5:
        idxs = [round(i * (len(c1_frames) - 1) / 4) for i in range(5)]
        picked = [c1_frames[i] for i in idxs]
    else:
        picked = c1_frames

    pooled_vec = tracklet_embs[tracklet_index[(c1["subject_id"], c1["camera_id"])]]
    sample_frames = []
    for r in picked:
        f_vec = frame_embs[r["idx"]]
        sample_frames.append(
            {
                "frame_id": r["frame_id"],
                "crop_file": r["crop_file"],
                "vec": f_vec,
                "sim_to_mean": float(np.dot(f_vec, pooled_vec)),
            }
        )

    stats = eval_data.get("stats", {})
    model_id = eval_data.get("model_id", os.path.basename(emb_dir))
    display_name = format_model_name(model_id, stats)

    return {
        "model_id": model_id,
        "display_name": display_name,
        "stats": stats,
        "eval_data": eval_data,
        "cases": cases,
        "sample_frames": sample_frames,
        "pooled_vec": pooled_vec,
        "tracklet_embs": tracklet_embs,
        "tracklet_index": tracklet_index,
        "emb_dim": int(tracklet_embs.shape[1]),
    }


def generate_png_artboard(bundle, crops_dir, out_png):
    """Create a crisp 1640px wide PNG visual artboard for one model."""
    eval_data = bundle["eval_data"]
    cases = bundle["cases"]
    sample_frames = bundle["sample_frames"]
    pooled_vec = bundle["pooled_vec"]
    tracklet_embs = bundle["tracklet_embs"]
    tracklet_index = bundle["tracklet_index"]
    display_name = bundle["display_name"]
    emb_dim = bundle["emb_dim"]
    ov = eval_data["overall"]

    W = 1640
    H = 1350
    bg = (15, 17, 23)
    card_bg = (24, 28, 38)
    border_col = (52, 58, 76)
    text_main = (240, 244, 252)
    text_muted = (160, 170, 192)
    green = (46, 204, 113)
    red = (239, 83, 80)
    blue = (96, 165, 250)
    amber = (251, 191, 36)

    canvas = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(canvas)

    f_title = load_font(26, bold=True)
    f_sub = load_font(15, bold=False)
    f_h2 = load_font(18, bold=True)
    f_body = load_font(13, bold=False)
    f_bold = load_font(13, bold=True)
    f_small = load_font(11, bold=False)
    f_mono = load_font(12, bold=True, mono=True)

    # 1. Header Banner
    draw.rectangle([20, 16, W - 20, 108], fill=card_bg, outline=border_col, width=2)
    draw.text((38, 28), f"{display_name} (MSMT17) — Visual Retrieval & Tracklet Explainer", fill=text_main, font=f_title)
    draw.text(
        (38, 66),
        f"SAIVT-SoftBio (8 Cameras, 152 Subjects, {ov['valid_queries']} Valid Cross-Camera Tracklet Queries)   |   {emb_dim}-D L2-Normalized Tracklets",
        fill=text_muted,
        font=f_sub,
    )

    kpis = [
        ("Rank-1", f"{ov['rank1']:.2f}%", green),
        ("Rank-5", f"{ov['rank5']:.2f}%", blue),
        ("Rank-10", f"{ov['rank10']:.2f}%", blue),
        ("mAP", f"{ov['mAP']:.2f}%", amber),
    ]
    px = W - 560
    for k_lbl, k_val, k_col in kpis:
        draw.rectangle([px, 28, px + 124, 96], fill=(18, 21, 29), outline=k_col, width=2)
        draw.text((px + 12, 36), k_lbl, fill=text_muted, font=f_small)
        draw.text((px + 12, 54), k_val, fill=k_col, font=f_h2)
        px += 134

    # 2. Pipeline Section
    py0 = 124
    draw.rectangle([20, py0, W - 20, py0 + 306], fill=card_bg, outline=border_col, width=2)
    c1_meta = cases[0][2]
    draw.text(
        (38, py0 + 14),
        f"1. How Tracklet Embeddings Are Built  (Example: Subject {c1_meta['subject_id']:03d} in Camera {c1_meta['camera_id']} — {c1_meta['num_frames']} YOLO26l crops)",
        fill=text_main,
        font=f_h2,
    )
    draw.text(
        (38, py0 + 40),
        f"Each frame crop passes through {display_name} -> {emb_dim}-D vector (first 64 dims shown as Blue/White/Orange barcode) -> Averaged & L2-normalized into 1 Tracklet vector.",
        fill=text_muted,
        font=f_body,
    )

    fx = 40
    fy = py0 + 72
    box_w, box_h = 112, 168
    for idx, sf in enumerate(sample_frames):
        crop_img = fit_crop_box(os.path.join(crops_dir, sf["crop_file"]), box_w, box_h)
        canvas.paste(crop_img, (fx, fy))
        draw.rectangle([fx, fy, fx + box_w, fy + box_h], outline=(80, 90, 115), width=2)
        draw.text((fx + 4, fy + box_h + 6), f"Frame {sf['frame_id']}", fill=text_main, font=f_small)
        draw.text((fx + 4, fy + box_h + 21), f"sim to mean: {sf['sim_to_mean']:.3f}", fill=text_muted, font=f_small)
        draw_barcode_pil(draw, fx, fy + box_h + 38, box_w, 16, sf["vec"], n_dims=64)
        fx += box_w + 22
        if idx < len(sample_frames) - 1:
            draw.text((fx - 16, fy + 76), "+", fill=text_muted, font=f_h2)

    ax = fx + 12
    draw.rectangle([ax, fy + 38, ax + 240, fy + 132], fill=(32, 38, 54), outline=blue, width=2)
    draw.text((ax + 16, fy + 50), "Mean Pool + L2 Norm", fill=blue, font=f_h2)
    draw.text((ax + 16, fy + 78), f"Average {c1_meta['num_frames']} frame vectors", fill=text_main, font=f_body)
    draw.text((ax + 16, fy + 98), "Scale vector length = 1.000", fill=text_muted, font=f_body)
    draw.text((ax + 252, fy + 72), "-->", fill=blue, font=f_h2)

    tx = ax + 300
    rep_crop = fit_crop_box(os.path.join(crops_dir, c1_meta["rep_crop"]), 126, 168)
    canvas.paste(rep_crop, (tx, fy))
    draw.rectangle([tx, fy, tx + 126, fy + 168], outline=blue, width=3)
    draw.text((tx + 140, fy + 12), "1 Tracklet Embedding", fill=blue, font=f_h2)
    draw.text((tx + 140, fy + 40), f"Subject {c1_meta['subject_id']:03d} | Cam {c1_meta['camera_id']}", fill=text_main, font=f_bold)
    draw.text((tx + 140, fy + 62), f"Shape: ({emb_dim},) float32", fill=text_muted, font=f_body)
    draw.text((tx + 140, fy + 82), f"L2 Norm: {float(np.linalg.norm(pooled_vec)):.4f}", fill=text_muted, font=f_body)
    draw.text((tx + 140, fy + 112), "Tracklet Fingerprint (first 64 dims):", fill=text_main, font=f_small)
    draw_barcode_pil(draw, tx + 140, fy + 132, 310, 26, pooled_vec, n_dims=64)
    draw.text((tx + 140, fy + 164), "Blue = negative  |  White = 0  |  Orange = positive", fill=text_muted, font=f_small)

    # 3. Query vs Top-5 Cross-Camera Match Rows
    ry = py0 + 322
    row_h = 282
    for title, subtitle, q in cases:
        draw.rectangle([20, ry, W - 20, ry + row_h], fill=card_bg, outline=border_col, width=2)
        pos_ranks, _, exact_ap = compute_exact_positive_ranks(
            q["subject_id"], q["camera_id"], tracklet_embs, tracklet_index
        )
        pos_str = ", ".join(f"#{r}(C{c})" for r, c, _ in pos_ranks[:4])
        if len(pos_ranks) > 4:
            pos_str += f" (+{len(pos_ranks)-4} more)"

        draw.text((38, ry + 12), title, fill=text_main, font=f_h2)
        draw.text(
            (410, ry + 15),
            f"{subtitle}   |   AP = {exact_ap:.1f}%   |   True matches ranked at: {pos_str}",
            fill=amber if not q["rank1_hit"] else green,
            font=f_body,
        )

        qx = 42
        qy = ry + 48
        qw, qh = 114, 166
        q_img = fit_crop_box(os.path.join(crops_dir, q["rep_crop"]), qw, qh)
        canvas.paste(q_img, (qx, qy))
        draw.rectangle([qx, qy, qx + qw, qy + qh], outline=blue, width=3)
        draw.rectangle([qx, qy, qx + 76, qy + 20], fill=blue)
        draw.text((qx + 6, qy + 3), "QUERY", fill=(10, 14, 22), font=f_small)
        draw.text((qx, qy + qh + 6), f"Sub {q['subject_id']:03d} | Cam {q['camera_id']}", fill=text_main, font=f_bold)
        draw.text((qx, qy + qh + 23), f"{q['num_frames']} frames | {q['num_positives']} matches", fill=text_muted, font=f_small)
        q_vec = tracklet_embs[tracklet_index[(q["subject_id"], q["camera_id"])]]
        draw_barcode_pil(draw, qx, qy + qh + 40, qw, 12, q_vec, n_dims=64)

        draw.text((qx + qw + 18, qy + 72), "vs", fill=text_muted, font=f_h2)

        mx = qx + qw + 58
        card_step = 264
        for m in q["top_k"][:5]:
            m_img = fit_crop_box(os.path.join(crops_dir, m["rep_crop"]), qw, qh)
            canvas.paste(m_img, (mx, qy))
            col = green if m["is_match"] else red
            badge_txt = f"#{m['rank']} MATCH" if m["is_match"] else f"#{m['rank']} WRONG"
            draw.rectangle([mx, qy, mx + qw, qy + qh], outline=col, width=4)
            draw.rectangle([mx, qy, mx + 82, qy + 20], fill=col)
            draw.text((mx + 5, qy + 3), badge_txt, fill=(10, 14, 22), font=f_small)

            ix = mx + qw + 10
            draw.text((ix, qy + 8), f"Rank #{m['rank']}", fill=col, font=f_h2)
            draw.text((ix, qy + 36), f"Subject {m['subject_id']:03d}", fill=text_main, font=f_bold)
            draw.text((ix, qy + 56), f"Camera {m['camera_id']}", fill=text_muted, font=f_body)
            draw.text((ix, qy + 82), "Cosine Sim:", fill=text_muted, font=f_small)
            draw.text((ix, qy + 98), f"{m['score']:.4f}", fill=text_main, font=f_mono)

            m_vec = tracklet_embs[tracklet_index[(m["subject_id"], m["camera_id"])]]
            draw.text((ix, qy + 126), "Fingerprint:", fill=text_muted, font=f_small)
            draw_barcode_pil(draw, ix, qy + 144, 122, 20, m_vec, n_dims=64)
            draw.text((ix, qy + 172), "Expected: " + (f"Sub {q['subject_id']:03d}" if not m["is_match"] else "OK"), fill=text_muted, font=f_small)
            mx += card_step

        ry += row_h + 14

    draw.text(
        (24, H - 30),
        f"Generated from real SAIVT-SoftBio YOLO26l crops & {display_name} (MSMT17) embeddings  |  Open visual_explainer.html for interactive comparison",
        fill=text_muted,
        font=f_body,
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    canvas.save(out_png, format="PNG")


def build_model_pane_html(bundle, crops_dir):
    """Build the HTML pane body for a single model."""
    eval_data = bundle["eval_data"]
    cases = bundle["cases"]
    sample_frames = bundle["sample_frames"]
    pooled_vec = bundle["pooled_vec"]
    tracklet_embs = bundle["tracklet_embs"]
    tracklet_index = bundle["tracklet_index"]
    display_name = bundle["display_name"]
    emb_dim = bundle["emb_dim"]
    stats = bundle["stats"]

    ov = eval_data["overall"]
    per_cam = eval_data["per_camera"]
    pair_mat = eval_data["camera_pair_matrix"]

    frame_cards_html = []
    for sf in sample_frames:
        uri = crop_to_data_uri(os.path.join(crops_dir, sf["crop_file"]), max_h=160)
        svg = make_barcode_svg(sf["vec"], n_dims=64, width=160, height=16)
        frame_cards_html.append(
            f"""
            <div class="pipe-card">
              <img src="{uri}" alt="Frame {sf['frame_id']}"/>
              <div class="pipe-meta"><b>Frame {sf['frame_id']}</b><br/>cos to mean: <code>{sf['sim_to_mean']:.3f}</code></div>
              {svg}
            </div>
            """
        )

    c1 = cases[0][2]
    rep_uri = crop_to_data_uri(os.path.join(crops_dir, c1["rep_crop"]), max_h=170)
    pooled_svg = make_barcode_svg(pooled_vec, n_dims=64, width=320, height=24)

    cases_html = []
    for title, subtitle, q in cases:
        q_uri = crop_to_data_uri(os.path.join(crops_dir, q["rep_crop"]), max_h=170)
        q_vec = tracklet_embs[tracklet_index[(q["subject_id"], q["camera_id"])]]
        q_svg = make_barcode_svg(q_vec, n_dims=64, width=160, height=14)

        _, precisions, exact_ap = compute_exact_positive_ranks(
            q["subject_id"], q["camera_id"], tracklet_embs, tracklet_index
        )
        ap_terms = " + ".join(f"{tp}/{r} ({p*100:.0f}%)" for tp, r, p, _, _ in precisions)
        ap_math = (
            f"<b>Exact AP Math for Subject {q['subject_id']:03d} (Cam {q['camera_id']}):</b> "
            f"Found {len(precisions)} true cross-camera matches at ranks "
            + ", ".join(f"<b>#{r}</b> (Cam {c}, sim {sc:.3f})" for _, r, _, c, sc in precisions)
            + f".<br/>AP = ({ap_terms}) / {len(precisions)} = <b>{exact_ap:.2f}%</b>"
        )

        match_cards = []
        for m in q["top_k"][:6]:
            m_uri = crop_to_data_uri(os.path.join(crops_dir, m["rep_crop"]), max_h=170)
            m_vec = tracklet_embs[tracklet_index[(m["subject_id"], m["camera_id"])]]
            m_svg = make_barcode_svg(m_vec, n_dims=64, width=160, height=14)
            cls = "match" if m["is_match"] else "wrong"
            badge = "MATCH" if m["is_match"] else "WRONG"
            match_cards.append(
                f"""
                <div class="gallery-card {cls}">
                  <div class="badge {cls}">#{m['rank']} {badge}</div>
                  <img src="{m_uri}" alt="Sub {m['subject_id']}"/>
                  <div class="g-meta">
                    <div><b>Sub {m['subject_id']:03d}</b> · Cam {m['camera_id']}</div>
                    <div class="score">sim: <code>{m['score']:.4f}</code></div>
                  </div>
                  {m_svg}
                </div>
                """
            )

        cases_html.append(
            f"""
            <div class="section-card">
              <div class="case-head">
                <div>
                  <h3>{html.escape(title)}</h3>
                  <p class="muted">{html.escape(subtitle)}</p>
                </div>
                <div class="pill {'pill-green' if q['rank1_hit'] else 'pill-amber'}">
                  AP: {exact_ap:.2f}% | Rank-1: {'HIT' if q['rank1_hit'] else 'MISS'}
                </div>
              </div>
              <div class="retrieval-row">
                <div class="query-card">
                  <div class="badge query">QUERY</div>
                  <img src="{q_uri}" alt="Query Sub {q['subject_id']}"/>
                  <div class="g-meta">
                    <div><b>Sub {q['subject_id']:03d}</b> · Cam {q['camera_id']}</div>
                    <div class="score">{q['num_frames']} frames · {q['num_positives']} matches</div>
                  </div>
                  {q_svg}
                </div>
                <div class="arrow-col">&#10132;</div>
                <div class="gallery-strip">
                  {''.join(match_cards)}
                </div>
              </div>
              <div class="math-box">{ap_math}</div>
            </div>
            """
        )

    cam_bars_html = []
    for c_str in sorted(per_cam.keys(), key=int):
        cd = per_cam[c_str]
        cam_bars_html.append(
            f"""
            <div class="cam-row">
              <div class="cam-lbl">Cam {c_str} <span class="muted">({cd['queries']}q)</span></div>
              <div class="bar-wrap">
                <div class="bar-r1" style="width:{cd['rank1']:.1f}%">R1: {cd['rank1']:.1f}%</div>
              </div>
              <div class="bar-wrap">
                <div class="bar-map" style="width:{cd['mAP']:.1f}%">mAP: {cd['mAP']:.1f}%</div>
              </div>
            </div>
            """
        )

    cams_sorted = sorted({int(c) for c in per_cam.keys()})
    heat_rows = ["<tr><th>Query \\ Gallery</th>" + "".join(f"<th>Cam {c}</th>" for c in cams_sorted) + "</tr>"]
    for cq in cams_sorted:
        cells = [f"<th>Cam {cq}</th>"]
        for cg in cams_sorted:
            if cq == cg:
                cells.append('<td class="self-cell">—</td>')
                continue
            entry = pair_mat.get(f"c{cq}_to_c{cg}", {})
            r1 = entry.get("rank1")
            n_shared = entry.get("shared_subjects", 0)
            if r1 is None:
                cells.append('<td class="self-cell">N/A</td>')
            else:
                if r1 >= 75:
                    bg_rgba = f"rgba(46, 204, 113, {0.18 + 0.45 * (r1 - 75) / 25:.2f})"
                elif r1 >= 55:
                    bg_rgba = f"rgba(251, 191, 36, {0.18 + 0.35 * (r1 - 55) / 20:.2f})"
                else:
                    bg_rgba = f"rgba(239, 83, 80, {0.22 + 0.35 * (55 - r1) / 55:.2f})"
                cells.append(
                    f'<td style="background:{bg_rgba}" title="{n_shared} shared subjects">'
                    f'<b>{r1:.1f}%</b><br/><span class="tiny">({n_shared})</span></td>'
                )
        heat_rows.append("<tr>" + "".join(cells) + "</tr>")

    return f"""
      <p class="muted">
        <b>{html.escape(display_name)}</b> (MSMT17: <code>{html.escape(stats.get('weights', ''))}</code>) ·
        {emb_dim}-D embeddings · {stats.get('pure_gpu_infer_sec', 0)}s GPU time ({stats.get('fps_infer', 0)} FPS) ·
        Peak VRAM: {stats.get('peak_vram_allocated_MB', 0)} / {stats.get('peak_vram_reserved_MB', 0)} MB
      </p>

      <div class="kpi-grid">
        <div class="kpi"><div class="muted">Rank-1</div><div class="kpi-val green">{ov['rank1']:.2f}%</div><div class="muted">Top #1 guess from other cameras is the right person</div></div>
        <div class="kpi"><div class="muted">Rank-5</div><div class="kpi-val blue">{ov['rank5']:.2f}%</div><div class="muted">Right person appears anywhere in the top 5 guesses</div></div>
        <div class="kpi"><div class="muted">Rank-10</div><div class="kpi-val blue">{ov['rank10']:.2f}%</div><div class="muted">Right person appears anywhere in the top 10 guesses</div></div>
        <div class="kpi"><div class="muted">mAP (Mean Avg Precision)</div><div class="kpi-val amber">{ov['mAP']:.2f}%</div><div class="muted">How well <b>ALL</b> other camera sightings stay near the top</div></div>
      </div>

      <div class="explain-note">
        <b>Why is mAP ({ov['mAP']:.2f}%) lower than Rank-1 ({ov['rank1']:.2f}%)?</b>
        Each subject appears in <b>4 to 7 other cameras</b>. Finding 1 easy match at Rank #1 scores 100% Rank-1,
        but if another camera angle drops to Rank #6 or #12, mAP averages every sighting together.
      </div>

      <div class="section-card">
        <h2>1. From YOLO26l Crops &#8594; Frame Embeddings &#8594; 1 Tracklet Embedding</h2>
        <p class="muted">Example: <b>Subject {c1['subject_id']:03d} in Camera {c1['camera_id']}</b> ({c1['num_frames']} frames). Barcode shows first 64 of {emb_dim} dims (hover any bar; <span style="color:#60a5fa">blue = negative</span>, white = 0, <span style="color:#fb923c">orange = positive</span>).</p>
        <div class="pipeline-row">
          {''.join(frame_cards_html)}
          <div class="pool-box">
            <b>Mean Pool + L2 Norm</b><br/>
            <span class="muted">Average all {c1['num_frames']} vectors<br/>Rescale length = 1.000</span>
          </div>
          <div class="pooled-card">
            <img src="{rep_uri}" alt="Pooled tracklet"/>
            <div style="flex:1">
              <div><b class="blue">1 Tracklet Vector</b></div>
              <div class="muted">Subject {c1['subject_id']:03d} · Cam {c1['camera_id']}</div>
              <div class="muted" style="margin:4px 0 8px 0">Shape: <code>({emb_dim},)</code> · Norm: <code>{float(np.linalg.norm(pooled_vec)):.4f}</code></div>
              {pooled_svg}
            </div>
          </div>
        </div>
      </div>

      <h2>2. Real Cross-Camera Matching Examples (Query vs Top-6 Guesses)</h2>
      {''.join(cases_html)}

      <div class="grid-2">
        <div class="section-card">
          <h3>3. Per-Camera Rank-1 &amp; mAP</h3>
          <p class="muted">Steep overhead angles (Cam 4) are hardest; eye-level views (Cam 7, Cam 8) score highest.</p>
          {''.join(cam_bars_html)}
        </div>
        <div class="section-card">
          <h3>4. Camera-to-Camera Pairwise Rank-1 Heatmap</h3>
          <p class="muted">Rank-1 accuracy matching <b>Row Camera</b> &#8594; <b>Column Camera</b> (parentheses = shared subjects).</p>
          <table>{''.join(heat_rows)}</table>
        </div>
      </div>
    """


def build_compare_pane_html(bundles):
    """Build the side-by-side 'Compare All Models' tab HTML."""
    best_r1 = max(b["eval_data"]["overall"]["rank1"] for b in bundles)
    best_r5 = max(b["eval_data"]["overall"]["rank5"] for b in bundles)
    best_r10 = max(b["eval_data"]["overall"]["rank10"] for b in bundles)
    best_map = max(b["eval_data"]["overall"]["mAP"] for b in bundles)
    best_fps = max(b["stats"].get("fps_infer", 0) for b in bundles)
    low_vram = min(b["stats"].get("peak_vram_allocated_MB", 1e9) for b in bundles)

    rows_html = []
    bars_html = []
    max_fps = max(best_fps, 1.0)
    for b in bundles:
        st = b["stats"]
        ov = b["eval_data"]["overall"]
        r1_b = " class='best-cell'" if ov["rank1"] == best_r1 else ""
        r5_b = " class='best-cell'" if ov["rank5"] == best_r5 else ""
        r10_b = " class='best-cell'" if ov["rank10"] == best_r10 else ""
        map_b = " class='best-cell'" if ov["mAP"] == best_map else ""
        fps_b = " class='best-cell'" if st.get("fps_infer", 0) == best_fps else ""
        vram_b = " class='best-cell'" if st.get("peak_vram_allocated_MB", 1e9) == low_vram else ""

        rows_html.append(
            f"""
            <tr>
              <td style="text-align:left"><b>{html.escape(b['display_name'])}</b><br/><span class="tiny">{html.escape(st.get('weights',''))}</span></td>
              <td>{st.get('batch_size')}</td>
              <td>{b['emb_dim']}</td>
              <td>{st.get('visual_params_M')} M<br/><span class="tiny">({st.get('total_params_M')} M total)</span></td>
              <td>{st.get('checkpoint_MB')} MB</td>
              <td>{st.get('pure_gpu_infer_sec')} s</td>
              <td>{st.get('ms_per_image_infer')} ms</td>
              <td{fps_b}><b>{st.get('fps_infer')}</b></td>
              <td{vram_b}>{st.get('peak_vram_allocated_MB')} / {st.get('peak_vram_reserved_MB')} MB</td>
              <td{r1_b}><b>{ov['rank1']:.2f}%</b></td>
              <td{r5_b}>{ov['rank5']:.2f}%</td>
              <td{r10_b}>{ov['rank10']:.2f}%</td>
              <td{map_b}><b>{ov['mAP']:.2f}%</b></td>
            </tr>
            """
        )

        fps_pct = 100.0 * st.get("fps_infer", 0) / max_fps
        bars_html.append(
            f"""
            <div class="section-card" style="margin-bottom:12px;padding:14px;">
              <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
                <b>{html.escape(b['display_name'])}</b>
                <span class="muted">{st.get('visual_params_M')}M visual params · {st.get('peak_vram_allocated_MB')} MB alloc VRAM</span>
              </div>
              <div class="cmp-bar-grid">
                <div class="muted">Rank-1</div><div class="bar-wrap"><div class="bar-r1" style="width:{ov['rank1']:.1f}%">{ov['rank1']:.2f}%</div></div>
                <div class="muted">mAP</div><div class="bar-wrap"><div class="bar-map" style="width:{ov['mAP']:.1f}%">{ov['mAP']:.2f}%</div></div>
                <div class="muted">Speed (FPS)</div><div class="bar-wrap"><div class="bar-fps" style="width:{fps_pct:.1f}%">{st.get('fps_infer')} FPS ({st.get('ms_per_image_infer')} ms/img)</div></div>
              </div>
            </div>
            """
        )

    # Per-camera Rank-1 comparison across models
    cam_keys = sorted(bundles[0]["eval_data"]["per_camera"].keys(), key=int)
    cam_head = "<tr><th>Camera</th><th>Queries</th>" + "".join(
        f"<th>{html.escape(b['display_name'])} R1 / mAP</th>" for b in bundles
    )
    if len(bundles) == 2:
        cam_head += "<th>Delta R1 (B - A)</th>"
    cam_head += "</tr>"

    cam_rows = [cam_head]
    for ck in cam_keys:
        q_cnt = bundles[0]["eval_data"]["per_camera"][ck]["queries"]
        cells = [f"<td><b>Cam {ck}</b></td>", f"<td>{q_cnt}</td>"]
        r1_vals = []
        for b in bundles:
            cd = b["eval_data"]["per_camera"][ck]
            r1_vals.append(cd["rank1"])
            cells.append(f"<td><b>{cd['rank1']:.2f}%</b> / {cd['mAP']:.2f}%</td>")
        if len(bundles) == 2:
            diff = r1_vals[1] - r1_vals[0]
            col = "#2ecc71" if diff > 0 else ("#ef5350" if diff < 0 else "#9aa4bd")
            cells.append(f'<td style="color:{col};font-weight:700">{diff:+.2f}%</td>')
        cam_rows.append("<tr>" + "".join(cells) + "</tr>")

    return f"""
      <div class="section-card">
        <h2>Side-by-Side Feature Extractor Leaderboard (Same 33,419 YOLO26l Crops, Batch=16)</h2>
        <p class="muted">Green highlight marks the best accuracy, fastest FPS, or lowest GPU VRAM in each column.</p>
        <div style="overflow-x:auto;">
          <table class="cmp-table">
            <thead>
              <tr>
                <th>Model</th><th>Batch</th><th>Dim</th><th>Params</th><th>Ckpt</th>
                <th>GPU Time</th><th>ms/img</th><th>FPS</th><th>Peak VRAM (Alloc/Res)</th>
                <th>Rank-1</th><th>Rank-5</th><th>Rank-10</th><th>mAP</th>
              </tr>
            </thead>
            <tbody>{''.join(rows_html)}</tbody>
          </table>
        </div>
      </div>

      <h2>Visual Trade-Off: Accuracy vs Speed</h2>
      {''.join(bars_html)}

      <div class="section-card">
        <h3>Per-Camera Breakdown Across Models</h3>
        <p class="muted">Rank-1 and mAP per camera (`786` valid cross-camera queries across `152` subjects).</p>
        <table>{''.join(cam_rows)}</table>
      </div>
    """


def build_topology_pane_html(topo_data, topo_evals, crops_dir):
    """Build interactive Topology-Aware Search tab with clickable SVG floorplan & rescue cards."""
    fp = topo_data["floorplan"]
    adj = topo_data["adjacency"]
    val = topo_data["validation"]
    cam_counts = val.get("camera_tracklet_counts", {})
    total_tracklets_sum = sum(cam_counts.values())

    vit_te = next((e for e in topo_evals if e["model_id"] == "clipreid_vit_b_16"), topo_evals[0])
    vit_ho = vit_te["next_camera_handoff"]
    vit_t95 = vit_te["recommended_tau_0_95"]
    r1_gain = vit_ho["topology_1hop"]["rank1"] - vit_ho["global"]["rank1"]

    # Build SVG floorplan elements
    bx1, by1, bx2, by2 = fp["building_rect"]
    ex1, ey1, ex2, ey2 = fp["elevators_rect"]
    svg_parts = [
        f'<rect x="{bx1}" y="{by1}" width="{bx2-bx1}" height="{by2-by1}" rx="10" fill="#181e2c" stroke="#64748b" stroke-width="2.5"/>',
        f'<rect x="{ex1}" y="{ey1}" width="{ex2-ex1}" height="{ey2-ey1}" fill="#0f131d" stroke="#475569" stroke-width="2"/>',
        f'<text x="{(ex1+ex2)/2:.1f}" y="{(ey1+ey2)/2+5:.1f}" text-anchor="middle" fill="#94a3b8" font-size="14" font-weight="bold">Elevators</text>',
    ]
    for ent in fp["entrances"]:
        fx, fy = ent["from"]
        tx, ty = ent["to"]
        svg_parts.append(f'<line x1="{fx}" y1="{fy}" x2="{tx}" y2="{ty}" stroke="#fbbf24" stroke-width="3.5" marker-end="url(#arrowAmber)"/>')
        lx = (fx + tx) / 2
        ly = min(fy, ty) - 10 if fy == ty else fy + 16
        svg_parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" fill="#fbbf24" font-size="12" font-weight="bold">{html.escape(ent["name"])}</text>')

    # FOV Wedges
    for c_str, cam in fp["cameras"].items():
        cx, cy, r = cam["x"], cam["y"], cam["radius"]
        yaw, fov = cam["yaw_deg"], cam["fov_deg"]
        a1 = math.radians(yaw - fov / 2.0)
        a2 = math.radians(yaw + fov / 2.0)
        x1, y1 = cx + r * math.cos(a1), cy + r * math.sin(a1)
        x2, y2 = cx + r * math.cos(a2), cy + r * math.sin(a2)
        d = f"M {cx} {cy} L {x1:.1f} {y1:.1f} A {r} {r} 0 0 1 {x2:.1f} {y2:.1f} Z"
        svg_parts.append(
            f'<path id="fov-{c_str}" class="topo-fov" d="{d}" fill="{cam["color"]}" fill-opacity="0.18" '
            f'stroke="{cam["color"]}" stroke-opacity="0.45" stroke-width="1.5"/>'
        )

    # Edges
    for edge in topo_data["edge_stats"]:
        u, v = edge["cam_a"], edge["cam_b"]
        ca, cb = fp["cameras"][str(u)], fp["cameras"][str(v)]
        mx, my = (ca["x"] + cb["x"]) / 2, (ca["y"] + cb["y"]) / 2
        svg_parts.append(
            f'<line class="topo-edge" data-u="{u}" data-v="{v}" x1="{ca["x"]}" y1="{ca["y"]}" x2="{cb["x"]}" y2="{cb["y"]}" '
            f'stroke="#94a3b8" stroke-width="2" stroke-opacity="0.65"/>'
        )
        svg_parts.append(
            f'<rect x="{mx-15:.1f}" y="{my-10:.1f}" width="30" height="20" rx="4" fill="#0f131d" stroke="#334155"/>'
            f'<text x="{mx:.1f}" y="{my+4:.1f}" text-anchor="middle" fill="#93c5fd" font-size="11" font-weight="bold">{edge["consecutive_transitions"]}</text>'
        )

    # Camera Nodes
    cam_btns = []
    cam_info_js = {}
    vit_pc = vit_ho.get("per_camera", {})
    for c_str in sorted(fp["cameras"].keys(), key=int):
        cam = fp["cameras"][c_str]
        cx, cy = cam["x"], cam["y"]
        svg_parts.append(
            f'<g class="topo-node" id="node-{c_str}" onclick="selectTopoCam({c_str})" style="cursor:pointer;">'
            f'<circle cx="{cx}" cy="{cy}" r="19" fill="{cam["color"]}" stroke="#ffffff" stroke-width="2.5"/>'
            f'<text x="{cx}" y="{cy+5}" text-anchor="middle" fill="#0b0e14" font-size="13" font-weight="bold">C{c_str}</text>'
            f'</g>'
        )
        cam_btns.append(f'<button class="cam-pill-btn" id="cbtn-{c_str}" onclick="selectTopoCam({c_str})">C{c_str}</button>')
        nbrs = adj[c_str]
        g_cands = total_tracklets_sum - cam_counts.get(c_str, 0)
        n_cands = sum(cam_counts.get(str(n), 0) for n in nbrs)
        pc_entry = vit_pc.get(c_str, {})
        cam_info_js[c_str] = {
            "id": int(c_str),
            "zone": cam["zone"],
            "color": cam["color"],
            "neighbors": nbrs,
            "global_cands": g_cands,
            "nbr_cands": n_cands,
            "saved_pct": round(100.0 * (1.0 - n_cands / g_cands), 1) if g_cands else 0.0,
            "transitions": pc_entry.get("transitions", 0),
            "vit_global_r1": pc_entry.get("global_r1", 0.0),
            "vit_topo_r1": pc_entry.get("topo_r1", 0.0),
        }

    svg_floorplan = f"""
    <svg viewBox="0 0 {fp['canvas_width']} {fp['canvas_height']}" style="width:100%;height:auto;background:#0f131d;border-radius:10px;border:1px solid #2b3245;">
      <defs>
        <marker id="arrowAmber" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
          <path d="M0,0 L0,6 L7,3 z" fill="#fbbf24"/>
        </marker>
      </defs>
      {''.join(svg_parts)}
    </svg>
    """

    # Handoff comparison table rows
    handoff_rows = []
    for te in topo_evals:
        st = te["stats"]
        ho = te["next_camera_handoff"]
        lat = te["latency"]
        mname = format_model_name(te["model_id"], st)
        g, t = ho["global"], ho["topology_1hop"]
        handoff_rows.append(
            f"""
            <tr>
              <td style="text-align:left"><b>{html.escape(mname)}</b><br/><span class="tiny">Blind Global Search</span></td>
              <td>{g['avg_candidates']}</td><td>0%</td><td>{lat['global_us_per_query']} &mu;s/q</td>
              <td>{g['rank1']:.2f}%</td><td>{g['rank5']:.2f}%</td><td>{g['rank10']:.2f}%</td><td>{g['mrr']:.2f}%</td>
            </tr>
            <tr class="best-cell">
              <td style="text-align:left"><b>{html.escape(mname)}</b><br/><span class="tiny">+ Topology 1-Hop</span></td>
              <td><b>{t['avg_candidates']}</b></td><td><b>-{t['search_saved_pct']:.1f}%</b></td><td><b>{lat['one_hop_us_per_query']} &mu;s/q</b> ({lat['one_hop_speedup_x']}x)</td>
              <td><b>{t['rank1']:.2f}%</b> ({t['rank1']-g['rank1']:+.2f}%)</td>
              <td><b>{t['rank5']:.2f}%</b> ({t['rank5']-g['rank5']:+.2f}%)</td>
              <td><b>{t['rank10']:.2f}%</b> ({t['rank10']-g['rank10']:+.2f}%)</td>
              <td><b>{t['mrr']:.2f}%</b> ({t['mrr']-g['mrr']:+.2f}%)</td>
            </tr>
            """
        )

    # Tiered fallback threshold sweep (show key thresholds across all models)
    sweep_rows = []
    for te in topo_evals:
        mname = format_model_name(te["model_id"], te["stats"])
        rec_tau = (te.get("recommended_operating_point") or {}).get("tau", 0.95)
        for row in te["tiered_fallback_sweep"]:
            if row["tau"] not in (0.0, 0.80, 0.84, 0.88, 0.90, 0.92, 0.94, 0.95) and row["tau"] != rec_tau:
                continue
            hl = " style='background:rgba(96,165,250,0.14)'" if row["tau"] == rec_tau else ""
            sweep_rows.append(
                f"<tr{hl}><td style='text-align:left'><b>{html.escape(mname)}</b></td>"
                f"<td><code>{row['tau']:.2f}</code>{' (optimal)' if row['tau'] == rec_tau else ''}</td><td>{row['local_resolved_pct']:.1f}%</td>"
                f"<td>{row['avg_candidates']} / {row['global_avg_candidates']}</td>"
                f"<td class='green'><b>-{row['search_saved_pct']:.1f}%</b></td>"
                f"<td><b>{row['rank1']:.2f}%</b></td><td>{row['rank5']:.2f}%</td><td>{row['rank10']:.2f}%</td><td>{row['mAP']:.2f}%</td></tr>"
            )

    # Visual Topology Rescue cards (top 2 from each model)
    rescue_cards = []
    for te in topo_evals:
        mname = format_model_name(te["model_id"], te["stats"])
        for rc in te["next_camera_handoff"]["rescue_cases"][:2]:
            q = rc["query"]
            gw = rc["global_top1_wrong"]
            tm = rc["topo_top1_match"]
            q_uri = crop_to_data_uri(os.path.join(crops_dir, q["rep_crop"]), max_h=150)
            g_uri = crop_to_data_uri(os.path.join(crops_dir, gw["rep_crop"]), max_h=150)
            t_uri = crop_to_data_uri(os.path.join(crops_dir, tm["rep_crop"]), max_h=150)
            rescue_cards.append(
                f"""
                <div class="section-card">
                  <div class="case-head">
                    <div>
                      <h3>{html.escape(mname)} — Subject {rc['subject_id']:03d} (Cam {rc['from_cam']} &#8594; Cam {rc['to_cam']})</h3>
                      <p class="muted">Valid 1-hop neighbors of Cam {rc['from_cam']}: <code>{rc['neighbors']}</code> · Search pruned from <b>{rc['global_candidates']} &#8594; {rc['topo_candidates']}</b> tracklets (<b>-{rc['saved_pct']}%</b>)</p>
                    </div>
                    <div class="pill pill-green">Global Rank #{rc['global_rank_of_true']} &#8594; Topology Rank #1</div>
                  </div>
                  <div class="retrieval-row">
                    <div class="query-card">
                      <div class="badge query">QUERY</div>
                      <img src="{q_uri}" alt="Query"/>
                      <div class="g-meta"><b>Sub {q['subject_id']:03d}</b> · Cam {q['camera_id']}<div class="score">{q['num_frames']} frames</div></div>
                    </div>
                    <div class="arrow-col">&#10132;</div>
                    <div class="gallery-card wrong" style="width:170px">
                      <div class="badge wrong">GLOBAL #1 WRONG</div>
                      <img src="{g_uri}" alt="Wrong"/>
                      <div class="g-meta"><b>Sub {gw['subject_id']:03d}</b> · Cam {gw['camera_id']} <span style="color:#ef5350">(Unreachable)</span><div class="score">sim: <code>{gw['score']:.4f}</code></div></div>
                    </div>
                    <div class="gallery-card match" style="width:170px">
                      <div class="badge match">TOPO #1 MATCH</div>
                      <img src="{t_uri}" alt="Match"/>
                      <div class="g-meta"><b>Sub {tm['subject_id']:03d}</b> · Cam {tm['camera_id']} <span style="color:#2ecc71">(1-Hop Neighbor)</span><div class="score">sim: <code>{tm['score']:.4f}</code></div></div>
                    </div>
                  </div>
                </div>
                """
            )

    return f"""
      <div class="kpi-grid">
        <div class="kpi"><div class="muted">Figure-3 Edge Coverage</div><div class="kpi-val blue">{val['one_hop_coverage_pct']:.2f}%</div><div class="muted">{val['one_hop_captured']} / {val['total_consecutive_transitions']} real transitions follow 1-hop links</div></div>
        <div class="kpi"><div class="muted">Search Pool Reduction</div><div class="kpi-val green">-{vit_ho['topology_1hop']['search_saved_pct']:.1f}%</div><div class="muted">{vit_ho['global']['avg_candidates']:.0f} &#8594; {vit_ho['topology_1hop']['avg_candidates']:.0f} tracklets searched per handoff</div></div>
        <div class="kpi"><div class="muted">Handoff Rank-1 Gain (ViT)</div><div class="kpi-val green">{r1_gain:+.2f}%</div><div class="muted">{vit_ho['global']['rank1']:.2f}% &#8594; {vit_ho['topology_1hop']['rank1']:.2f}% ({vit_ho['rescue_count']} queries rescued!)</div></div>
        <div class="kpi"><div class="muted">Tiered Fallback R1 (&tau;=0.95)</div><div class="kpi-val amber">{vit_t95['rank1']:.2f}%</div><div class="muted">1-Hop First &#8594; Global Fallback (-{vit_t95['search_saved_pct']:.1f}% search)</div></div>
      </div>

      <div class="section-card">
        <h2>1. Interactive Camera Network Topology (Bialkowski et al. 2012, Fig. 3)</h2>
        <p class="muted">Click any camera node (<code>C1–C8</code>) or button below to inspect its reachable 1-hop neighbors, candidate reduction, and handoff accuracy.</p>
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 14px 0;">{''.join(cam_btns)}</div>
        <div class="grid-2" style="align-items:start;">
          <div>{svg_floorplan}</div>
          <div class="section-card" style="background:#111520;margin:0;" id="topo-inspector"></div>
        </div>
      </div>

      <div class="section-card">
        <h2>2. Global vs Topology-Aware Search — Next-Camera Handoff ({vit_ho['total_transitions']} Real Transitions)</h2>
        <p class="muted">Finding the exact next camera a person walks into after leaving Camera X (falls back to global if non-1-hop).</p>
        <table>
          <thead><tr><th>Model &amp; Mode</th><th>Avg Gallery</th><th>Saved</th><th>Search Latency</th><th>Rank-1</th><th>Rank-5</th><th>Rank-10</th><th>MRR</th></tr></thead>
          <tbody>{''.join(handoff_rows)}</tbody>
        </table>
      </div>

      <div class="section-card">
        <h2>3. Tiered Search: Search 1-Hop Neighbors First &#8594; Global Fallback if Confidence &lt; &tau;</h2>
        <p class="muted">Evaluated on all <code>786</code> valid cross-camera tracklets. Row highlighted at <code>&tau; = 0.95</code> preserves or beats Global Rank-1 while resolving 51% of ViT-B-16 queries locally.</p>
        <table>
          <thead><tr><th>Model</th><th>Threshold &tau;</th><th>Resolved Locally</th><th>Avg Candidates</th><th>Search Saved</th><th>Rank-1</th><th>Rank-5</th><th>Rank-10</th><th>mAP</th></tr></thead>
          <tbody>{''.join(sweep_rows)}</tbody>
        </table>
      </div>

      <h2>4. Real 'Topology Rescue' Proofs (Unreachable Distractor Pruned &#8594; True Neighbor Match Found)</h2>
      {''.join(rescue_cards)}

      <script>
      const TOPO_INFO = {json.dumps(cam_info_js)};
      function selectTopoCam(camId) {{
        const c = String(camId);
        const info = TOPO_INFO[c];
        if (!info) return;
        const nbrSet = new Set(info.neighbors.map(String));
        document.querySelectorAll('.cam-pill-btn').forEach(b => b.classList.remove('active'));
        document.getElementById('cbtn-' + c)?.classList.add('active');

        document.querySelectorAll('.topo-node circle').forEach(el => {{
          const id = el.parentElement.id.replace('node-', '');
          if (id === c) {{ el.setAttribute('stroke', '#ffffff'); el.setAttribute('stroke-width', '4'); el.setAttribute('opacity', '1'); }}
          else if (nbrSet.has(id)) {{ el.setAttribute('stroke', '#2ecc71'); el.setAttribute('stroke-width', '3.5'); el.setAttribute('opacity', '1'); }}
          else {{ el.setAttribute('stroke', '#475569'); el.setAttribute('stroke-width', '1.5'); el.setAttribute('opacity', '0.35'); }}
        }});
        document.querySelectorAll('.topo-fov').forEach(el => {{
          const id = el.id.replace('fov-', '');
          el.setAttribute('fill-opacity', id === c ? '0.36' : (nbrSet.has(id) ? '0.22' : '0.05'));
          el.setAttribute('stroke-opacity', (id === c || nbrSet.has(id)) ? '0.8' : '0.15');
        }});
        document.querySelectorAll('.topo-edge').forEach(el => {{
          const u = el.getAttribute('data-u'), v = el.getAttribute('data-v');
          const active = (u === c && nbrSet.has(v)) || (v === c && nbrSet.has(u));
          el.setAttribute('stroke', active ? '#2ecc71' : '#475569');
          el.setAttribute('stroke-width', active ? '4' : '1.5');
          el.setAttribute('stroke-opacity', active ? '1' : '0.25');
        }});

        const nbrBadges = info.neighbors.map(n => `<span class="pill pill-green" style="margin-right:6px;">Cam ${{n}}</span>`).join('');
        document.getElementById('topo-inspector').innerHTML = `
          <h3 style="color:${{info.color}}">Camera ${{info.id}} — ${{info.zone}}</h3>
          <p class="muted">1-Hop Adjacency Array: <code>C${{info.id}} = [${{info.neighbors.join(', ')}}]</code></p>
          <div style="margin:10px 0 14px 0;">${{nbrBadges}}</div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:12px;">
            <div class="kpi" style="padding:10px;"><div class="muted">Global Gallery</div><div style="font-size:22px;font-weight:700">${{info.global_cands}}</div></div>
            <div class="kpi" style="padding:10px;"><div class="muted">1-Hop Topology Gallery</div><div style="font-size:22px;font-weight:700;color:#2ecc71">${{info.nbr_cands}} (-${{info.saved_pct}}%)</div></div>
          </div>
          <div class="math-box" style="margin:0;">
            <b>ViT-B-16 Next-Cam Handoff (${{info.transitions}} exits from C${{info.id}}):</b><br/>
            Blind Global Rank-1: <b>${{info.vit_global_r1}}%</b> &#8594; Topology 1-Hop Rank-1: <b class="green">${{info.vit_topo_r1}}%</b>
          </div>
        `;
      }}
      selectTopoCam(4);
      </script>
    """


def generate_multi_model_html(bundles, out_html, crops_dir, topo_data=None, topo_evals=None):
    """Render self-contained tabbed HTML comparing all models + detailed per-model tabs."""
    show_compare = len(bundles) >= 2
    has_topo = bool(topo_data and topo_evals)
    tabs = []
    panes = []

    if show_compare:
        tabs.append('<button class="tab-btn active" onclick="openTab(\'compare\', this)">Compare All Models</button>')
        panes.append(f'<div id="tab-compare" class="tab-pane active">{build_compare_pane_html(bundles)}</div>')

    if has_topo:
        is_active = not show_compare
        tabs.append(
            f'<button class="tab-btn{" active" if is_active else ""}" '
            f'onclick="openTab(\'topology\', this)">Topology-Aware Search</button>'
        )
        panes.append(
            f'<div id="tab-topology" class="tab-pane{" active" if is_active else ""}">'
            f'{build_topology_pane_html(topo_data, topo_evals, crops_dir)}</div>'
        )

    for idx, b in enumerate(bundles):
        is_active = (not show_compare) and (not has_topo) and (idx == 0)
        tid = html.escape(b["model_id"])
        lbl = html.escape(b["display_name"])
        tabs.append(
            f'<button class="tab-btn{" active" if is_active else ""}" '
            f'onclick="openTab(\'{tid}\', this)">{lbl}</button>'
        )
        panes.append(
            f'<div id="tab-{tid}" class="tab-pane{" active" if is_active else ""}">'
            f'{build_model_pane_html(b, crops_dir)}</div>'
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>ReID-360 Visual Benchmark &amp; Score Explainer</title>
<style>
  body {{ margin:0; padding:24px; background:#0f1117; color:#e6eaf5; font-family:'Segoe UI',Arial,sans-serif; line-height:1.45; }}
  .container {{ max-width:1480px; margin:0 auto; }}
  h1,h2,h3 {{ margin:0 0 8px 0; }}
  .muted {{ color:#9aa4bd; font-size:13px; }}
  code {{ background:#222838; padding:1px 5px; border-radius:4px; color:#93c5fd; font-family:Consolas,monospace; }}
  .tab-bar {{ display:flex; gap:10px; flex-wrap:wrap; margin:16px 0 20px 0; border-bottom:1px solid #2b3245; padding-bottom:12px; }}
  .tab-btn {{ background:#171b26; color:#cbd5e1; border:1px solid #2b3245; padding:9px 18px; border-radius:8px; cursor:pointer; font-size:14px; font-weight:600; }}
  .tab-btn:hover {{ background:#1f2536; }}
  .tab-btn.active {{ background:#2563eb; color:#fff; border-color:#3b82f6; }}
  .cam-pill-btn {{ background:#11141d; color:#cbd5e1; border:1px solid #2b3245; padding:6px 14px; border-radius:20px; cursor:pointer; font-size:13px; font-weight:600; }}
  .cam-pill-btn:hover {{ background:#1f2536; }}
  .cam-pill-btn.active {{ background:#10b981; color:#0b0e14; border-color:#34d399; }}
  .tab-pane {{ display:none; }}
  .tab-pane.active {{ display:block; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:14px; margin:18px 0; }}
  .kpi {{ background:#171b26; border:1px solid #2b3245; border-radius:10px; padding:14px 16px; }}
  .kpi-val {{ font-size:30px; font-weight:700; margin:4px 0; }}
  .green {{ color:#2ecc71; }} .blue {{ color:#60a5fa; }} .amber {{ color:#fbbf24; }}
  .explain-note {{ background:#151d2e; border-left:4px solid #60a5fa; padding:12px 16px; border-radius:6px; margin-bottom:20px; font-size:14px; }}
  .section-card {{ background:#171b26; border:1px solid #2b3245; border-radius:12px; padding:18px; margin-bottom:20px; }}
  .pipeline-row {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-top:14px; }}
  .pipe-card {{ background:#11141d; border:1px solid #2c3448; border-radius:8px; padding:8px; width:132px; text-align:center; }}
  .pipe-card img {{ height:130px; max-width:100%; object-fit:contain; border-radius:4px; }}
  .pipe-meta {{ font-size:11px; margin:6px 0; color:#cbd5e1; }}
  .pool-box {{ background:#1b2336; border:2px solid #60a5fa; border-radius:10px; padding:14px; min-width:210px; text-align:center; }}
  .pooled-card {{ background:#11141d; border:2px solid #60a5fa; border-radius:10px; padding:12px; display:flex; gap:14px; align-items:center; flex:1; min-width:290px; }}
  .pooled-card img {{ height:148px; border-radius:6px; }}
  .case-head {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; gap:12px; flex-wrap:wrap; }}
  .pill {{ padding:5px 12px; border-radius:20px; font-weight:600; font-size:13px; }}
  .pill-green {{ background:rgba(46,204,113,0.16); color:#2ecc71; border:1px solid #2ecc71; }}
  .pill-amber {{ background:rgba(251,191,36,0.16); color:#fbbf24; border:1px solid #fbbf24; }}
  .retrieval-row {{ display:flex; align-items:center; gap:12px; overflow-x:auto; padding-bottom:6px; }}
  .query-card, .gallery-card {{ position:relative; background:#11141d; border-radius:8px; padding:8px; width:146px; flex-shrink:0; text-align:center; }}
  .query-card {{ border:3px solid #60a5fa; }}
  .gallery-card.match {{ border:3px solid #2ecc71; }}
  .gallery-card.wrong {{ border:3px solid #ef5350; }}
  .query-card img, .gallery-card img {{ height:140px; max-width:100%; object-fit:contain; border-radius:4px; margin-top:16px; }}
  .badge {{ position:absolute; top:6px; left:6px; font-size:10px; font-weight:700; padding:2px 7px; border-radius:4px; color:#0b0e14; }}
  .badge.query {{ background:#60a5fa; }} .badge.match {{ background:#2ecc71; }} .badge.wrong {{ background:#ef5350; color:#fff; }}
  .g-meta {{ font-size:12px; margin:6px 0; }}
  .score {{ font-size:11px; color:#9aa4bd; }}
  .arrow-col {{ font-size:26px; color:#60a5fa; padding:0 4px; }}
  .gallery-strip {{ display:flex; gap:10px; }}
  .math-box {{ margin-top:12px; background:#111520; border:1px solid #2a3142; border-radius:8px; padding:10px 14px; font-size:13px; color:#cbd5e1; }}
  .grid-2 {{ display:grid; grid-template-columns:1fr 1.2fr; gap:18px; }}
  @media (max-width:1100px) {{ .grid-2 {{ grid-template-columns:1fr; }} }}
  .cam-row {{ display:grid; grid-template-columns:115px 1fr 1fr; gap:10px; align-items:center; margin:8px 0; }}
  .cmp-bar-grid {{ display:grid; grid-template-columns:95px 1fr; gap:8px 12px; align-items:center; }}
  .cam-lbl {{ font-size:13px; font-weight:600; }}
  .bar-wrap {{ background:#10131b; border-radius:6px; height:24px; overflow:hidden; }}
  .bar-r1 {{ background:linear-gradient(90deg, #2563eb, #2ecc71); height:100%; font-size:11px; font-weight:700; color:#fff; display:flex; align-items:center; padding-left:8px; white-space:nowrap; }}
  .bar-map {{ background:linear-gradient(90deg, #b45309, #fbbf24); height:100%; font-size:11px; font-weight:700; color:#111; display:flex; align-items:center; padding-left:8px; white-space:nowrap; }}
  .bar-fps {{ background:linear-gradient(90deg, #0284c7, #38bdf8); height:100%; font-size:11px; font-weight:700; color:#0b0e14; display:flex; align-items:center; padding-left:8px; white-space:nowrap; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; text-align:center; }}
  th, td {{ border:1px solid #2b3245; padding:7px 6px; }}
  th {{ background:#12151e; color:#cbd5e1; }}
  .cmp-table td, .cmp-table th {{ padding:9px 8px; font-size:13px; }}
  .best-cell {{ background:rgba(46, 204, 113, 0.16); color:#4ade80; }}
  .self-cell {{ background:#11141d; color:#64748b; }}
  .tiny {{ font-size:10px; color:#cbd5e1; }}
</style>
</head>
<body>
<div class="container">
  <h1>ReID-360 Cross-Camera Feature Extractor Benchmark</h1>
  <p class="muted">SAIVT-SoftBio (8 Cameras, 152 Subjects, 33,419 YOLO26l crops &#8594; 787 tracklets, 786 valid queries)</p>
  <div class="tab-bar">{''.join(tabs)}</div>
  {''.join(panes)}
</div>
<script>
function openTab(id, btn) {{
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
}}
</script>
</body>
</html>
"""

    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(doc)


def main():
    parser = argparse.ArgumentParser(description="Generate visual explainer HTML and PNG artboard.")
    parser.add_argument("--emb_dir", default=DEFAULT_EMB_DIR, help="Target model embeddings directory for PNG")
    parser.add_argument("--crops_dir", default=DEFAULT_CROPS_DIR, help="YOLO26l crops directory")
    parser.add_argument("--leaderboard", default=DEFAULT_LEADERBOARD, help="Path to results_leaderboard.json")
    parser.add_argument("--topo_json", default=DEFAULT_TOPO_JSON, help="Path to saivt_topology.json")
    parser.add_argument("--topo_board", default=DEFAULT_TOPO_BOARD, help="Path to topology_leaderboard.json")
    parser.add_argument("--out_html", default=DEFAULT_OUT_HTML, help="Output HTML path")
    parser.add_argument("--out_png", default=DEFAULT_OUT_PNG, help="Output PNG artboard path")
    args = parser.parse_args()

    target_bundle = load_model_bundle(args.emb_dir)
    generate_png_artboard(target_bundle, args.crops_dir, args.out_png)
    print(f"Generated PNG artboard: {args.out_png}")

    bundles = []
    seen_ids = set()
    if os.path.isfile(args.leaderboard):
        with open(args.leaderboard, "r", encoding="utf-8") as f:
            board = json.load(f)
        for mid, entry in board.get("models", {}).items():
            eval_path = entry.get("eval_path", "")
            emb_dir = os.path.dirname(os.path.join(REPO_ROOT, eval_path)) if eval_path else ""
            if emb_dir and os.path.isfile(os.path.join(emb_dir, "eval_results.json")):
                b = load_model_bundle(emb_dir)
                bundles.append(b)
                seen_ids.add(b["model_id"])

    if target_bundle["model_id"] not in seen_ids:
        bundles.append(target_bundle)

    topo_data = None
    topo_evals = []
    if os.path.isfile(args.topo_json) and os.path.isfile(args.topo_board):
        with open(args.topo_json, "r", encoding="utf-8") as f:
            topo_data = json.load(f)
        with open(args.topo_board, "r", encoding="utf-8") as f:
            tboard = json.load(f)
        for mid, entry in tboard.get("models", {}).items():
            tp = os.path.join(REPO_ROOT, entry.get("eval_path", ""))
            if os.path.isfile(tp):
                with open(tp, "r", encoding="utf-8") as f:
                    topo_evals.append(json.load(f))

    generate_multi_model_html(bundles, args.out_html, args.crops_dir, topo_data=topo_data, topo_evals=topo_evals)
    print(f"Generated HTML explainer ({len(bundles)} model(s), topo={len(topo_evals)}): {args.out_html}")
    for title, _, q in target_bundle["cases"]:
        print(f"  - {title}: Sub {q['subject_id']:03d} Cam {q['camera_id']} | AP={q['ap']}% | R1={q['rank1_hit']}")


if __name__ == "__main__":
    main()
