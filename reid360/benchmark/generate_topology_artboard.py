#!/usr/bin/env python3
"""
generate_topology_artboard.py - Generates a presentation-grade PNG artboard
visualizing the SAIVT-SoftBio Figure-3 camera floorplan topology, Global vs
Topology-Aware search gains, and real Topology Rescue crop examples.
"""

import argparse
import json
import math
import os

from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_TOPO_JSON = os.path.join(REPO_ROOT, "reid360", "benchmark", "saivt_topology.json")
DEFAULT_TOPO_BOARD = os.path.join(REPO_ROOT, "reid360", "benchmark", "topology_leaderboard.json")
DEFAULT_CROPS_DIR = os.path.join(REPO_ROOT, "reid360", "benchmark", "yolo26l_crops")
DEFAULT_OUT_PNG = os.path.join(REPO_ROOT, "reid360", "benchmark", "topology_artboard.png")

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


def format_model_name(te):
    st = te.get("stats", {})
    fam = st.get("family", "")
    var = st.get("variant", "")
    v_disp = VARIANT_DISPLAY.get(var, var)
    return f"{fam} {v_disp}".strip() or te.get("model_id", "Model")


def load_font(size=14, bold=False, mono=False):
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


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def fit_crop_box(img_path, box_w, box_h, bg=(22, 25, 34)):
    canvas = Image.new("RGB", (box_w, box_h), bg)
    if not img_path or not os.path.isfile(img_path):
        return canvas
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        iw, ih = im.size
        scale = min(box_w / iw, box_h / ih)
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas.paste(resized, ((box_w - nw) // 2, (box_h - nh) // 2))
    return canvas


def draw_floorplan(base_img, topo_data, box_x, box_y, box_w, box_h):
    """Draw the Figure-3 architectural floorplan with translucent FOV cones & graph edges."""
    fp = topo_data["floorplan"]
    sx = (box_w - 40) / fp["canvas_width"]
    sy = (box_h - 140) / fp["canvas_height"]
    scale = min(sx, sy)
    ox = box_x + (box_w - fp["canvas_width"] * scale) / 2
    oy = box_y + 52

    def pt(x, y):
        return (int(round(ox + x * scale)), int(round(oy + y * scale)))

    f_h2 = load_font(18, bold=True)
    f_body = load_font(13, bold=False)
    f_bold = load_font(13, bold=True)
    f_small = load_font(11, bold=False)
    f_mono = load_font(12, bold=True, mono=True)

    # Create RGBA overlay for translucent FOV wedges
    overlay = Image.new("RGBA", base_img.size, (0, 0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)

    bx1, by1, bx2, by2 = fp["building_rect"]
    p1, p2 = pt(bx1, by1), pt(bx2, by2)
    ov_draw.rectangle([p1[0], p1[1], p2[0], p2[1]], fill=(30, 36, 50, 220), outline=(140, 155, 185, 255), width=2)

    ex1, ey1, ex2, ey2 = fp["elevators_rect"]
    ep1, ep2 = pt(ex1, ey1), pt(ex2, ey2)
    ov_draw.rectangle([ep1[0], ep1[1], ep2[0], ep2[1]], fill=(20, 24, 34, 255), outline=(110, 125, 155, 255), width=2)

    # Draw FOV cones
    for c_str, cam in fp["cameras"].items():
        rgb = hex_to_rgb(cam["color"])
        cx, cy = pt(cam["x"], cam["y"])
        r = cam["radius"] * scale
        yaw = cam["yaw_deg"]
        half_fov = cam["fov_deg"] / 2.0
        pts = [(cx, cy)]
        for step in range(21):
            ang = math.radians(yaw - half_fov + (cam["fov_deg"] * step / 20.0))
            pts.append((int(round(cx + r * math.cos(ang))), int(round(cy + r * math.sin(ang)))))
        ov_draw.polygon(pts, fill=rgb + (58,), outline=rgb + (185,))

    base_img.paste(Image.alpha_composite(base_img.convert("RGBA"), overlay).convert("RGB"))
    draw = ImageDraw.Draw(base_img)

    draw.text((box_x + 18, box_y + 12), "1. SAIVT-SoftBio Physical Topology (from Bialkowski et al. Fig. 3)", fill=(240, 244, 252), font=f_h2)
    draw.text((box_x + 18, box_y + 36), "8 Cameras, 3 Building Entrances, 1-Hop Physical Connections (Edge labels = real transitions)", fill=(160, 170, 192), font=f_body)

    # Elevators label
    draw.text((ep1[0] + 16, (ep1[1] + ep2[1]) // 2 - 8), "Elevators", fill=(160, 170, 192), font=f_bold)

    # Entrance arrows
    for ent in fp["entrances"]:
        a = pt(ent["from"][0], ent["from"][1])
        b = pt(ent["to"][0], ent["to"][1])
        draw.line([a, b], fill=(251, 191, 36), width=3)
        draw.ellipse([b[0] - 4, b[1] - 4, b[0] + 4, b[1] + 4], fill=(251, 191, 36))
        lx = min(a[0], b[0]) - 8
        ly = min(a[1], b[1]) - 18
        draw.text((lx, ly), ent["name"], fill=(251, 191, 36), font=f_small)

    # Draw adjacency edges with real transition counts
    for edge in topo_data["edge_stats"]:
        ca = fp["cameras"][str(edge["cam_a"])]
        cb = fp["cameras"][str(edge["cam_b"])]
        pa = pt(ca["x"], ca["y"])
        pb = pt(cb["x"], cb["y"])
        draw.line([pa, pb], fill=(220, 230, 248), width=2)
        mx = (pa[0] + pb[0]) // 2
        my = (pa[1] + pb[1]) // 2
        cnt = edge["consecutive_transitions"]
        draw.rectangle([mx - 14, my - 9, mx + 14, my + 9], fill=(17, 20, 28), outline=(75, 85, 110), width=1)
        draw.text((mx - (10 if cnt >= 100 else 7), my - 6), str(cnt), fill=(147, 197, 253), font=f_small)

    # Draw camera nodes
    for c_str, cam in fp["cameras"].items():
        rgb = hex_to_rgb(cam["color"])
        cx, cy = pt(cam["x"], cam["y"])
        r_node = 15
        draw.ellipse([cx - r_node, cy - r_node, cx + r_node, cy + r_node], fill=rgb, outline=(255, 255, 255), width=2)
        draw.text((cx - 8, cy - 8), f"C{c_str}", fill=(10, 14, 22), font=f_bold)

    # Adjacency array box at bottom of floorplan panel
    ay = box_y + box_h - 86
    draw.rectangle([box_x + 18, ay, box_x + box_w - 18, box_y + box_h - 14], fill=(17, 20, 28), outline=(52, 58, 76), width=1)
    draw.text((box_x + 28, ay + 6), "1-Hop Adjacency Array (Camera -> Physically Reachable Neighbors):", fill=(96, 165, 250), font=f_bold)
    adj = topo_data["adjacency"]
    col1 = "   ".join([f"C{c}: {adj[str(c)]}" for c in range(1, 5)])
    col2 = "   ".join([f"C{c}: {adj[str(c)]}" for c in range(5, 9)])
    draw.text((box_x + 28, ay + 28), col1, fill=(225, 232, 245), font=f_mono)
    draw.text((box_x + 28, ay + 48), col2, fill=(225, 232, 245), font=f_mono)


def draw_comparison_charts(draw, topo_evals, box_x, box_y, box_w, box_h):
    """Draw Global vs Topology-Aware accuracy, candidate reduction, and latency bars."""
    f_h2 = load_font(18, bold=True)
    f_body = load_font(13, bold=False)
    f_bold = load_font(13, bold=True)
    f_small = load_font(11, bold=False)

    text_main = (240, 244, 252)
    text_muted = (160, 170, 192)
    slate = (110, 122, 148)
    green = (46, 204, 113)
    blue = (96, 165, 250)
    amber = (251, 191, 36)

    draw.text((box_x + 18, box_y + 12), "2. Global Search vs Topology-Aware Search (Accuracy, Candidates, Speed)", fill=text_main, font=f_h2)
    draw.text((box_x + 18, box_y + 36), "Gray = Blind Global Search (all 7 other cameras)   |   Green/Blue = Topology 1-Hop Search", fill=text_muted, font=f_body)

    cy = box_y + 66
    n_models = max(1, len(topo_evals))
    avail_h = box_h - 78
    gap = 8
    sec_h = min(192, (avail_h - gap * (n_models - 1)) // n_models)
    compact = sec_h < 130
    bar_x = box_x + 150
    bar_max_w = box_w - 270

    for idx, te in enumerate(topo_evals):
        ho = te["next_camera_handoff"]
        op = te.get("recommended_operating_point") or te["recommended_tau_0_95"]
        lat = te["latency"]
        name = format_model_name(te)

        draw.rectangle([box_x + 18, cy, box_x + box_w - 18, cy + sec_h], fill=(17, 20, 28), outline=(52, 58, 76), width=1)
        if sec_h < 75:
            # Ultra-clean 8-model layout: Left = Model + Tiered/Speed, Right = Global vs Topo Rank-1 paired bar + R5 summary
            draw.text((box_x + 26, cy + 5), name, fill=blue, font=f_bold)
            draw.text(
                (box_x + 26, cy + 24),
                f"{lat['one_hop_us_per_query']:.0f}us | Tier({op['tau']:.2f}): {op['rank1']:.1f}%",
                fill=amber,
                font=f_small,
            )
            bx = box_x + 235
            bmw = box_w - 430
            g_r1, t_r1 = ho["global"]["rank1"], ho["topology_1hop"]["rank1"]
            g_r5, t_r5 = ho["global"]["rank5"], ho["topology_1hop"]["rank5"]
            gw = max(6, int(round(bmw * g_r1 / 100.0)))
            tw = max(6, int(round(bmw * t_r1 / 100.0)))
            draw.rectangle([bx, cy + 8, bx + gw, cy + 19], fill=slate)
            draw.text((bx + gw + 8, cy + 6), f"Global R1: {g_r1:.2f}% (R5: {g_r5:.1f}%)", fill=text_muted, font=f_small)
            draw.rectangle([bx, cy + 23, bx + tw, cy + 34], fill=green)
            draw.text(
                (bx + tw + 8, cy + 21),
                f"Topo R1: {t_r1:.2f}% ({t_r1 - g_r1:+.2f}%) | R5: {t_r5:.1f}%",
                fill=green,
                font=f_small,
            )
            cy += sec_h + gap
            continue

        draw.text((box_x + 28, cy + 7), f"{name}  —  Next-Cam Handoff ({ho['total_transitions']} transitions)", fill=blue, font=f_bold)
        draw.text(
            (box_x + 28, cy + 25),
            f"Cands: {ho['global']['avg_candidates']:.0f}->{ho['topology_1hop']['avg_candidates']:.0f} (-{ho['topology_1hop']['search_saved_pct']:.1f}%)  |  "
            f"Speed: {lat['global_us_per_query']:.0f}->{lat['one_hop_us_per_query']:.0f} us ({lat['one_hop_speedup_x']}x)  |  "
            f"Tiered({op['tau']:.2f}): {op['rank1']:.2f}% R1 (-{op['search_saved_pct']:.1f}%)",
            fill=amber,
            font=f_small,
        )

        if compact:
            metrics = [
                ("Rank-1", ho["global"]["rank1"], ho["topology_1hop"]["rank1"]),
                ("Rank-5", ho["global"]["rank5"], ho["topology_1hop"]["rank5"]),
            ]
            my = cy + 45
            step_y = 26
            bh = 9
        else:
            metrics = [
                ("Rank-1", ho["global"]["rank1"], ho["topology_1hop"]["rank1"]),
                ("Rank-5", ho["global"]["rank5"], ho["topology_1hop"]["rank5"]),
                ("Rank-10", ho["global"]["rank10"], ho["topology_1hop"]["rank10"]),
                ("MRR", ho["global"]["mrr"], ho["topology_1hop"]["mrr"]),
            ]
            my = cy + 52
            step_y = 33
            bh = 11

        for m_lbl, g_val, t_val in metrics:
            draw.text((box_x + 30, my + 2), m_lbl, fill=text_main, font=f_bold if not compact else f_small)
            gw = max(6, int(round(bar_max_w * g_val / 100.0)))
            draw.rectangle([bar_x, my, bar_x + gw, my + bh], fill=slate)
            draw.text((bar_x + gw + 8, my - 2), f"Global {g_val:.2f}%", fill=text_muted, font=f_small)
            tw = max(6, int(round(bar_max_w * t_val / 100.0)))
            draw.rectangle([bar_x, my + bh + 2, bar_x + tw, my + 2 * bh + 2], fill=green)
            delta = t_val - g_val
            draw.text((bar_x + tw + 8, my + bh), f"Topo {t_val:.2f}% ({delta:+.2f}%)", fill=green, font=f_small)
            my += step_y

        cy += sec_h + gap


def main():
    parser = argparse.ArgumentParser(description="Generate Topology-Aware Search PNG artboard.")
    parser.add_argument("--topo_json", default=DEFAULT_TOPO_JSON)
    parser.add_argument("--topo_board", default=DEFAULT_TOPO_BOARD)
    parser.add_argument("--crops_dir", default=DEFAULT_CROPS_DIR)
    parser.add_argument("--out_png", default=DEFAULT_OUT_PNG)
    args = parser.parse_args()

    with open(args.topo_json, "r", encoding="utf-8") as f:
        topo_data = json.load(f)
    with open(args.topo_board, "r", encoding="utf-8") as f:
        board = json.load(f)

    topo_evals = []
    for mid, entry in board["models"].items():
        p = os.path.join(REPO_ROOT, entry["eval_path"])
        with open(p, "r", encoding="utf-8") as f:
            topo_evals.append(json.load(f))

    W, H = 1680, 1340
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

    val = topo_data["validation"]
    vit_eval = next((e for e in topo_evals if e["model_id"] == "clipreid_vit_b_16"), topo_evals[0])
    vit_ho = vit_eval["next_camera_handoff"]
    vit_t95 = vit_eval["recommended_tau_0_95"]
    r1_gain = vit_ho["topology_1hop"]["rank1"] - vit_ho["global"]["rank1"]

    # Header
    draw.rectangle([20, 16, W - 20, 108], fill=card_bg, outline=border_col, width=2)
    draw.text((38, 28), "SAIVT-SoftBio Camera Topology & Topology-Aware Search", fill=text_main, font=f_title)
    draw.text(
        (38, 66),
        "Figure-3 Floorplan Adjacency (Bialkowski et al. 2012)  |  1-Hop Local Search First -> Global Fallback",
        fill=text_muted,
        font=f_sub,
    )

    kpis = [
        ("1-Hop Coverage", f"{val['one_hop_coverage_pct']:.1f}%", blue),
        ("Search Saved", f"-{vit_ho['topology_1hop']['search_saved_pct']:.1f}%", green),
        ("Handoff R1 Gain", f"{r1_gain:+.2f}%", green),
        ("Tiered R1 (t=0.95)", f"{vit_t95['rank1']:.2f}%", amber),
    ]
    px = W - 610
    for lbl, val_str, col in kpis:
        draw.rectangle([px, 28, px + 138, 96], fill=(18, 21, 29), outline=col, width=2)
        draw.text((px + 12, 36), lbl, fill=text_muted, font=f_small)
        draw.text((px + 12, 54), val_str, fill=col, font=f_h2)
        px += 146

    # Middle Left & Right Panels
    my = 124
    mh = 495
    lw = 795
    rx = 20 + lw + 14
    rw = W - 20 - rx
    draw.rectangle([20, my, 20 + lw, my + mh], fill=card_bg, outline=border_col, width=2)
    draw.rectangle([rx, my, rx + rw, my + mh], fill=card_bg, outline=border_col, width=2)

    draw_floorplan(canvas, topo_data, 20, my, lw, mh)
    draw = ImageDraw.Draw(canvas)
    draw_comparison_charts(draw, topo_evals, rx, my, rw, mh)

    # Bottom Band: Real Topology Rescue Visual Proof Rows
    by = my + mh + 16
    draw.text((24, by), "3. Real 'Topology Rescue' Examples (Blind Global Search Fooled by Unreachable Look-Alikes -> Topology Locks Onto True Neighbor Match)", fill=text_main, font=f_h2)
    by += 32

    row_h = 310
    showcase_evals = [topo_evals[0]]
    if len(topo_evals) > 1:
        showcase_evals.append(topo_evals[-1])
    for te in showcase_evals:
        ho = te["next_camera_handoff"]
        name = format_model_name(te)
        if not ho["rescue_cases"]:
            continue
        rc = ho["rescue_cases"][0]

        draw.rectangle([20, by, W - 20, by + row_h], fill=card_bg, outline=border_col, width=2)
        draw.text(
            (38, by + 12),
            f"{name}  |  Subject {rc['subject_id']:03d}: Cam {rc['from_cam']} -> True Next Cam {rc['to_cam']}   "
            f"(Valid Neighbors: {rc['neighbors']})",
            fill=blue,
            font=f_h2,
        )
        draw.text(
            (38, by + 38),
            f"Blind Global searched {rc['global_candidates']} tracklets & ranked the true person #{rc['global_rank_of_true']}   |   "
            f"Topology searched only {rc['topo_candidates']} neighbor tracklets (-{rc['saved_pct']}%) & found them at Rank #1!",
            fill=amber,
            font=f_body,
        )

        # 3 large comparison cards: Query | Global #1 WRONG | Topology #1 MATCH
        cy = by + 68
        cw, ch = 128, 190

        # Query
        qx = 42
        q_img = fit_crop_box(os.path.join(args.crops_dir, rc["query"]["rep_crop"]), cw, ch)
        canvas.paste(q_img, (qx, cy))
        draw.rectangle([qx, cy, qx + cw, cy + ch], outline=blue, width=3)
        draw.rectangle([qx, cy, qx + 76, cy + 20], fill=blue)
        draw.text((qx + 6, cy + 3), "QUERY", fill=(10, 14, 22), font=f_small)
        draw.text((qx + cw + 14, cy + 16), f"Subject {rc['subject_id']:03d}", fill=text_main, font=f_h2)
        draw.text((qx + cw + 14, cy + 44), f"Seen in Camera {rc['from_cam']}", fill=text_muted, font=f_bold)
        draw.text((qx + cw + 14, cy + 68), f"Tracklet: {rc['query']['num_frames']} frames", fill=text_muted, font=f_body)
        draw.text((qx + cw + 14, cy + 96), f"1-Hop Neighbors:", fill=blue, font=f_bold)
        draw.text((qx + cw + 14, cy + 116), f"Cams {rc['neighbors']}", fill=text_main, font=f_bold)

        # Global #1 WRONG
        gx = 540
        g_info = rc["global_top1_wrong"]
        g_img = fit_crop_box(os.path.join(args.crops_dir, g_info["rep_crop"]), cw, ch)
        canvas.paste(g_img, (gx, cy))
        draw.rectangle([gx, cy, gx + cw, cy + ch], outline=red, width=4)
        draw.rectangle([gx, cy, gx + 118, cy + 20], fill=red)
        draw.text((gx + 5, cy + 3), "GLOBAL #1 WRONG", fill=(255, 255, 255), font=f_small)
        draw.text((gx + cw + 14, cy + 16), f"Wrong: Subject {g_info['subject_id']:03d}", fill=red, font=f_h2)
        draw.text((gx + cw + 14, cy + 44), f"Camera {g_info['camera_id']} (Unreachable!)", fill=text_main, font=f_bold)
        draw.text((gx + cw + 14, cy + 68), f"Cosine Sim: {g_info['score']:.4f}", fill=text_muted, font=f_body)
        draw.text((gx + cw + 14, cy + 96), f"Searched: {rc['global_candidates']} tracklets", fill=text_muted, font=f_body)
        draw.text((gx + cw + 14, cy + 120), f"True match pushed to Rank #{rc['global_rank_of_true']}", fill=red, font=f_bold)

        # Topology #1 MATCH
        tx = 1100
        t_info = rc["topo_top1_match"]
        t_img = fit_crop_box(os.path.join(args.crops_dir, t_info["rep_crop"]), cw, ch)
        canvas.paste(t_img, (tx, cy))
        draw.rectangle([tx, cy, tx + cw, cy + ch], outline=green, width=4)
        draw.rectangle([tx, cy, tx + 112, cy + 20], fill=green)
        draw.text((tx + 5, cy + 3), "TOPO #1 MATCH", fill=(10, 14, 22), font=f_small)
        draw.text((tx + cw + 14, cy + 16), f"Match: Subject {t_info['subject_id']:03d}", fill=green, font=f_h2)
        draw.text((tx + cw + 14, cy + 44), f"Camera {t_info['camera_id']} (1-Hop Neighbor!)", fill=text_main, font=f_bold)
        draw.text((tx + cw + 14, cy + 68), f"Cosine Sim: {t_info['score']:.4f}", fill=text_muted, font=f_body)
        draw.text((tx + cw + 14, cy + 96), f"Searched: {rc['topo_candidates']} tracklets (-{rc['saved_pct']}%)", fill=green, font=f_bold)
        draw.text((tx + cw + 14, cy + 120), f"Unreachable distractor pruned!", fill=green, font=f_bold)

        by += row_h + 14

    draw.text(
        (24, H - 28),
        "SAIVT-SoftBio Figure-3 Physical Topology  |  Open visual_explainer.html -> 'Topology-Aware Search' tab for interactive camera floorplan & threshold sweep",
        fill=text_muted,
        font=f_body,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_png)), exist_ok=True)
    canvas.save(args.out_png, format="PNG")
    print(f"Generated topology artboard: {args.out_png}")


if __name__ == "__main__":
    main()
