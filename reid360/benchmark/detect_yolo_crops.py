#!/usr/bin/env python3
"""
detect_yolo_crops.py - Option A person detection for SAIVT-SoftBio benchmark.
Runs YOLO26l on SAIVT-SoftBio Uncontrolled frames and disambiguates multi-person
frames by selecting the YOLO person box with highest IoU against the target
subject's ground-truth XML ROI annotation.
"""

import argparse
import collections
import csv
import glob
import json
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from ultralytics import YOLO


FRAME_PATTERN = re.compile(r"^SAIVT-SBD-Cam0?([1-8])-(\d+)\.jpeg$", re.IGNORECASE)


def compute_iou(box_a, box_b):
    """Compute Intersection-over-Union for two (l, t, r, b) boxes."""
    la, ta, ra, ba = box_a
    lb, tb, rb, bb = box_b
    ix1 = max(la, lb)
    iy1 = max(ta, tb)
    ix2 = min(ra, rb)
    iy2 = min(ba, bb)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ra - la) * max(0.0, ba - ta)
    area_b = max(0.0, rb - lb) * max(0.0, bb - tb)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def parse_saivt_xml_groups(dataset_root):
    """Parse all *ROI.xml files into deterministic (pid, camid) -> sorted frame dict."""
    xml_files = sorted(glob.glob(os.path.join(dataset_root, "Subject*", "Camera*", "*ROI.xml")))
    if not xml_files:
        raise FileNotFoundError(f"No ROI XML files found under {dataset_root}")

    groups = collections.defaultdict(dict)
    for xf in xml_files:
        parts = os.path.normpath(xf).split(os.sep)
        pid = int(parts[-3].replace("Subject", ""))
        camid = int(parts[-2].replace("Camera", ""))
        folder = os.path.dirname(xf)

        tree = ET.parse(xf)
        for roi in tree.getroot().findall("ROI"):
            img_name = roi.get("image")
            m = FRAME_PATTERN.match(img_name)
            if not m:
                continue
            frame_num = int(m.group(2))
            box = (
                int(roi.get("l")),
                int(roi.get("t")),
                int(roi.get("r")),
                int(roi.get("b")),
            )
            img_path = os.path.join(folder, img_name)
            if os.path.isfile(img_path):
                groups[(pid, camid)][frame_num] = (img_path, box)
    return groups


def sample_records(groups, max_per_group=50):
    """Deterministically sample up to max_per_group evenly spaced frames per (pid, camid)."""
    records = []
    for (pid, camid), frames_dict in sorted(groups.items()):
        sorted_frames = sorted(frames_dict.keys())
        n_frames = len(sorted_frames)
        if max_per_group > 0 and n_frames > max_per_group:
            indices = [
                round(i * (n_frames - 1) / (max_per_group - 1))
                for i in range(max_per_group)
            ]
            selected = [sorted_frames[i] for i in indices]
        else:
            selected = sorted_frames

        for frame_num in selected:
            img_path, xml_box = frames_dict[frame_num]
            records.append(
                {
                    "subject_id": pid,
                    "camera_id": camid,
                    "frame_id": frame_num,
                    "img_path": img_path,
                    "xml_box": xml_box,
                }
            )
    return records


def select_sanity_records(groups):
    """Select 10 diverse frames across all 8 cameras, explicitly including Subject001/Camera03."""
    selected = []
    # 3 evenly spaced frames from Subject 1, Camera 3 (known multi-person scenes)
    s1c3 = groups.get((1, 3), {})
    if s1c3:
        frames = sorted(s1c3.keys())
        for frac in (0.15, 0.50, 0.85):
            fn = frames[int(frac * (len(frames) - 1))]
            img_path, xml_box = s1c3[fn]
            selected.append(
                {
                    "subject_id": 1,
                    "camera_id": 3,
                    "frame_id": fn,
                    "img_path": img_path,
                    "xml_box": xml_box,
                }
            )

    # 7 diverse frames covering Cameras 1, 2, 4, 5, 6, 7, 8 across different subjects
    preferred_pairs = [
        (1, 1),
        (5, 2),
        (12, 4),
        (25, 5),
        (40, 6),
        (60, 7),
        (80, 8),
    ]
    used_keys = {(r["subject_id"], r["camera_id"], r["frame_id"]) for r in selected}
    for pid_hint, camid in preferred_pairs:
        chosen = None
        if (pid_hint, camid) in groups and groups[(pid_hint, camid)]:
            chosen = (pid_hint, camid)
        else:
            for (p, c), fd in sorted(groups.items()):
                if c == camid and fd:
                    chosen = (p, c)
                    break
        if chosen is not None:
            fd = groups[chosen]
            frames = sorted(fd.keys())
            fn = frames[len(frames) // 2]
            if (chosen[0], chosen[1], fn) not in used_keys:
                img_path, xml_box = fd[fn]
                selected.append(
                    {
                        "subject_id": chosen[0],
                        "camera_id": chosen[1],
                        "frame_id": fn,
                        "img_path": img_path,
                        "xml_box": xml_box,
                    }
                )
                used_keys.add((chosen[0], chosen[1], fn))

    # Top up to 10 if any preferred camera was missing
    if len(selected) < 10:
        for (p, c), fd in sorted(groups.items()):
            if not fd:
                continue
            fn = sorted(fd.keys())[0]
            if (p, c, fn) not in used_keys:
                img_path, xml_box = fd[fn]
                selected.append(
                    {
                        "subject_id": p,
                        "camera_id": c,
                        "frame_id": fn,
                        "img_path": img_path,
                        "xml_box": xml_box,
                    }
                )
                used_keys.add((p, c, fn))
            if len(selected) == 10:
                break

    return selected[:10]


def load_yolo_model(weights_path):
    """Load YOLO model from weights_path (downloading to weights_path if missing) onto CUDA."""
    os.makedirs(os.path.dirname(os.path.abspath(weights_path)), exist_ok=True)
    if os.path.isfile(weights_path):
        model = YOLO(weights_path)
    else:
        model_name = os.path.basename(weights_path)
        model = YOLO(weights_path)
        # If ultralytics placed the downloaded file in CWD instead of weights_path, move it
        if not os.path.isfile(weights_path) and os.path.isfile(model_name):
            shutil.move(model_name, weights_path)
            model = YOLO(weights_path)
    model.to("cuda:0")
    return model


def draw_dashed_rect(draw, box, color, width=2, dash=8):
    """Draw a dashed rectangle on a PIL ImageDraw canvas."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    for x in range(x1, x2, dash * 2):
        draw.line([(x, y1), (min(x + dash, x2), y1)], fill=color, width=width)
        draw.line([(x, y2), (min(x + dash, x2), y2)], fill=color, width=width)
    for y in range(y1, y2, dash * 2):
        draw.line([(x1, y), (x1, min(y + dash, y2))], fill=color, width=width)
        draw.line([(x2, y), (x2, min(y + dash, y2))], fill=color, width=width)


def build_sanity_contact_sheet(vis_items, out_path):
    """Save a 2x5 annotated contact sheet of sanity test frames."""
    cell_w, cell_h = 458, 374
    header_h = 28
    legend_h = 36
    cols, rows = 5, 2
    pad = 8

    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = legend_h + rows * (cell_h + header_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    legend_text = (
        "YOLO26l + XML ROI Sanity Check  |  "
        "[GREEN] Ground-truth XML ROI   "
        "[RED] Selected YOLO26l Target   "
        "[YELLOW DASHED] Bystanders Ignored"
    )
    draw.text((pad, 10), legend_text, fill=(235, 235, 235), font=font)

    for idx, item in enumerate(vis_items[: cols * rows]):
        r_idx = idx // cols
        c_idx = idx % cols
        x0 = pad + c_idx * (cell_w + pad)
        y0 = legend_h + pad + r_idx * (cell_h + header_h + pad)

        img = Image.open(item["img_path"]).convert("RGB")
        iw, ih = img.size
        img_draw = ImageDraw.Draw(img)

        # Draw bystander boxes (yellow dashed)
        for b_idx, box in enumerate(item["all_boxes"]):
            if b_idx != item["best_idx"]:
                draw_dashed_rect(img_draw, box, (255, 215, 0), width=3, dash=8)

        # Draw XML ground truth ROI (green)
        xl, xt, xr, xb = item["xml_box"]
        xml_clamped = (max(0, xl), max(0, xt), min(iw, xr), min(ih, xb))
        img_draw.rectangle(xml_clamped, outline=(0, 230, 80), width=3)

        # Draw selected YOLO26l box (red)
        if item["matched"] and item["best_box"] is not None:
            img_draw.rectangle(item["best_box"], outline=(255, 50, 50), width=3)

        resized = img.resize((cell_w, cell_h), Image.Resampling.BILINEAR)
        canvas.paste(resized, (x0, y0 + header_h))

        status = (
            f"IoU:{item['iou']:.2f} conf:{item['conf']:.2f}"
            if item["matched"]
            else f"MISSED (maxIoU:{item['iou']:.2f})"
        )
        label = (
            f"S{item['subject_id']:03d} C{item['camera_id']} F{item['frame_id']} "
            f"| ppl:{item['num_yolo_persons']} | {status}"
        )
        draw.rectangle([x0, y0, x0 + cell_w, y0 + header_h], fill=(38, 40, 48))
        draw.text((x0 + 6, y0 + 8), label, fill=(255, 255, 255), font=font)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)


def main():
    parser = argparse.ArgumentParser(description="YOLO26l + XML ROI person crop extraction.")
    parser.add_argument(
        "--dataset_root",
        default=r"Datasets\SAIVT-SoftBio\Uncontrolled",
        help="Path to SAIVT-SoftBio Uncontrolled directory",
    )
    parser.add_argument(
        "--weights",
        default=r"weights\yolo26l.pt",
        help="Path to YOLO26l weights",
    )
    parser.add_argument(
        "--out_dir",
        default=r"reid360\benchmark\yolo26l_crops",
        help="Output directory for matched crops",
    )
    parser.add_argument(
        "--meta_csv",
        default=r"reid360\benchmark\yolo26l_detections.csv",
        help="CSV log of detection and IoU matching results",
    )
    parser.add_argument(
        "--stats_json",
        default=r"reid360\benchmark\yolo26l_stats.json",
        help="JSON summary of speed, VRAM, and detection metrics",
    )
    parser.add_argument(
        "--sanity_img",
        default=r"reid360\benchmark\sanity_yolo26l.jpg",
        help="Output contact sheet path for --sanity_test",
    )
    parser.add_argument("--max_per_group", type=int, default=50, help="Max frames per (pid, camid)")
    parser.add_argument("--batch_size", type=int, default=16, help="Inference batch size")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    parser.add_argument("--min_iou", type=float, default=0.30, help="Minimum IoU with XML ROI")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference size")
    parser.add_argument("--sanity_test", action="store_true", help="Run 10-frame GPU sanity test only")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required but torch.cuda.is_available() is False.")

    print(f"Parsing XML ROIs from {args.dataset_root} ...")
    groups = parse_saivt_xml_groups(args.dataset_root)

    if args.sanity_test:
        records = select_sanity_records(groups)
        print(f"[Sanity Test] Selected {len(records)} frames across cameras.")
    else:
        records = sample_records(groups, max_per_group=args.max_per_group)
        os.makedirs(args.out_dir, exist_ok=True)
        print(f"[Full Run] Sampled {len(records)} frames across {len(groups)} groups (cap={args.max_per_group}).")

    print(f"Loading YOLO model: {args.weights}")
    model = load_yolo_model(args.weights)
    ckpt_mb = os.path.getsize(args.weights) / (1024 * 1024) if os.path.isfile(args.weights) else 0.0
    total_params = sum(p.numel() for p in model.model.parameters())

    # Warmup GPU so CUDA/cuDNN initialization does not skew timing or peak stats
    dummy = np.zeros((576, 704, 3), dtype=np.uint8)
    with torch.no_grad():
        _ = model.predict(
            [dummy],
            classes=[0],
            conf=args.conf,
            imgsz=args.imgsz,
            device=0,
            verbose=False,
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)

    total_wall_start = time.perf_counter()
    pure_infer_sec = 0.0

    matched_count = 0
    missed_count = 0
    multi_person_frames = 0
    multi_person_matched = 0
    ious = []
    confs = []
    csv_rows = []
    vis_items = []

    for start in tqdm(range(0, len(records), args.batch_size), desc="YOLO26l"):
        batch_recs = records[start : start + args.batch_size]
        batch_imgs = [cv2.imread(r["img_path"]) for r in batch_recs]

        torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        with torch.no_grad():
            results = model.predict(
                batch_imgs,
                classes=[0],
                conf=args.conf,
                imgsz=args.imgsz,
                device=0,
                verbose=False,
            )
        torch.cuda.synchronize()
        pure_infer_sec += time.perf_counter() - t_inf0

        for rec, bgr_img, res in zip(batch_recs, batch_imgs, results):
            ih, iw = bgr_img.shape[:2]
            xl, xt, xr, xb = rec["xml_box"]
            xml_clamped = (
                max(0, min(iw, xl)),
                max(0, min(ih, xt)),
                max(0, min(iw, xr)),
                max(0, min(ih, xb)),
            )

            boxes_xyxy = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.empty((0, 4))
            boxes_conf = res.boxes.conf.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.empty((0,))
            n_persons = len(boxes_xyxy)
            if n_persons > 1:
                multi_person_frames += 1

            best_idx = -1
            best_iou = 0.0
            best_conf = 0.0
            best_box = None

            for idx, (box_arr, c_val) in enumerate(zip(boxes_xyxy, boxes_conf)):
                cand = (float(box_arr[0]), float(box_arr[1]), float(box_arr[2]), float(box_arr[3]))
                iou = compute_iou(cand, xml_clamped)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
                    best_conf = float(c_val)
                    best_box = cand

            matched = best_idx >= 0 and best_iou >= args.min_iou
            crop_filename = f"p{rec['subject_id']:03d}_c{rec['camera_id']}_{rec['frame_id']:04d}.jpg"

            if matched:
                bl = max(0, min(iw, int(round(best_box[0]))))
                bt = max(0, min(ih, int(round(best_box[1]))))
                br = max(0, min(iw, int(round(best_box[2]))))
                bb = max(0, min(ih, int(round(best_box[3]))))
                if br - bl < 2 or bb - bt < 2:
                    matched = False
                else:
                    matched_count += 1
                    if n_persons > 1:
                        multi_person_matched += 1
                    ious.append(best_iou)
                    confs.append(best_conf)
                    best_box = (bl, bt, br, bb)
                    if not args.sanity_test:
                        crop_bgr = bgr_img[bt:bb, bl:br]
                        cv2.imwrite(
                            os.path.join(args.out_dir, crop_filename),
                            crop_bgr,
                            [cv2.IMWRITE_JPEG_QUALITY, 95],
                        )
            if not matched:
                missed_count += 1

            csv_rows.append(
                [
                    rec["subject_id"],
                    rec["camera_id"],
                    rec["frame_id"],
                    crop_filename if matched else "",
                    int(matched),
                    n_persons,
                    round(best_iou, 4),
                    round(best_conf, 4) if matched else 0.0,
                    best_box[0] if matched else -1,
                    best_box[1] if matched else -1,
                    best_box[2] if matched else -1,
                    best_box[3] if matched else -1,
                    xml_clamped[0],
                    xml_clamped[1],
                    xml_clamped[2],
                    xml_clamped[3],
                ]
            )

            if args.sanity_test:
                vis_items.append(
                    {
                        **rec,
                        "all_boxes": boxes_xyxy.tolist(),
                        "best_idx": best_idx if matched else -1,
                        "best_box": best_box,
                        "iou": best_iou,
                        "conf": best_conf,
                        "matched": matched,
                        "num_yolo_persons": n_persons,
                    }
                )

    total_wall_sec = time.perf_counter() - total_wall_start
    peak_alloc_mb = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
    peak_reserved_mb = torch.cuda.max_memory_reserved(0) / (1024 * 1024)
    n_total = len(records)

    stats = {
        "mode": "sanity_test" if args.sanity_test else "full",
        "detector": os.path.basename(args.weights),
        "gpu_name": torch.cuda.get_device_name(0),
        "params_M": round(total_params / 1e6, 2),
        "checkpoint_MB": round(ckpt_mb, 2),
        "batch_size": args.batch_size,
        "imgsz": args.imgsz,
        "conf_threshold": args.conf,
        "min_iou": args.min_iou,
        "total_frames": n_total,
        "matched_frames": matched_count,
        "missed_frames": missed_count,
        "detection_rate_pct": round(100.0 * matched_count / n_total, 2) if n_total else 0.0,
        "multi_person_frames": multi_person_frames,
        "multi_person_matched": multi_person_matched,
        "avg_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "avg_conf": round(float(np.mean(confs)), 4) if confs else 0.0,
        "pure_infer_sec": round(pure_infer_sec, 3),
        "total_wall_sec": round(total_wall_sec, 3),
        "ms_per_image_infer": round(1000.0 * pure_infer_sec / n_total, 2) if n_total else 0.0,
        "fps_infer": round(n_total / pure_infer_sec, 2) if pure_infer_sec > 0 else 0.0,
        "fps_wall": round(n_total / total_wall_sec, 2) if total_wall_sec > 0 else 0.0,
        "peak_vram_allocated_MB": round(peak_alloc_mb, 2),
        "peak_vram_reserved_MB": round(peak_reserved_mb, 2),
    }

    if args.sanity_test:
        build_sanity_contact_sheet(vis_items, args.sanity_img)
        print(f"Saved sanity contact sheet to {args.sanity_img}")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(args.meta_csv)), exist_ok=True)
        with open(args.meta_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "subject_id",
                    "camera_id",
                    "frame_id",
                    "crop_file",
                    "matched",
                    "num_yolo_persons",
                    "iou",
                    "conf",
                    "yolo_l",
                    "yolo_t",
                    "yolo_r",
                    "yolo_b",
                    "xml_l",
                    "xml_t",
                    "xml_r",
                    "xml_b",
                ]
            )
            writer.writerows(csv_rows)
        with open(args.stats_json, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        print(f"Saved detection CSV to {args.meta_csv} and stats to {args.stats_json}")

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
