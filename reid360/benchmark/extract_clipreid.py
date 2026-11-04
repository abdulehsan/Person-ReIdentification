#!/usr/bin/env python3
"""
extract_clipreid.py - Extract frame and tracklet embeddings using CLIP-ReID
(ViT-B-16 or RN50) on YOLO26l person crops, while profiling GPU speed & VRAM.
"""

import argparse
import collections
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLIP_REID_ROOT = os.path.join(REPO_ROOT, "Repos", "CLIP-ReID")

VARIANT_CONFIGS = {
    "vit_b_16": os.path.join(CLIP_REID_ROOT, "configs", "person", "vit_clipreid.yml"),
    "vit_b_16_sie_olp": os.path.join(CLIP_REID_ROOT, "configs", "person", "vit_clipreid.yml"),
    "rn50": os.path.join(CLIP_REID_ROOT, "configs", "person", "cnn_clipreid.yml"),
}


class CropDataset(Dataset):
    """Dataset of detected person crop images."""

    def __init__(self, rows, crops_dir, transform):
        self.rows = rows
        self.crops_dir = crops_dir
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        img_path = os.path.join(self.crops_dir, row["crop_file"])
        with Image.open(img_path) as im:
            img = self.transform(im.convert("RGB"))
        return img


def l2_normalize_rows(arr):
    """L2-normalize a 2D float32 numpy array row-wise."""
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


def load_matched_rows(meta_csv, crops_dir):
    """Load matched crop rows sorted deterministically by (subject_id, camera_id, frame_id)."""
    rows = []
    with open(meta_csv, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["matched"]) != 1:
                continue
            crop_file = r["crop_file"]
            crop_path = os.path.join(crops_dir, crop_file)
            if not os.path.isfile(crop_path):
                raise FileNotFoundError(f"Missing crop file: {crop_path}")
            rows.append(
                {
                    "subject_id": int(r["subject_id"]),
                    "camera_id": int(r["camera_id"]),
                    "frame_id": int(r["frame_id"]),
                    "crop_file": crop_file,
                }
            )
    rows.sort(key=lambda x: (x["subject_id"], x["camera_id"], x["frame_id"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Extract CLIP-ReID embeddings on YOLO26l crops.")
    parser.add_argument(
        "--variant",
        required=True,
        choices=sorted(VARIANT_CONFIGS.keys()),
        help="CLIP-ReID variant config",
    )
    parser.add_argument("--weights", required=True, help="Path to MSMT17 checkpoint .pth")
    parser.add_argument(
        "--crops_dir",
        default=os.path.join(REPO_ROOT, "reid360", "benchmark", "yolo26l_crops"),
        help="Directory of cropped person images",
    )
    parser.add_argument(
        "--meta_csv",
        default=os.path.join(REPO_ROOT, "reid360", "benchmark", "yolo26l_detections.csv"),
        help="Detections CSV produced by detect_yolo_crops.py",
    )
    parser.add_argument("--out_dir", required=True, help="Output directory for embeddings and stats")
    parser.add_argument("--batch_size", type=int, default=16, help="Inference batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--num_class", type=int, default=1041, help="Checkpoint num_class (MSMT17=1041)")
    parser.add_argument("--camera_num", type=int, default=15, help="Checkpoint camera_num (MSMT17=15)")
    parser.add_argument("--view_num", type=int, default=1, help="Checkpoint view_num")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required but torch.cuda.is_available() is False.")
    if not os.path.isfile(args.weights):
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    if CLIP_REID_ROOT not in sys.path:
        sys.path.insert(0, CLIP_REID_ROOT)
    from config import cfg
    from model.make_model_clipreid import make_model

    cfg_path = VARIANT_CONFIGS[args.variant]
    from yacs.config import CfgNode as CN
    with open(cfg_path, "r", encoding="utf-8") as f:
        file_cfg = CN.load_cfg(f)
    for k in [key for key, val in list(file_cfg.items()) if val is None]:
        del file_cfg[k]
    cfg.merge_from_other_cfg(file_cfg)
    extra_opts = [
        "DATASETS.NAMES", "msmt17",
        "TEST.WEIGHT", args.weights,
    ]
    if args.variant == "vit_b_16_sie_olp":
        extra_opts.extend([
            "MODEL.SIE_CAMERA", True,
            "MODEL.SIE_COE", 1.0,
            "MODEL.STRIDE_SIZE", [12, 12],
        ])
    cfg.merge_from_list(extra_opts)
    cfg.freeze()

    print(f"Loading CLIP-ReID ({args.variant}) from {args.weights} ...")
    model = make_model(cfg, num_class=args.num_class, camera_num=args.camera_num, view_num=args.view_num)
    model.load_param(cfg.TEST.WEIGHT)
    use_sie_cam = bool(getattr(cfg.MODEL, "SIE_CAMERA", False)) and hasattr(model, "cv_embed")
    if use_sie_cam:
        with torch.no_grad():
            model.cv_embed.data[:] = model.cv_embed.data.mean(dim=0, keepdim=True)
        print("Neutralized SIE camera embedding to mean across training cameras for unseen SAIVT cameras.")
    model.eval().cuda()

    total_params = sum(p.numel() for p in model.parameters())
    visual_params = (
        sum(p.numel() for p in model.image_encoder.parameters())
        + sum(p.numel() for p in model.bottleneck.parameters())
        + sum(p.numel() for p in model.bottleneck_proj.parameters())
        + (model.cv_embed.numel() if use_sie_cam else 0)
    )
    ckpt_mb = os.path.getsize(args.weights) / (1024 * 1024)

    rows = load_matched_rows(args.meta_csv, args.crops_dir)
    print(f"Loaded {len(rows)} matched crops from {args.meta_csv}")

    transform = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
    ])
    dataset = CropDataset(rows, args.crops_dir, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Warmup CUDA before timing & peak memory profiling
    h_in, w_in = cfg.INPUT.SIZE_TEST
    dummy = torch.zeros((args.batch_size, 3, h_in, w_in), dtype=torch.float32, device="cuda:0")
    dummy_cam = torch.zeros(args.batch_size, dtype=torch.long, device="cuda:0") if use_sie_cam else None
    with torch.no_grad():
        _ = model(dummy, cam_label=dummy_cam, view_label=None)
    del dummy, dummy_cam
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)

    wall_start = time.perf_counter()
    pure_gpu_sec = 0.0
    chunks = []

    with torch.no_grad():
        for imgs in tqdm(loader, desc=f"CLIP-ReID {args.variant}"):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            x = imgs.cuda(non_blocking=True)
            cam_lbl = torch.zeros(x.size(0), dtype=torch.long, device="cuda:0") if use_sie_cam else None
            feat = model(x, cam_label=cam_lbl, view_label=None)
            torch.cuda.synchronize()
            pure_gpu_sec += time.perf_counter() - t0
            chunks.append(feat.float().cpu().numpy())

    frame_embs = np.concatenate(chunks, axis=0).astype(np.float32)
    frame_embs = l2_normalize_rows(frame_embs)

    # Pool per (subject_id, camera_id) -> mean of L2-normalized frame embeddings -> L2-normalize
    groups = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        groups[(r["subject_id"], r["camera_id"])].append(idx)

    tracklet_keys = sorted(groups.keys())
    tracklet_embs = np.zeros((len(tracklet_keys), frame_embs.shape[1]), dtype=np.float32)
    tracklet_meta = []
    for t_idx, (pid, camid) in enumerate(tracklet_keys):
        idxs = groups[(pid, camid)]
        tracklet_embs[t_idx] = np.mean(frame_embs[idxs], axis=0)
        tracklet_meta.append((pid, camid, len(idxs)))
    tracklet_embs = l2_normalize_rows(tracklet_embs)

    total_wall_sec = time.perf_counter() - wall_start
    peak_alloc_mb = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
    peak_reserved_mb = torch.cuda.max_memory_reserved(0) / (1024 * 1024)

    if not np.isfinite(frame_embs).all() or not np.isfinite(tracklet_embs).all():
        raise ValueError("Non-finite values (NaN/Inf) detected in extracted embeddings.")

    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, "frame_embeddings.npy"), frame_embs)
    np.save(os.path.join(args.out_dir, "tracklet_embeddings.npy"), tracklet_embs)

    with open(os.path.join(args.out_dir, "frame_metadata.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject_id", "camera_id", "frame_id", "crop_file"])
        for r in rows:
            w.writerow([r["subject_id"], r["camera_id"], r["frame_id"], r["crop_file"]])

    with open(os.path.join(args.out_dir, "tracklet_metadata.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject_id", "camera_id", "num_frames"])
        w.writerows(tracklet_meta)

    n_frames = len(rows)
    n_subjects = len({pid for pid, _ in tracklet_keys})
    stats = {
        "family": "CLIP-ReID",
        "variant": args.variant,
        "weights": os.path.basename(args.weights),
        "gpu_name": torch.cuda.get_device_name(0),
        "batch_size": args.batch_size,
        "input_size": list(cfg.INPUT.SIZE_TEST),
        "embedding_dim": int(frame_embs.shape[1]),
        "total_params_M": round(total_params / 1e6, 2),
        "visual_params_M": round(visual_params / 1e6, 2),
        "checkpoint_MB": round(ckpt_mb, 2),
        "num_frames": n_frames,
        "num_tracklets": len(tracklet_keys),
        "num_subjects": n_subjects,
        "pure_gpu_infer_sec": round(pure_gpu_sec, 3),
        "total_wall_sec": round(total_wall_sec, 3),
        "ms_per_image_infer": round(1000.0 * pure_gpu_sec / n_frames, 3),
        "fps_infer": round(n_frames / pure_gpu_sec, 2) if pure_gpu_sec > 0 else 0.0,
        "fps_wall": round(n_frames / total_wall_sec, 2) if total_wall_sec > 0 else 0.0,
        "peak_vram_allocated_MB": round(peak_alloc_mb, 2),
        "peak_vram_reserved_MB": round(peak_reserved_mb, 2),
    }

    with open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Saved outputs to {args.out_dir}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
