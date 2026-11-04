#!/usr/bin/env python3
"""
extract_transreid.py - Extract frame and tracklet embeddings using TransReID
(vit_base, vit_jpm_sie, or vit_ssl_ics with MSMT17 weights) on YOLO26l person
crops, while profiling GPU speed & VRAM under identical benchmark conditions.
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
TRANSREID_ROOT = os.path.join(REPO_ROOT, "Repos", "TransReID")
TRANSREID_SSL_ROOT = os.path.join(REPO_ROOT, "Repos", "TransReID-SSL", "transreid_pytorch")

VARIANT_SPECS = {
    "vit_base": {
        "repo_dir": TRANSREID_ROOT,
        "cfg_file": os.path.join(TRANSREID_ROOT, "configs", "MSMT17", "vit_base.yml"),
    },
    "vit_jpm_sie": {
        "repo_dir": TRANSREID_ROOT,
        "cfg_file": os.path.join(TRANSREID_ROOT, "configs", "MSMT17", "vit_transreid_stride.yml"),
    },
    "vit_ssl_ics": {
        "repo_dir": TRANSREID_SSL_ROOT,
        "cfg_file": os.path.join(TRANSREID_SSL_ROOT, "configs", "msmt17", "vit_base_ics_384.yml"),
    },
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
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


def load_matched_rows(meta_csv, crops_dir):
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


def load_transreid_checkpoint(model, weights_path):
    """Strictly load all non-classifier weights from a TransReID checkpoint."""
    raw = torch.load(weights_path, map_location="cpu")
    if isinstance(raw, dict):
        if "state_dict" in raw:
            raw = raw["state_dict"]
        elif "model" in raw:
            raw = raw["model"]

    model_dict = model.state_dict()
    matched = {}
    discarded = []
    for k, v in raw.items():
        clean_k = k[7:] if k.startswith("module.") else k
        if clean_k in model_dict and model_dict[clean_k].size() == v.size():
            matched[clean_k] = v
        else:
            discarded.append(clean_k)

    non_cls_keys = [
        k for k in model_dict.keys()
        if not k.startswith("classifier") and not k.startswith("base.fc.") and not k.startswith("base.head.")
    ]
    missing = [k for k in non_cls_keys if k not in matched]
    if missing:
        raise RuntimeError(f"Missing backbone keys in {weights_path}: {missing[:10]}")

    model_dict.update(matched)
    model.load_state_dict(model_dict)
    print(f"Loaded {len(matched)}/{len(model_dict)} state_dict tensors from {weights_path} (discarded: {discarded})")


def main():
    parser = argparse.ArgumentParser(description="Extract TransReID embeddings on YOLO26l crops.")
    parser.add_argument(
        "--variant",
        required=True,
        choices=sorted(VARIANT_SPECS.keys()),
        help="TransReID variant name",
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

    spec = VARIANT_SPECS[args.variant]
    repo_dir = spec["repo_dir"]
    cfg_path = spec["cfg_file"]
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    import collections.abc
    import types
    if "torch._six" not in sys.modules:
        six_mod = types.ModuleType("torch._six")
        six_mod.container_abcs = collections.abc
        six_mod.string_classes = (str, bytes)
        six_mod.int_classes = (int,)
        six_mod.FileNotFoundError = FileNotFoundError
        sys.modules["torch._six"] = six_mod

    from config import cfg
    from model.make_model import make_model
    from yacs.config import CfgNode as CN

    with open(cfg_path, "r", encoding="utf-8") as f:
        file_cfg = CN.load_cfg(f)
    for k in [key for key, val in list(file_cfg.items()) if val is None]:
        del file_cfg[k]
    cfg.merge_from_other_cfg(file_cfg)
    # Set PRETRAIN_CHOICE='none' so make_model does not look for local ImageNet/LUPerson path before load_param
    cfg.merge_from_list([
        "MODEL.PRETRAIN_CHOICE", "none",
        "TEST.WEIGHT", args.weights,
    ])
    cfg.freeze()

    print(f"Loading TransReID ({args.variant}) from {args.weights} ...")
    model = make_model(cfg, num_class=args.num_class, camera_num=args.camera_num, view_num=args.view_num)
    load_transreid_checkpoint(model, args.weights)

    use_sie_cam = bool(getattr(cfg.MODEL, "SIE_CAMERA", False)) and hasattr(model.base, "sie_embed")
    if use_sie_cam:
        with torch.no_grad():
            model.base.sie_embed.data[:] = model.base.sie_embed.data.mean(dim=0, keepdim=True)
        print("Neutralized SIE camera embedding to mean across training cameras for unseen SAIVT cameras.")

    model.eval().cuda()

    total_params = sum(p.numel() for p in model.parameters())
    visual_params = sum(
        p.numel()
        for name, p in model.named_parameters()
        if not name.startswith("classifier") and not name.startswith("base.fc.") and not name.startswith("base.head.")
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
        for imgs in tqdm(loader, desc=f"TransReID {args.variant}"):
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
        "family": "TransReID",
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
