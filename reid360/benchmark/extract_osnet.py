#!/usr/bin/env python3
"""
extract_osnet.py - Extract 512-D frame and tracklet embeddings using OSNet
(osnet_ibn_x1_0 or osnet_ain_x1_0, MSMT17 weights) on YOLO26l person crops,
while profiling GPU speed & VRAM under identical benchmark conditions.
"""

import argparse
import collections
import csv
import importlib.util
import json
import os
import time

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TORCHREID_MODELS_DIR = os.path.join(REPO_ROOT, "Repos", "deep-person-reid", "torchreid", "models")

VARIANT_FILES = {
    "osnet_ibn_x1_0": ("osnet.py", "osnet_ibn_x1_0"),
    "osnet_ain_x1_0": ("osnet_ain.py", "osnet_ain_x1_0"),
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


def build_osnet_model(variant, weights_path):
    """Load OSNet model directly from deep-person-reid model file and load MSMT17 weights."""
    file_name, fn_name = VARIANT_FILES[variant]
    mod_path = os.path.join(TORCHREID_MODELS_DIR, file_name)
    if not os.path.isfile(mod_path):
        raise FileNotFoundError(f"OSNet module file not found: {mod_path}")

    spec = importlib.util.spec_from_file_location(f"torchreid_{variant}", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    builder = getattr(mod, fn_name)
    model = builder(num_classes=1041, pretrained=False, loss="softmax")

    raw_ckpt = torch.load(weights_path, map_location="cpu")
    state_dict = raw_ckpt["state_dict"] if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt else raw_ckpt

    model_dict = model.state_dict()
    matched = {}
    discarded = []
    ckpt_total_params = 0
    for k, v in state_dict.items():
        clean_k = k[7:] if k.startswith("module.") else k
        if hasattr(v, "numel"):
            ckpt_total_params += v.numel()
        if clean_k in model_dict and model_dict[clean_k].size() == v.size():
            matched[clean_k] = v
        else:
            discarded.append(clean_k)

    non_cls_keys = [k for k in model_dict.keys() if not k.startswith("classifier.")]
    missing_backbone = [k for k in non_cls_keys if k not in matched]
    if missing_backbone:
        raise RuntimeError(f"Missing backbone keys when loading {weights_path}: {missing_backbone[:10]}")

    model_dict.update(matched)
    model.load_state_dict(model_dict)
    print(f"Loaded {len(matched)}/{len(model_dict)} state_dict tensors from {weights_path} (discarded: {discarded})")
    return model, ckpt_total_params


def main():
    parser = argparse.ArgumentParser(description="Extract OSNet embeddings on YOLO26l crops.")
    parser.add_argument(
        "--variant",
        required=True,
        choices=sorted(VARIANT_FILES.keys()),
        help="OSNet variant name",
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
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required but torch.cuda.is_available() is False.")
    if not os.path.isfile(args.weights):
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    print(f"Loading OSNet ({args.variant}) from {args.weights} ...")
    model, ckpt_total_params = build_osnet_model(args.variant, args.weights)
    model.eval().cuda()

    visual_params = sum(
        p.numel() for name, p in model.named_parameters() if not name.startswith("classifier.")
    )
    total_params = visual_params + sum(
        p.numel() for name, p in model.named_parameters() if name.startswith("classifier.")
    )
    # Use exact checkpoint total params if classifier in checkpoint had combineall classes
    reported_total_params = max(total_params, ckpt_total_params)
    ckpt_mb = os.path.getsize(args.weights) / (1024 * 1024)

    rows = load_matched_rows(args.meta_csv, args.crops_dir)
    print(f"Loaded {len(rows)} matched crops from {args.meta_csv}")

    input_size = [256, 128]
    transform = T.Compose([
        T.Resize(input_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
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
    dummy = torch.zeros((args.batch_size, 3, input_size[0], input_size[1]), dtype=torch.float32, device="cuda:0")
    with torch.no_grad():
        _ = model(dummy)
    del dummy
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)

    wall_start = time.perf_counter()
    pure_gpu_sec = 0.0
    chunks = []

    with torch.no_grad():
        for imgs in tqdm(loader, desc=f"OSNet {args.variant}"):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            x = imgs.cuda(non_blocking=True)
            feat = model(x)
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
        "family": "OSNet",
        "variant": args.variant,
        "weights": os.path.basename(args.weights),
        "gpu_name": torch.cuda.get_device_name(0),
        "batch_size": args.batch_size,
        "input_size": input_size,
        "embedding_dim": int(frame_embs.shape[1]),
        "total_params_M": round(reported_total_params / 1e6, 2),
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
