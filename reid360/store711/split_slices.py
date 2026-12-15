"""Lossless 3-Slice Video Splitter for 711 Super Store Team Annotation.

STRICT NON-DESTRUCTIVE POLICY:
  - Reads ONLY from `F:\\711_organized\\videos\\` (never modifies originals).
  - Uses `ffmpeg -c copy` (lossless stream copy, zero quality loss, ~30-60s total).
  - Writes a tiny `slice_meta.json` into each slice folder so `config.py` and
    `extractor.py` automatically map local clip timestamps back to real store
    clock (`20:00:00 -> 22:00:00`).

Slices:
  - slice_1_abdullah : 0m - 42m  (20:00:00 -> 20:42:00)  [core 0-40m + 2m tail]
  - slice_2_taha     : 38m - 82m (20:38:00 -> 21:22:00)  [2m head + core 40-80m + 2m tail]
  - slice_3_arham    : 78m - 120m (21:18:00 -> 22:00:00) [2m head + core 80-120m]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

from .config import (
    SLICE_PRESETS,
    SLICES_EXPORT_ROOT,
    VIDEOS_DIR,
    fmt_store_clock,
    load_camera_catalog,
)


def split_slice(slice_name: str, src_videos_dir: str, out_root: str) -> None:
    preset = SLICE_PRESETS[slice_name]
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg not found on PATH.")

    start_sec = int(preset["start_sec"])
    dur_sec = int(preset["duration_sec"])
    out_dir = os.path.join(out_root, slice_name)
    os.makedirs(out_dir, exist_ok=True)

    cams = load_camera_catalog(slice_name="slice_30m", videos_dir=src_videos_dir)
    print(
        f"\n=== Splitting {slice_name} ({fmt_store_clock(start_sec)} -> {fmt_store_clock(start_sec + dur_sec)}) ==="
    )
    print(f"Destination: {out_dir}")

    t0 = time.perf_counter()
    copied = 0
    for c in cams:
        src = c["video_path"]
        if not src or not os.path.isfile(src):
            print(f"  [MISS] {c['cam_id']}: source video not found")
            continue
        dst = os.path.join(out_dir, os.path.basename(src))
        if os.path.isfile(dst) and os.path.getsize(dst) > 100_000:
            print(f"  [SKIP] {os.path.basename(dst)} already exists")
            copied += 1
            continue
        cmd = [
            ff, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", str(start_sec),
            "-i", src,
            "-t", str(dur_sec),
            "-map", "0:v:0",
            "-an",
            "-c:v", "copy",
            "-avoid_negative_ts", "make_zero",
            dst,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            print(f"  [ERR ] {c['cam_id']}: {res.stderr.decode('utf-8', 'ignore')[:200]}")
            continue
        sz_mb = os.path.getsize(dst) / (1024 * 1024)
        print(f"  [OK  ] {os.path.basename(dst)} ({sz_mb:.1f} MB)")
        copied += 1

    meta = {
        "slice_name": slice_name,
        "owner": preset["owner"],
        "branch": preset["branch"],
        "video_start_sec": start_sec,
        "duration_sec": dur_sec,
        "core_start_sec": preset["core_start_sec"],
        "core_end_sec": preset["core_end_sec"],
        "store_window": f"{fmt_store_clock(start_sec)} -> {fmt_store_clock(start_sec + dur_sec)}",
        "cameras_exported": copied,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(os.path.join(out_dir, "slice_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"Done {slice_name}: {copied} videos in {elapsed:.1f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description="Create lossless 40-min team video slices (read-only on F:\\711_organized)")
    parser.add_argument(
        "--slices",
        default="slice_1_abdullah,slice_2_taha,slice_3_arham",
        help="Comma-separated slices to export",
    )
    parser.add_argument("--src-videos", default=VIDEOS_DIR, help="Read-only source 2-hr videos dir")
    parser.add_argument("--out-root", default=SLICES_EXPORT_ROOT, help="Export root folder")
    args = parser.parse_args()

    for s in [x.strip() for x in args.slices.split(",") if x.strip()]:
        if s not in SLICE_PRESETS:
            print(f"Unknown slice preset: {s}")
            return 1
        split_slice(s, args.src_videos, args.out_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
