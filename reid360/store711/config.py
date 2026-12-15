"""Configuration and portable path resolution for the 711 Super Store pipeline.

STRICT NON-DESTRUCTIVE POLICY:
  - F:\\711_organized\\ is strictly READ-ONLY (never modified).
  - Teammate machines do NOT need F:\\711_organized\\ — topology_v5.json is
    bundled in the repo and videos/outputs can live on any drive or under the
    gitignored `data/store711/` folder.
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_WEIGHTS = os.path.join(REPO_ROOT, "weights", "yolo26l.pt")
ANNOTATIONS_DIR = os.path.join(MODULE_DIR, "annotations")
BUNDLED_TOPOLOGY_V5 = os.path.join(MODULE_DIR, "topology_v5.json")

# Read-only source paths on Abdullah's Volume F: (optional on teammate PCs)
ORGANIZED_ROOT = r"F:\711_organized"
VIDEOS_DIR = os.path.join(ORGANIZED_ROOT, "videos")
FRAMES_DIR = os.path.join(ORGANIZED_ROOT, "frames")
MANIFEST_JSON = os.path.join(ORGANIZED_ROOT, "dataset_manifest.json")
TOPOLOGY_V5_JSON = (
    BUNDLED_TOPOLOGY_V5
    if os.path.isfile(BUNDLED_TOPOLOGY_V5)
    else os.path.join(ORGANIZED_ROOT, "topology", "store_topology_v5.json")
)
TOPOLOGY_V4_JSON = TOPOLOGY_V5_JSON  # Backwards-compat alias pointing to approved Rev 5.0

# Default local pipeline root (F:\711_pipeline if present, else gitignored data/store711/pipeline)
PIPELINE_ROOT = (
    r"F:\711_pipeline"
    if os.path.isdir(r"F:\711_pipeline")
    else os.path.join(REPO_ROOT, "data", "store711", "pipeline")
)
SLICES_EXPORT_ROOT = (
    r"F:\711_slices"
    if os.path.isdir("F:\\")
    else os.path.join(REPO_ROOT, "data", "store711", "slices")
)

DEFAULT_SLICE_NAME = os.environ.get("STORE711_SLICE", "slice_1_abdullah")
DEFAULT_DURATION_SEC = 2520  # 42 min (0-40m + 2m tail overlap)
DEFAULT_SAMPLE_FPS = 5.0     # Default 5 FPS with TrackTrack (CVPR 2025)

# Official 3-teammate 40-minute split (+ 2-min overlap buffers) + legacy 30m slice
SLICE_PRESETS: Dict[str, Dict] = {
    "slice_30m": {
        "slice_name": "slice_30m",
        "prefix": "S0",
        "owner": "abdullah",
        "branch": "feat/711-store-pipeline",
        "label": "Test 30-Min Slice (20:00–20:30)",
        "start_sec": 0,
        "duration_sec": 1800,
        "core_start_sec": 0,
        "core_end_sec": 1800,
        "default_fps": 2.0,
    },
    "slice_1_abdullah": {
        "slice_name": "slice_1_abdullah",
        "prefix": "S1",
        "owner": "abdullah",
        "branch": "gt/slice1-abdullah",
        "label": "Slice 1 · Abdullah (0–40m + 2m buffer: 20:00–20:42)",
        "start_sec": 0,
        "duration_sec": 2520,
        "core_start_sec": 0,
        "core_end_sec": 2400,
        "default_fps": 5.0,
    },
    "slice_2_taha": {
        "slice_name": "slice_2_taha",
        "prefix": "S2",
        "owner": "taha",
        "branch": "gt/slice2-taha",
        "label": "Slice 2 · Taha (40–80m ± 2m buffer: 20:38–21:22)",
        "start_sec": 2280,
        "duration_sec": 2640,
        "core_start_sec": 2400,
        "core_end_sec": 4800,
        "default_fps": 5.0,
    },
    "slice_3_arham": {
        "slice_name": "slice_3_arham",
        "prefix": "S3",
        "owner": "arham",
        "branch": "gt/slice3-arham",
        "label": "Slice 3 · Arham (80–120m + 2m buffer: 21:18–22:00)",
        "start_sec": 4680,
        "duration_sec": 2520,
        "core_start_sec": 4800,
        "core_end_sec": 7200,
        "default_fps": 5.0,
    },
}


def get_slice_preset(slice_name: str) -> Dict:
    if slice_name in SLICE_PRESETS:
        return dict(SLICE_PRESETS[slice_name])
    return {
        "slice_name": slice_name,
        "prefix": "SX",
        "owner": os.environ.get("STORE711_REVIEWER", "reviewer"),
        "branch": f"gt/{slice_name}",
        "label": f"Custom Slice ({slice_name})",
        "start_sec": 0,
        "duration_sec": 2520,
        "core_start_sec": 0,
        "core_end_sec": 2400,
        "default_fps": 5.0,
    }


def resolve_videos_dir(slice_name: str, explicit_dir: Optional[str] = None) -> Optional[str]:
    """Find the folder holding the 20 camera `.mp4` videos for `slice_name`."""
    candidates = [
        explicit_dir,
        os.environ.get("STORE711_VIDEOS_DIR"),
        os.path.join(REPO_ROOT, "data", "store711", slice_name, "videos"),
        os.path.join(REPO_ROOT, "data", "store711", slice_name),
        os.path.join(SLICES_EXPORT_ROOT, slice_name, "videos"),
        os.path.join(SLICES_EXPORT_ROOT, slice_name),
        VIDEOS_DIR,
    ]
    for cand in candidates:
        if cand and os.path.isdir(cand):
            mp4s = glob.glob(os.path.join(cand, "*.mp4"))
            if mp4s:
                return os.path.abspath(cand)
    return None


def get_slice_paths(
    slice_name: str = DEFAULT_SLICE_NAME,
    out_dir: Optional[str] = None,
) -> Dict[str, str]:
    """Return output directories/files for a pipeline slice (auto-creates dirs)."""
    env_out = out_dir or os.environ.get("STORE711_OUT_DIR")
    if env_out:
        base = os.path.abspath(env_out)
    else:
        base = os.path.join(PIPELINE_ROOT, slice_name)
    paths = {
        "base": base,
        "tracks_dir": os.path.join(base, "tracks"),
        "crops_dir": os.path.join(base, "crops"),
        "embeddings_dir": os.path.join(base, "embeddings"),
        "clusters_json": os.path.join(base, "clusters.json"),
        "verified_gt_json": os.path.join(base, "verified_gt.json"),
        "state_json": os.path.join(base, "pipeline_state.json"),
        "annotator_backups_dir": os.path.join(base, "annotator_backups"),
    }
    for k in ("base", "tracks_dir", "crops_dir", "embeddings_dir", "annotator_backups_dir"):
        os.makedirs(paths[k], exist_ok=True)
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)
    return paths


def load_topology_v4() -> Dict:
    """Load approved Rev 5.0 20-camera store topology JSON."""
    with open(TOPOLOGY_V5_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def _match_video_for_cam(videos_dir: Optional[str], cam_id: str) -> Optional[str]:
    if not videos_dir or not os.path.isdir(videos_dir):
        return None
    pat = re.compile(rf"^{re.escape(cam_id)}(?:[_.\-]|$)", re.IGNORECASE)
    for fn in sorted(os.listdir(videos_dir)):
        if fn.lower().endswith(".mp4") and pat.match(fn):
            return os.path.join(videos_dir, fn)
    return None


def load_slice_video_meta(videos_dir: Optional[str]) -> Dict:
    """Read optional `slice_meta.json` generated by the lossless slice splitter."""
    if not videos_dir:
        return {}
    for cand in (
        os.path.join(videos_dir, "slice_meta.json"),
        os.path.join(os.path.dirname(videos_dir), "slice_meta.json"),
    ):
        if os.path.isfile(cand):
            try:
                with open(cand, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
    return {}


def load_camera_catalog(
    slice_name: str = DEFAULT_SLICE_NAME,
    videos_dir: Optional[str] = None,
) -> List[Dict]:
    """Build the 20-camera catalog from bundled `topology_v5.json` + resolved video folder.

    Works on BOTH Abdullah's PC (`F:\\711_organized\\`) and teammate PCs that only
    have a trimmed 40-min slice folder (zero dependency on `dataset_manifest.json`).
    """
    topo = load_topology_v4()
    resolved_vdir = resolve_videos_dir(slice_name, explicit_dir=videos_dir)
    slice_meta = load_slice_video_meta(resolved_vdir)
    video_offset_sec = float(slice_meta.get("video_start_sec", 0.0))

    manifest_by_id: Dict[str, Dict] = {}
    if os.path.isfile(MANIFEST_JSON):
        try:
            with open(MANIFEST_JSON, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            manifest_by_id = {m["cam_id"]: m for m in manifest.get("cameras", [])}
        except Exception:
            manifest_by_id = {}

    cams = []
    for t in topo.get("cameras", []):
        cid = t["id"]
        m = manifest_by_id.get(cid, {})
        vid_path = _match_video_for_cam(resolved_vdir, cid)
        if not vid_path and m.get("output_video"):
            cand = os.path.join(ORGANIZED_ROOT, m["output_video"].replace("/", os.sep))
            if os.path.isfile(cand):
                vid_path = cand
        ref_path = ""
        if m.get("reference_frame"):
            cand_ref = os.path.join(ORGANIZED_ROOT, m["reference_frame"].replace("/", os.sep))
            if os.path.isfile(cand_ref):
                ref_path = cand_ref

        cams.append(
            {
                "cam_id": cid,
                "name": m.get("name", f"{cid}_{t.get('short', cid).lower().replace(' ', '_')}"),
                "short": t.get("short", cid.upper()),
                "label": t.get("label", t.get("short", cid.upper())),
                "floor": int(t.get("floor", 0)),
                "zone": t.get("zone", t.get("label", "")),
                "accent": t.get("accent", "#2563eb"),
                "neighbors": t.get("neighbors", []),
                "true_fps": int(m.get("true_fps", 15)),
                "duration_sec": float(slice_meta.get("duration_sec", m.get("video_duration_sec", 7200.0))),
                "video_path": vid_path or "",
                "video_available": bool(vid_path and os.path.isfile(vid_path)),
                "video_start_sec": video_offset_sec,
                "ref_frame_path": ref_path,
            }
        )
    cams.sort(key=lambda x: x["cam_id"])
    return cams


def fmt_store_clock(sec_from_2000: float) -> str:
    """Format seconds since 20:00:00 as HH:MM:SS."""
    total = max(0, int(round(sec_from_2000)))
    h = 20 + total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"
