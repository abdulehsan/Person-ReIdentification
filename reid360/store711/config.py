"""Configuration and read/write path guards for the 711 Super Store pipeline.

STRICT NON-DESTRUCTIVE POLICY:
  - F:\\711_organized\\ is strictly READ-ONLY (never modified).
  - All pipeline artifacts write exclusively under F:\\711_pipeline\\slice_30m\\.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
YOLO_WEIGHTS = os.path.join(REPO_ROOT, "weights", "yolo26l.pt")

# Read-only source paths on Volume F:
ORGANIZED_ROOT = r"F:\711_organized"
VIDEOS_DIR = os.path.join(ORGANIZED_ROOT, "videos")
FRAMES_DIR = os.path.join(ORGANIZED_ROOT, "frames")
MANIFEST_JSON = os.path.join(ORGANIZED_ROOT, "dataset_manifest.json")
TOPOLOGY_V5_JSON = os.path.join(ORGANIZED_ROOT, "topology", "store_topology_v5.json")
TOPOLOGY_V4_JSON = TOPOLOGY_V5_JSON  # Backwards-compat alias pointing to approved Rev 5.0

# Write-only isolated pipeline workspace on Volume F:
PIPELINE_ROOT = r"F:\711_pipeline"
DEFAULT_SLICE_NAME = "slice_30m"
DEFAULT_DURATION_SEC = 1800  # 30 minutes (20:00:00 -> 20:30:00)
DEFAULT_SAMPLE_FPS = 2.0     # 2 FPS = 3,600 frames per camera for 30 min


def get_slice_paths(slice_name: str = DEFAULT_SLICE_NAME) -> Dict[str, str]:
    base = os.path.join(PIPELINE_ROOT, slice_name)
    paths = {
        "base": base,
        "tracks_dir": os.path.join(base, "tracks"),
        "crops_dir": os.path.join(base, "crops"),
        "embeddings_dir": os.path.join(base, "embeddings"),
        "clusters_json": os.path.join(base, "clusters.json"),
        "verified_gt_json": os.path.join(base, "verified_gt.json"),
        "state_json": os.path.join(base, "pipeline_state.json"),
    }
    for k in ("base", "tracks_dir", "crops_dir", "embeddings_dir"):
        os.makedirs(paths[k], exist_ok=True)
    return paths


def load_topology_v4() -> Dict:
    with open(TOPOLOGY_V4_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def load_camera_catalog() -> List[Dict]:
    """Merge dataset_manifest.json video paths with Rev 4.0 topology metadata."""
    with open(MANIFEST_JSON, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    topo = load_topology_v4()
    topo_by_id = {c["id"]: c for c in topo.get("cameras", [])}

    cams = []
    for m in manifest.get("cameras", []):
        cid = m["cam_id"]
        t = topo_by_id.get(cid, {})
        vid_path = os.path.join(ORGANIZED_ROOT, m["output_video"].replace("/", os.sep))
        ref_path = os.path.join(ORGANIZED_ROOT, m["reference_frame"].replace("/", os.sep))
        cams.append(
            {
                "cam_id": cid,
                "name": m["name"],
                "short": t.get("short", m["name"]),
                "label": t.get("label", m["location"]),
                "floor": int(t.get("floor", 0)),
                "zone": t.get("zone", m["location"]),
                "accent": t.get("accent", "#2563eb"),
                "neighbors": t.get("neighbors", []),
                "true_fps": int(m.get("true_fps", 15)),
                "duration_sec": float(m.get("video_duration_sec", 7200.0)),
                "video_path": vid_path,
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
