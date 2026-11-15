#!/usr/bin/env python3
"""
saivt_topology.py - Defines the SAIVT-SoftBio 8-camera physical topology extracted
from Figure 3 of Bialkowski et al. (2012) and validates camera transitions against
ground-truth chronological ROI timelines.
"""

import argparse
import collections
import glob
import json
import os
import re
import xml.etree.ElementTree as ET


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_DATASET_ROOT = os.path.join(REPO_ROOT, "Datasets", "SAIVT-SoftBio", "Uncontrolled")
DEFAULT_OUT_JSON = os.path.join(REPO_ROOT, "reid360", "benchmark", "saivt_topology.json")

FRAME_PATTERN = re.compile(r"^SAIVT-SBD-Cam0?([1-8])-(\d+)\.jpeg$", re.IGNORECASE)

# Physical 1-hop neighbor adjacency directly from Figure 3 (Bialkowski et al. 2012, p. 3):
# - Left Foyer / Entrance: C1, C6, C7 (heavy FOV overlap)
# - Center Lobby / Top Entrance: C5 connects Left Foyer (C1, C7) & Central Corridor (C2, C8)
# - Lower Lounge / Mid Corridor: C2 <-> C8 <-> C3 and C2 <-> C3
# - Right Foyer / Entrance: C3 <-> C4
CAMERA_ADJACENCY = {
    1: [5, 6, 7],
    2: [3, 5, 8],
    3: [2, 4, 8],
    4: [3],
    5: [1, 2, 7, 8],
    6: [1, 7],
    7: [1, 5, 6],
    8: [2, 3, 5],
}

# Schematic floorplan layout matching Figure 3 (coordinate space: 1000 x 460, y downwards).
# yaw_deg uses screen coords: 0=right, 90=down, 180=left, -90=up.
FLOORPLAN_LAYOUT = {
    "canvas_width": 1000,
    "canvas_height": 460,
    "building_rect": [90, 80, 900, 390],
    "elevators_rect": [90, 265, 225, 390],
    "entrances": [
        {"name": "West Entrance", "from": [25, 220], "to": [90, 220], "cameras": [7, 6, 1]},
        {"name": "North Entrance", "from": [540, 20], "to": [540, 80], "cameras": [5]},
        {"name": "East Entrance", "from": [965, 220], "to": [900, 220], "cameras": [4, 3]},
    ],
    "cameras": {
        "1": {"id": 1, "x": 180, "y": 110, "yaw_deg": 62, "fov_deg": 56, "radius": 235, "color": "#ef4444", "zone": "Left Foyer (Upper)"},
        "2": {"id": 2, "x": 425, "y": 355, "yaw_deg": -38, "fov_deg": 56, "radius": 225, "color": "#f59e0b", "zone": "Center Lounge (South)"},
        "3": {"id": 3, "x": 675, "y": 110, "yaw_deg": 122, "fov_deg": 56, "radius": 235, "color": "#84cc16", "zone": "Right Foyer"},
        "4": {"id": 4, "x": 850, "y": 110, "yaw_deg": 146, "fov_deg": 52, "radius": 215, "color": "#10b981", "zone": "East Entrance Door"},
        "5": {"id": 5, "x": 540, "y": 110, "yaw_deg": 110, "fov_deg": 58, "radius": 240, "color": "#06b6d4", "zone": "North Entrance Lobby"},
        "6": {"id": 6, "x": 200, "y": 355, "yaw_deg": -60, "fov_deg": 56, "radius": 225, "color": "#3b82f6", "zone": "Left Foyer (Lower)"},
        "7": {"id": 7, "x": 125, "y": 215, "yaw_deg": 2, "fov_deg": 58, "radius": 245, "color": "#a855f7", "zone": "West Entrance Door"},
        "8": {"id": 8, "x": 575, "y": 245, "yaw_deg": 175, "fov_deg": 56, "radius": 230, "color": "#ec4899", "zone": "Central Corridor"},
    },
}


def extract_subject_timelines(dataset_root):
    """Parse all *ROI.xml files to build chronological camera sequences per subject."""
    xml_files = sorted(glob.glob(os.path.join(dataset_root, "Subject*", "Camera*", "*ROI.xml")))
    if not xml_files:
        raise FileNotFoundError(f"No ROI XML files found under {dataset_root}")

    sub_seq = collections.defaultdict(list)
    cam_tracklets = collections.Counter()

    for xf in xml_files:
        parts = os.path.normpath(xf).split(os.sep)
        pid = int(parts[-3].replace("Subject", ""))
        cam = int(parts[-2].replace("Camera", ""))
        frames = []
        tree = ET.parse(xf)
        for roi in tree.getroot().findall("ROI"):
            m = FRAME_PATTERN.match(roi.get("image") or "")
            if m:
                frames.append(int(m.group(2)))
        if frames:
            sub_seq[pid].append((min(frames), max(frames), cam, len(frames)))
            cam_tracklets[cam] += 1

    transitions = []
    undirected_trans = collections.Counter()
    undirected_overlaps = collections.Counter()
    missed_transitions = []

    for pid in sorted(sub_seq.keys()):
        seq = sorted(sub_seq[pid], key=lambda x: (x[0], x[1], x[2]))
        for i in range(len(seq) - 1):
            s1, e1, c1, _ = seq[i]
            s2, e2, c2, _ = seq[i + 1]
            is_1hop = c2 in CAMERA_ADJACENCY[c1]
            transitions.append(
                {
                    "subject_id": pid,
                    "from_cam": c1,
                    "to_cam": c2,
                    "from_start": s1,
                    "from_end": e1,
                    "to_start": s2,
                    "to_end": e2,
                    "is_1hop": is_1hop,
                }
            )
            pair = tuple(sorted((c1, c2)))
            undirected_trans[pair] += 1
            if not is_1hop:
                missed_transitions.append(
                    {"subject_id": pid, "from_cam": c1, "to_cam": c2}
                )
        for i in range(len(seq)):
            s1, e1, c1, _ = seq[i]
            for j in range(i + 1, len(seq)):
                s2, e2, c2, _ = seq[j]
                if s2 <= e1:
                    undirected_overlaps[tuple(sorted((c1, c2)))] += 1

    edge_stats = []
    for u in sorted(CAMERA_ADJACENCY.keys()):
        for v in sorted(CAMERA_ADJACENCY[u]):
            if u < v:
                edge_stats.append(
                    {
                        "cam_a": u,
                        "cam_b": v,
                        "consecutive_transitions": int(undirected_trans[(u, v)]),
                        "simultaneous_overlaps": int(undirected_overlaps[(u, v)]),
                    }
                )

    total_t = len(transitions)
    captured_t = total_t - len(missed_transitions)
    return {
        "source_paper": "Bialkowski et al. (2012), Figure 3 - SAIVT-SoftBio Multi-Camera Network",
        "num_cameras": 8,
        "adjacency": {str(k): v for k, v in sorted(CAMERA_ADJACENCY.items())},
        "floorplan": FLOORPLAN_LAYOUT,
        "validation": {
            "total_subjects": len(sub_seq),
            "camera_tracklet_counts": {str(c): int(cam_tracklets[c]) for c in range(1, 9)},
            "total_consecutive_transitions": total_t,
            "one_hop_captured": captured_t,
            "one_hop_coverage_pct": round(100.0 * captured_t / total_t, 2) if total_t else 0.0,
            "non_1hop_count": len(missed_transitions),
            "non_1hop_examples": missed_transitions,
        },
        "edge_stats": edge_stats,
        "transitions": transitions,
    }


def main():
    parser = argparse.ArgumentParser(description="Build and validate SAIVT-SoftBio camera topology.")
    parser.add_argument("--dataset_root", default=DEFAULT_DATASET_ROOT, help="SAIVT Uncontrolled root")
    parser.add_argument("--out_json", default=DEFAULT_OUT_JSON, help="Output topology JSON path")
    args = parser.parse_args()

    topo = extract_subject_timelines(args.dataset_root)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(topo, f, indent=2)

    val = topo["validation"]
    print(f"Saved SAIVT-SoftBio topology to {args.out_json}")
    print(
        f"Validation: {val['one_hop_captured']} / {val['total_consecutive_transitions']} "
        f"({val['one_hop_coverage_pct']}%) consecutive transitions follow 1-hop Figure-3 edges."
    )
    print("Adjacency Map:")
    for c, nbrs in topo["adjacency"].items():
        print(f"  C{c} -> {nbrs}")


if __name__ == "__main__":
    main()
