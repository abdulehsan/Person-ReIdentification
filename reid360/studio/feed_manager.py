"""Synchronized 8-camera SAIVT-SoftBio feed manager.

Loads per-subject globally synchronized frame timelines across all 8 cameras
(Camera01..Camera08), parses optional ground-truth ROI XML boxes for subject
ground-truth evaluation, and loads the verified 8-camera topology graph.
"""

from __future__ import annotations

import collections
import glob
import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_DATASET_ROOT = os.path.join(REPO_ROOT, "Datasets", "SAIVT-SoftBio", "Uncontrolled")
DEFAULT_TOPOLOGY_JSON = os.path.join(REPO_ROOT, "reid360", "benchmark", "saivt_topology.json")

FRAME_RE = re.compile(r"^SAIVT-SBD-Cam0?([1-8])-(\d+)\.jpeg$", re.IGNORECASE)

CAMERA_NAMES = {
    1: "Cam 1 · Left Foyer Upper",
    2: "Cam 2 · Center Lounge South",
    3: "Cam 3 · Right Foyer",
    4: "Cam 4 · East Entrance Door",
    5: "Cam 5 · North Entrance Lobby",
    6: "Cam 6 · Left Foyer Lower",
    7: "Cam 7 · West Entrance Door",
    8: "Cam 8 · Central Corridor",
}


@dataclass
class SubjectTimeline:
    subject_id: int
    t_min: int
    t_max: int
    cameras_present: List[int]
    # cam_id -> {frame_num: abs_jpeg_path}
    cam_frames: Dict[int, Dict[int, str]]
    # cam_id -> sorted list of available frame_nums
    cam_frame_nums: Dict[int, List[int]]
    # cam_id -> {frame_num: (l, t, r, b)} ground-truth subject ROI
    gt_boxes: Dict[int, Dict[int, Tuple[int, int, int, int]]]
    # Ordered camera sequence [(cam_id, start_frame, end_frame, num_frames)]
    camera_sequence: List[Dict]
    # Sorted unique timeline steps where >= 1 camera has a frame
    timeline_steps: List[int] = field(default_factory=list)


class SAIVTFeedManager:
    """Indexes SAIVT-SoftBio subjects, 8-camera timelines, and topology data."""

    def __init__(
        self,
        dataset_root: str = DEFAULT_DATASET_ROOT,
        topology_json: str = DEFAULT_TOPOLOGY_JSON,
    ) -> None:
        self.dataset_root = dataset_root
        self.topology_json = topology_json
        self.topology = self._load_topology()
        self.transition_probs = self._compute_transition_probs()
        self._subject_catalog: List[Dict] = []
        self._timeline_cache: Dict[int, SubjectTimeline] = {}
        self._ambient_frames: Dict[int, str] = {}
        self._scan_catalog()

    def _load_topology(self) -> Dict:
        if os.path.isfile(self.topology_json):
            with open(self.topology_json, "r", encoding="utf-8") as f:
                return json.load(f)
        return {
            "num_cameras": 8,
            "adjacency": {str(c): [] for c in range(1, 9)},
            "floorplan": {"canvas_width": 1000, "canvas_height": 460, "cameras": {}},
            "edge_stats": [],
            "transitions": [],
        }

    def _compute_transition_probs(self) -> Dict[int, List[Dict]]:
        """Compute empirical next-camera transition probabilities & avg frame lag."""
        counts: Dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
        lags: Dict[Tuple[int, int], List[int]] = collections.defaultdict(list)
        for tr in self.topology.get("transitions", []):
            u = int(tr["from_cam"])
            v = int(tr["to_cam"])
            counts[u][v] += 1
            gap = max(0, int(tr["to_start"]) - int(tr["from_end"]))
            lags[(u, v)].append(gap)

        probs: Dict[int, List[Dict]] = {}
        adj = self.topology.get("adjacency", {})
        for cam in range(1, 9):
            c_map = counts[cam]
            total = sum(c_map.values())
            neighbors = [int(n) for n in adj.get(str(cam), [])]
            entries = []
            if total > 0:
                for nxt, cnt in c_map.most_common():
                    avg_gap_frames = float(np.mean(lags[(cam, nxt)])) if lags[(cam, nxt)] else 35.0
                    entries.append(
                        {
                            "to_cam": nxt,
                            "zone": CAMERA_NAMES.get(nxt, f"Cam {nxt}"),
                            "probability": round(100.0 * cnt / total, 1),
                            "count": int(cnt),
                            "is_1hop": nxt in neighbors,
                            "avg_gap_frames": round(avg_gap_frames, 1),
                            "avg_gap_sec": round(avg_gap_frames / 25.0, 1),
                        }
                    )
            else:
                # Fallback uniform over physical 1-hop neighbors
                for nxt in neighbors:
                    entries.append(
                        {
                            "to_cam": nxt,
                            "zone": CAMERA_NAMES.get(nxt, f"Cam {nxt}"),
                            "probability": round(100.0 / max(1, len(neighbors)), 1),
                            "count": 0,
                            "is_1hop": True,
                            "avg_gap_frames": 35.0,
                            "avg_gap_sec": 1.4,
                        }
                    )
            probs[cam] = entries
        return probs

    def _scan_catalog(self) -> None:
        """Scan all SubjectXXX directories quickly for UI selector + ambient fallback frames."""
        if not os.path.isdir(self.dataset_root):
            return
        subject_dirs = sorted(glob.glob(os.path.join(self.dataset_root, "Subject*")))
        catalog = []
        for sdir in subject_dirs:
            name = os.path.basename(sdir)
            m = re.match(r"Subject(\d+)$", name, re.IGNORECASE)
            if not m:
                continue
            sid = int(m.group(1))
            cams = []
            total_frames = 0
            for c in range(1, 9):
                cdir = os.path.join(sdir, f"Camera{c:02d}")
                if not os.path.isdir(cdir):
                    continue
                jpegs = glob.glob(os.path.join(cdir, "*.jpeg"))
                if jpegs:
                    cams.append(c)
                    total_frames += len(jpegs)
                    if c not in self._ambient_frames:
                        self._ambient_frames[c] = sorted(jpegs)[0]
            if cams:
                catalog.append(
                    {
                        "subject_id": sid,
                        "label": f"Subject {sid:03d}",
                        "num_cameras": len(cams),
                        "cameras": cams,
                        "total_frames": total_frames,
                        "recommended": len(cams) >= 6,
                    }
                )
        # Sort so 7-camera full-corridor walks appear first, then by subject_id
        catalog.sort(key=lambda x: (-x["num_cameras"], x["subject_id"]))
        self._subject_catalog = catalog

    def list_subjects(self) -> List[Dict]:
        return self._subject_catalog

    def get_ambient_frame_path(self, cam_id: int) -> Optional[str]:
        return self._ambient_frames.get(cam_id)

    def get_timeline(self, subject_id: int) -> SubjectTimeline:
        if subject_id in self._timeline_cache:
            return self._timeline_cache[subject_id]

        sdir = os.path.join(self.dataset_root, f"Subject{subject_id:03d}")
        if not os.path.isdir(sdir):
            raise FileNotFoundError(f"Subject folder not found: {sdir}")

        cam_frames: Dict[int, Dict[int, str]] = {}
        cam_frame_nums: Dict[int, List[int]] = {}
        gt_boxes: Dict[int, Dict[int, Tuple[int, int, int, int]]] = {}
        all_steps = set()
        seq = []

        for c in range(1, 9):
            cdir = os.path.join(sdir, f"Camera{c:02d}")
            if not os.path.isdir(cdir):
                continue
            fmap: Dict[int, str] = {}
            for p in glob.glob(os.path.join(cdir, "*.jpeg")):
                m = FRAME_RE.match(os.path.basename(p))
                if m:
                    fnum = int(m.group(2))
                    fmap[fnum] = p
                    all_steps.add(fnum)
            if not fmap:
                continue

            nums = sorted(fmap.keys())
            cam_frames[c] = fmap
            cam_frame_nums[c] = nums
            seq.append(
                {
                    "cam_id": c,
                    "zone": CAMERA_NAMES.get(c, f"Cam {c}"),
                    "start_frame": nums[0],
                    "end_frame": nums[-1],
                    "num_frames": len(nums),
                }
            )

            # Parse ground-truth ROI XML for optional ground-truth reference
            gmap: Dict[int, Tuple[int, int, int, int]] = {}
            for xf in glob.glob(os.path.join(cdir, "*ROI.xml")):
                try:
                    tree = ET.parse(xf)
                    for roi in tree.getroot().findall("ROI"):
                        im = roi.get("image") or ""
                        mm = FRAME_RE.match(im)
                        if mm:
                            fn = int(mm.group(2))
                            gmap[fn] = (
                                int(roi.get("l")),
                                int(roi.get("t")),
                                int(roi.get("r")),
                                int(roi.get("b")),
                            )
                except Exception:
                    pass
            gt_boxes[c] = gmap

        seq.sort(key=lambda x: (x["start_frame"], x["cam_id"]))
        steps = sorted(all_steps)
        tl = SubjectTimeline(
            subject_id=subject_id,
            t_min=steps[0] if steps else 0,
            t_max=steps[-1] if steps else 0,
            cameras_present=[s["cam_id"] for s in seq],
            cam_frames=cam_frames,
            cam_frame_nums=cam_frame_nums,
            gt_boxes=gt_boxes,
            camera_sequence=seq,
            timeline_steps=steps,
        )
        self._timeline_cache[subject_id] = tl
        return tl

    def get_active_frames_at(self, tl: SubjectTimeline, frame_num: int) -> Dict[int, str]:
        """Return {cam_id: jpeg_path} for all cameras that have a frame at frame_num."""
        active = {}
        for c, fmap in tl.cam_frames.items():
            if frame_num in fmap:
                active[c] = fmap[frame_num]
        return active

    def get_neighbors(self, cam_id: int) -> List[int]:
        return [int(x) for x in self.topology.get("adjacency", {}).get(str(cam_id), [])]

    def get_predicted_next(self, cam_id: int) -> List[Dict]:
        return self.transition_probs.get(cam_id, [])
