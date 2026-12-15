"""Collaborative Live Track & Annotate Backend for 711 Super Store.

Powers the interactive human-in-the-loop Ground-Truth Builder & Live Top-1/Top-5
Evaluator using the exact SRS/SDS v4 Algorithms 1-6 (`srs_engine.py`):
  - Zero double-tracking lock: once a tracklet is claimed by a Person ID
    (e.g. `S1-P001`), it turns emerald green on video, cannot be tracked again,
    and is excluded from future candidate rankings.
  - Unlimited tracking: `50` is shown as a soft milestone goal, never a hard cap.
  - 3-tier match confirmation: Top-5 -> Expand to Top-20 -> Browse Any Camera by Time.
  - Saves lightweight Ground-Truth JSON (`< 500 KB`, zero video pixels) directly to
    `reid360/store711/annotations/gt_<slice>_<reviewer>.json` for clean branch pushes.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import (
    ANNOTATIONS_DIR,
    DEFAULT_SLICE_NAME,
    fmt_store_clock,
    get_slice_paths,
    get_slice_preset,
    load_topology_v4,
)
from .srs_engine import (
    GalleryCandidate,
    OVERLAPPING_FOV_PAIRS,
    TopologyConstrainedReID,
    TopologyGraph,
)

# Physical store walk order starting from Main Entrance -> Lobby/Counters -> Stairs -> F1 -> Aisles
STORE_WALK_ORDER: List[str] = [
    "c03", "c19", "c07", "c20", "c18", "c17",
    "c02", "c05", "c04", "c01", "c06",
    "c09", "c10", "c11", "c12", "c13", "c14", "c16", "c15", "c08",
]


def _safe_slug(name: str) -> str:
    cleaned = "".join(ch for ch in (name or "reviewer").lower().strip() if ch.isalnum() or ch in ("_", "-"))
    return cleaned or "reviewer"


class LiveAnnotatorEngine:
    """Thread-safe Live Track & Annotate state + SRS/SDS candidate ranker."""

    def __init__(
        self,
        slice_name: str = DEFAULT_SLICE_NAME,
        out_dir: Optional[str] = None,
        reviewer: Optional[str] = None,
    ) -> None:
        self.slice_name = slice_name
        self.preset = get_slice_preset(slice_name)
        self.paths = get_slice_paths(slice_name, out_dir=out_dir)
        self.reviewer = _safe_slug(reviewer or os.environ.get("STORE711_REVIEWER") or self.preset.get("owner", "abdullah"))
        self.topology = load_topology_v4()
        self.topo_by_id = {c["id"]: c for c in self.topology.get("cameras", [])}
        self.graph = TopologyGraph.from_store_topology(self.topology)

        self._lock = threading.RLock()
        self._tracklets_by_id: Dict[str, Dict] = {}
        self._tracklets_by_cam: Dict[str, List[Dict]] = {}
        self._emb_by_id: Dict[str, np.ndarray] = {}
        self._boxes_cache: Dict[str, Optional[Dict]] = {}
        self._clip_boxes_lock = threading.Lock()
        self._yolo_overlay = None
        self._crop_hist_cache: Dict[str, Optional[np.ndarray]] = {}
        self._gt_cache: Optional[Dict] = None
        self._last_backup_ts: float = 0.0

        self.reload_slice_data()

    # ------------------------------------------------------------------
    # Data Loading & File Paths
    # ------------------------------------------------------------------
    def annotation_path(self, reviewer: Optional[str] = None) -> str:
        rev = _safe_slug(reviewer or self.reviewer)
        return os.path.join(ANNOTATIONS_DIR, f"gt_{self.slice_name}_{rev}.json")

    def set_reviewer(self, reviewer: str) -> Dict:
        with self._lock:
            self.reviewer = _safe_slug(reviewer)
            self._gt_cache = None
            return self.get_state_summary()

    def reload_slice_data(self) -> Dict:
        """Load extracted tracklets and mean-centered Re-ID embeddings from disk."""
        with self._lock:
            self._tracklets_by_id.clear()
            self._tracklets_by_cam.clear()
            self._emb_by_id.clear()
            self._boxes_cache.clear()

            # 1. Load per-camera tracklet checkpoints
            for p in sorted(glob.glob(os.path.join(self.paths["tracks_dir"], "c*.json"))):
                if p.endswith("_boxes.json"):
                    continue
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        d = json.load(f)
                except Exception:
                    continue
                if d.get("status") != "done":
                    continue
                cid = d["cam_id"]
                cam_list: List[Dict] = []
                for tr in d.get("tracklets", []):
                    tr_copy = dict(tr)
                    tr_copy.setdefault("floor", int(self.topo_by_id.get(cid, {}).get("floor", 0)))
                    tr_copy.setdefault("cam_short", self.topo_by_id.get(cid, {}).get("short", cid.upper()))
                    self._tracklets_by_id[tr_copy["tracklet_id"]] = tr_copy
                    cam_list.append(tr_copy)
                cam_list.sort(key=lambda x: x["start_sec"])
                self._tracklets_by_cam[cid] = cam_list

            # 2. Load embeddings & apply global mean-centering (fixes ViT narrow-cone anisotropy)
            emb_path = os.path.join(self.paths["embeddings_dir"], "tracklet_embeddings.npy")
            idx_path = os.path.join(self.paths["embeddings_dir"], "tracklet_index.json")
            if os.path.isfile(emb_path) and os.path.isfile(idx_path):
                try:
                    raw = np.load(emb_path).astype(np.float32)
                    with open(idx_path, "r", encoding="utf-8") as f:
                        idx_raw = json.load(f)
                    if isinstance(idx_raw, dict):
                        items = idx_raw.get("tracklets", [])
                    else:
                        items = idx_raw
                    idx_list = [
                        (it["tracklet_id"] if isinstance(it, dict) else str(it))
                        for it in items
                    ]
                    if len(raw) == len(idx_list) and len(raw) > 0:
                        mu = raw.mean(axis=0, keepdims=True)
                        centered = raw - mu
                        norms = np.linalg.norm(centered, axis=1, keepdims=True)
                        centered = centered / np.maximum(norms, 1e-12)
                        for tid, vec in zip(idx_list, centered):
                            self._emb_by_id[tid] = vec.astype(np.float32)
                except Exception:
                    pass

            return {
                "num_tracklets": len(self._tracklets_by_id),
                "num_embeddings": len(self._emb_by_id),
                "cameras_loaded": len(self._tracklets_by_cam),
            }

    def _load_boxes_for_cam(self, cam_id: str) -> Optional[Dict]:
        if cam_id in self._boxes_cache:
            return self._boxes_cache[cam_id]
        p = os.path.join(self.paths["tracks_dir"], f"{cam_id}_boxes.json")
        if not os.path.isfile(p):
            self._boxes_cache[cam_id] = None
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Pre-parse float timestamps sorted for fast binary lookup
            frames = data.get("frames", {})
            ts_pairs = sorted((float(k), k) for k in frames.keys())
            data["_ts_vals"] = [x[0] for x in ts_pairs]
            data["_ts_keys"] = [x[1] for x in ts_pairs]
            self._boxes_cache[cam_id] = data
            return data
        except Exception:
            self._boxes_cache[cam_id] = None
            return None

    # ------------------------------------------------------------------
    # Annotation Store Persistence (Atomic + Crash-Proof Rolling Backups)
    # ------------------------------------------------------------------
    def _empty_gt(self) -> Dict:
        return {
            "schema_version": "1.0",
            "slice_name": self.slice_name,
            "slice_label": self.preset.get("label", self.slice_name),
            "slice_window": {
                "start_sec": self.preset.get("start_sec", 0),
                "duration_sec": self.preset.get("duration_sec", 1800),
                "core_start_sec": self.preset.get("core_start_sec", 0),
                "core_end_sec": self.preset.get("core_end_sec", 1800),
            },
            "reviewer": self.reviewer,
            "target_branch": self.preset.get("branch", f"gt/{self.slice_name}-{self.reviewer}"),
            "milestone_goal": 50,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "next_seq": 1,
            "camera_status": {},
            "skipped_tracklets": [],
            "noise_tracklets": [],
            "removed_crops": {},
            "botsort_merges": [],
            "fpr_events": [],
            "persons": [],
        }

    def load_gt(self) -> Dict:
        with self._lock:
            if self._gt_cache is not None:
                return self._gt_cache
            p = self.annotation_path()
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8") as f:
                    self._gt_cache = json.load(f)
            else:
                self._gt_cache = self._empty_gt()
            return self._gt_cache

    def _save_gt(self, gt: Dict) -> None:
        gt["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        p = self.annotation_path()
        os.makedirs(os.path.dirname(p), exist_ok=True)

        # Rolling local backup every >= 30s so a crash can never lose work
        now = time.time()
        if os.path.isfile(p) and (now - self._last_backup_ts) >= 30.0:
            self._last_backup_ts = now
            bdir = self.paths["annotator_backups_dir"]
            os.makedirs(bdir, exist_ok=True)
            bname = f"gt_{self.slice_name}_{self.reviewer}_{time.strftime('%Y%m%d_%H%M%S')}.json"
            try:
                shutil.copy2(p, os.path.join(bdir, bname))
                snaps = sorted(glob.glob(os.path.join(bdir, f"gt_{self.slice_name}_{self.reviewer}_*.json")))
                for old in snaps[:-25]:
                    try:
                        os.remove(old)
                    except OSError:
                        pass
            except OSError:
                pass

        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(gt, f, indent=2)
        for attempt in range(5):
            try:
                os.replace(tmp, p)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05)
        self._gt_cache = gt

    def _assigned_map(self, gt: Dict) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for p in gt.get("persons", []):
            pid = p["person_id"]
            for t in p.get("tracklets", []):
                out[t["tracklet_id"]] = pid
        return out

    def _recompute_person_fields(self, person: Dict) -> None:
        tlist = sorted(person.get("tracklets", []), key=lambda x: x["start_sec"])
        person["tracklets"] = tlist
        if not tlist:
            person["unique_cameras"] = []
            person["camera_path"] = []
            person["floors"] = []
            person["visited_both_floors"] = False
            person["first_sec"] = 0.0
            person["last_sec"] = 0.0
            person["first_clock"] = "20:00:00"
            person["last_clock"] = "20:00:00"
            person["cover_crop"] = ""
            return
        cams = sorted({t["cam_id"] for t in tlist})
        path: List[str] = []
        for t in tlist:
            if not path or path[-1] != t["cam_id"]:
                path.append(t["cam_id"])
        floors = sorted({int(self.topo_by_id.get(t["cam_id"], {}).get("floor", 0)) for t in tlist})
        person["unique_cameras"] = cams
        person["camera_path"] = path
        person["floors"] = floors
        person["visited_both_floors"] = (0 in floors) and (1 in floors)
        person["first_sec"] = round(min(t["start_sec"] for t in tlist), 2)
        person["last_sec"] = round(max(t["end_sec"] for t in tlist), 2)
        person["first_clock"] = fmt_store_clock(person["first_sec"])
        person["last_clock"] = fmt_store_clock(person["last_sec"])
        person["cover_crop"] = tlist[0].get("best_crop", "")

    def _make_tracklet_entry(self, tr: Dict) -> Dict:
        return {
            "tracklet_id": tr["tracklet_id"],
            "cam_id": tr["cam_id"],
            "cam_short": tr.get("cam_short", tr["cam_id"].upper()),
            "floor": int(tr.get("floor", 0)),
            "local_id": int(tr.get("local_id", 0)),
            "start_sec": float(tr["start_sec"]),
            "end_sec": float(tr["end_sec"]),
            "start_clock": tr.get("start_clock", fmt_store_clock(tr["start_sec"])),
            "end_clock": tr.get("end_clock", fmt_store_clock(tr["end_sec"])),
            "duration_sec": float(tr.get("duration_sec", 0.0)),
            "num_frames": int(tr.get("num_frames", 0)),
            "best_crop": tr.get("best_crop", ""),
            "crops": tr.get("crops", [])[:8],
        }

    # ------------------------------------------------------------------
    # Summary & Live HUD Metrics
    # ------------------------------------------------------------------
    def get_state_summary(self) -> Dict:
        with self._lock:
            gt = self.load_gt()
            persons = gt.get("persons", [])
            assigned = self._assigned_map(gt)
            total_hops = 0
            r1_hits = 0
            r5_hits = 0
            r20_hits = 0
            browse_hits = 0
            multi_cam = 0
            cross_floor = 0

            for p in persons:
                if len(p.get("unique_cameras", [])) >= 2:
                    multi_cam += 1
                if p.get("visited_both_floors"):
                    cross_floor += 1
                for h in p.get("hops", []):
                    total_hops += 1
                    rk = h.get("confirmed_rank")
                    src = h.get("source", "")
                    if rk == 1:
                        r1_hits += 1
                        r5_hits += 1
                        r20_hits += 1
                    elif isinstance(rk, int) and 1 <= rk <= 5:
                        r5_hits += 1
                        r20_hits += 1
                    elif isinstance(rk, int) and 1 <= rk <= 20:
                        r20_hits += 1
                    if src == "browse_cam":
                        browse_hits += 1

            ann_path = self.annotation_path()
            ann_size_kb = round(os.path.getsize(ann_path) / 1024.0, 1) if os.path.isfile(ann_path) else 0.0
            has_boxes = any(
                os.path.isfile(os.path.join(self.paths["tracks_dir"], f"{cid}_boxes.json"))
                for cid in self._tracklets_by_cam.keys()
            )
            cam_overview = self._build_camera_overview(gt, assigned)
            cams_done = sum(1 for c in cam_overview if c["status"] == "done")
            bs_merges = gt.get("botsort_merges", [])
            same_cam_splits_recovered = sum(int(m.get("merged_count", 1)) for m in bs_merges)
            # Compute BoT-SORT fragmentation over annotated persons
            per_cam_visits = 0
            per_cam_tracklets = 0
            for p in persons:
                by_c: Dict[str, int] = {}
                for t in p.get("tracklets", []):
                    by_c[t["cam_id"]] = by_c.get(t["cam_id"], 0) + 1
                per_cam_visits += len(by_c)
                per_cam_tracklets += sum(by_c.values())
            frag_ratio = round(per_cam_tracklets / max(1, per_cam_visits), 2) if per_cam_visits else 1.0
            dup_rate_pct = round(100.0 * max(0, per_cam_tracklets - per_cam_visits) / max(1, per_cam_tracklets), 1) if per_cam_tracklets else 0.0

            return {
                "slice_name": self.slice_name,
                "slice_label": self.preset.get("label", self.slice_name),
                "slice_window": gt.get("slice_window", {}),
                "reviewer": self.reviewer,
                "target_branch": f"gt/{self.slice_name.replace('_', '-')}" if self.slice_name.startswith("slice_") else f"gt/{self.slice_name}-{self.reviewer}",
                "annotation_rel_path": os.path.relpath(ann_path, os.path.dirname(os.path.dirname(os.path.dirname(ann_path)))).replace("\\", "/"),
                "annotation_size_kb": ann_size_kb,
                "milestone_goal": 50,
                "tracked_persons": len(persons),
                "multi_cam_persons": multi_cam,
                "cross_floor_persons": cross_floor,
                "claimed_tracklets": len(assigned),
                "skipped_tracklets": len(gt.get("skipped_tracklets", [])),
                "noise_tracklets": len(gt.get("noise_tracklets", [])),
                "total_tracklets": len(self._tracklets_by_id),
                "total_embeddings": len(self._emb_by_id),
                "has_frame_boxes": has_boxes,
                "cameras_done": cams_done,
                "cameras_overview": cam_overview,
                "botsort_metrics": {
                    "splits_recovered": same_cam_splits_recovered,
                    "fragmentation_ratio": frag_ratio,
                    "within_cam_dup_pct": dup_rate_pct,
                    "fpr_flagged": len(gt.get("fpr_events", [])),
                },
                "live_eval": {
                    "total_hops": total_hops,
                    "rank1_hits": r1_hits,
                    "rank5_hits": r5_hits,
                    "rank20_hits": r20_hits,
                    "browse_rescues": browse_hits,
                    "rank1_pct": round(100.0 * r1_hits / total_hops, 1) if total_hops else None,
                    "rank5_pct": round(100.0 * r5_hits / total_hops, 1) if total_hops else None,
                },
                "persons": persons,
            }

    def _filtered_crops(self, tr: Dict, gt: Dict) -> Tuple[List[str], str]:
        removed = set(gt.get("removed_crops", {}).get(tr["tracklet_id"], []))
        crops = [c for c in tr.get("crops", []) if c not in removed]
        best = tr.get("best_crop", "")
        if best in removed or not best:
            best = crops[0] if crops else ""
        return crops, best

    def _build_camera_overview(self, gt: Dict, assigned: Dict[str, str]) -> List[Dict]:
        skipped = set(gt.get("skipped_tracklets", []))
        noise = set(gt.get("noise_tracklets", []))
        cam_status_map = gt.get("camera_status", {})
        all_cams = [c for c in STORE_WALK_ORDER if c in self.topo_by_id] + [
            c for c in sorted(self.topo_by_id.keys()) if c not in STORE_WALK_ORDER
        ]
        out = []
        for cid in all_cams:
            tinfo = self.topo_by_id.get(cid, {})
            tlist = self._tracklets_by_cam.get(cid, [])
            extracted = cid in self._tracklets_by_cam
            n_tot = len(tlist)
            n_ass = sum(1 for t in tlist if t["tracklet_id"] in assigned)
            n_sk = sum(1 for t in tlist if t["tracklet_id"] in skipped and t["tracklet_id"] not in assigned)
            n_ns = sum(1 for t in tlist if t["tracklet_id"] in noise and t["tracklet_id"] not in assigned)
            n_pend = max(0, n_tot - n_ass - n_sk - n_ns)
            manual_st = cam_status_map.get(cid)
            if not extracted:
                st = "not_extracted"
            elif manual_st == "done" or (n_tot > 0 and n_pend == 0):
                st = "done"
            elif (n_ass + n_sk + n_ns) > 0 or manual_st == "in_progress":
                st = "in_progress"
            else:
                st = "ready"
            out.append(
                {
                    "cam_id": cid,
                    "short": tinfo.get("short", cid.upper()),
                    "floor": int(tinfo.get("floor", 0)),
                    "neighbors": tinfo.get("neighbors", []),
                    "extracted": extracted,
                    "total": n_tot,
                    "assigned": n_ass,
                    "skipped": n_sk,
                    "noise": n_ns,
                    "pending": n_pend,
                    "status": st,
                }
            )
        return out

    # ------------------------------------------------------------------
    # Camera Timeline & Clickable YOLO/BoT-SORT Boxes Overlay
    # ------------------------------------------------------------------
    def get_camera_timeline(self, cam_id: str) -> Dict:
        """Return all tracklets in `cam_id` with claim status so the UI can jump between people."""
        with self._lock:
            gt = self.load_gt()
            assigned = self._assigned_map(gt)
            items = []
            for tr in self._tracklets_by_cam.get(cam_id, []):
                tid = tr["tracklet_id"]
                items.append(
                    {
                        "tracklet_id": tid,
                        "cam_id": cam_id,
                        "local_id": int(tr.get("local_id", 0)),
                        "start_sec": float(tr["start_sec"]),
                        "end_sec": float(tr["end_sec"]),
                        "start_clock": tr.get("start_clock", fmt_store_clock(tr["start_sec"])),
                        "end_clock": tr.get("end_clock", fmt_store_clock(tr["end_sec"])),
                        "duration_sec": float(tr.get("duration_sec", 0.0)),
                        "num_frames": int(tr.get("num_frames", 0)),
                        "best_crop": tr.get("best_crop", ""),
                        "crops": tr.get("crops", [])[:5],
                        "auto_flag": tr.get("auto_flag", "normal"),
                        "assigned_pid": assigned.get(tid),
                    }
                )
            bdata = self._load_boxes_for_cam(cam_id)
            return {
                "cam_id": cam_id,
                "has_frame_boxes": bdata is not None,
                "count": len(items),
                "unclaimed_count": sum(1 for x in items if not x["assigned_pid"]),
                "tracklets": items,
            }

    def get_frame_state(self, cam_id: str, t_sec: float) -> Dict:
        """Return active tracklets & exact YOLO+BoT-SORT boxes at store time `t_sec`."""
        with self._lock:
            gt = self.load_gt()
            assigned = self._assigned_map(gt)

            # Active tracklets overlapping [t_sec - 1.5, t_sec + 1.5]
            active: List[Dict] = []
            for tr in self._tracklets_by_cam.get(cam_id, []):
                if tr["start_sec"] - 1.5 <= t_sec <= tr["end_sec"] + 1.5:
                    tid = tr["tracklet_id"]
                    active.append(
                        {
                            "tracklet_id": tid,
                            "local_id": int(tr.get("local_id", 0)),
                            "start_sec": float(tr["start_sec"]),
                            "end_sec": float(tr["end_sec"]),
                            "start_clock": tr.get("start_clock", fmt_store_clock(tr["start_sec"])),
                            "end_clock": tr.get("end_clock", fmt_store_clock(tr["end_sec"])),
                            "duration_sec": float(tr.get("duration_sec", 0.0)),
                            "best_crop": tr.get("best_crop", ""),
                            "assigned_pid": assigned.get(tid),
                        }
                    )

            # Exact YOLO + BoT-SORT per-frame boxes if cXX_boxes.json exists
            boxes_out: List[Dict] = []
            bdata = self._load_boxes_for_cam(cam_id)
            if bdata is not None and bdata.get("_ts_vals"):
                ts_vals: List[float] = bdata["_ts_vals"]
                ts_keys: List[str] = bdata["_ts_keys"]
                idx = int(np.searchsorted(ts_vals, t_sec))
                best_i = None
                best_diff = 999.0
                for cand_i in (idx - 1, idx, idx + 1):
                    if 0 <= cand_i < len(ts_vals):
                        d = abs(ts_vals[cand_i] - t_sec)
                        if d < best_diff:
                            best_diff = d
                            best_i = cand_i
                if best_i is not None and best_diff <= 0.65:
                    for row in bdata["frames"][ts_keys[best_i]]:
                        local_id, x1, y1, x2, y2, conf = row
                        tid = f"{cam_id}_T{int(local_id):04d}"
                        boxes_out.append(
                            {
                                "tracklet_id": tid,
                                "local_id": int(local_id),
                                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                                "conf": float(conf),
                                "assigned_pid": assigned.get(tid),
                            }
                        )

            return {
                "cam_id": cam_id,
                "t_sec": round(t_sec, 2),
                "clock": fmt_store_clock(t_sec),
                "frame_width": int(bdata["width"]) if bdata else 1280,
                "frame_height": int(bdata["height"]) if bdata else 720,
                "has_frame_boxes": bdata is not None,
                "boxes": boxes_out,
                "active_tracklets": active,
            }

    def _hsv_hist(self, bgr: np.ndarray) -> Optional[np.ndarray]:
        if bgr is None or bgr.size == 0:
            return None
        hsv = cv2.cvtColor(cv2.resize(bgr, (48, 96)), cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256]).flatten()
        n = float(np.linalg.norm(h))
        return (h / max(n, 1e-8)).astype(np.float32)

    def _get_tracklet_hist(self, tr: Dict) -> Optional[np.ndarray]:
        tid = tr["tracklet_id"]
        if tid in self._crop_hist_cache:
            return self._crop_hist_cache[tid]
        rel = tr.get("best_crop", "")
        if not rel:
            self._crop_hist_cache[tid] = None
            return None
        p = os.path.join(self.paths["crops_dir"], rel.replace("/", os.sep))
        if not os.path.isfile(p):
            self._crop_hist_cache[tid] = None
            return None
        img = cv2.imread(p)
        hist = self._hsv_hist(img) if img is not None else None
        self._crop_hist_cache[tid] = hist
        return hist

    def get_clip_boxes(
        self,
        cam_id: str,
        start_sec: float,
        dur_sec: float,
        clip_mp4_path: Optional[str] = None,
    ) -> Dict:
        """Return ALL bounding boxes for `[start_sec, start_sec + dur_sec]` in ONE fetch.

        1. If `tracks/cXX_boxes.json` exists (all 5 FPS slices), slices directly in <2ms.
        2. Otherwise (legacy `slice_30m`), runs fast GPU YOLO26l + BoT-SORT at 2.5 FPS on
           the cached H.264 clip (~2s once, cached on disk) and binds each live track to
           its real `cXX_Txxxx` tracklet ID via time-IoU + HSV appearance matching!
        """
        with self._lock:
            gt = self.load_gt()
            assigned = self._assigned_map(gt)

        def _attach_claims(frames_list: List[Dict]) -> List[Dict]:
            out = []
            for fr in frames_list:
                boxes = []
                for b in fr["boxes"]:
                    tid = b["tracklet_id"]
                    boxes.append({**b, "assigned_pid": assigned.get(tid)})
                out.append({"t": fr["t"], "boxes": boxes})
            return out

        end_sec = start_sec + dur_sec

        # Path 1: Pre-extracted exact cXX_boxes.json
        bdata = self._load_boxes_for_cam(cam_id)
        if bdata is not None and bdata.get("_ts_vals"):
            ts_vals: List[float] = bdata["_ts_vals"]
            ts_keys: List[str] = bdata["_ts_keys"]
            lo = int(np.searchsorted(ts_vals, start_sec - 0.5))
            hi = int(np.searchsorted(ts_vals, end_sec + 0.5))
            frames_out = []
            for idx in range(lo, hi):
                t_abs = ts_vals[idx]
                row_boxes = []
                for row in bdata["frames"][ts_keys[idx]]:
                    local_id, x1, y1, x2, y2, conf = row
                    tid = f"{cam_id}_T{int(local_id):04d}"
                    row_boxes.append(
                        {
                            "tracklet_id": tid,
                            "local_id": int(local_id),
                            "bbox": [int(x1), int(y1), int(x2), int(y2)],
                            "conf": float(conf),
                        }
                    )
                frames_out.append({"t": round(t_abs - start_sec, 3), "boxes": row_boxes})
            return {
                "cam_id": cam_id,
                "start_sec": start_sec,
                "dur_sec": dur_sec,
                "frame_width": int(bdata["width"]),
                "frame_height": int(bdata["height"]),
                "source": "precomputed",
                "frames": _attach_claims(frames_out),
            }

        # Path 2: On-demand cached GPU YOLO26l + BoT-SORT overlay on legacy slice_30m clips
        if not clip_mp4_path or not os.path.isfile(clip_mp4_path):
            return {
                "cam_id": cam_id,
                "start_sec": start_sec,
                "dur_sec": dur_sec,
                "frame_width": 960,
                "frame_height": 540,
                "source": "none",
                "frames": [],
            }

        cache_json = clip_mp4_path + ".boxes.json"
        if os.path.isfile(cache_json):
            try:
                with open(cache_json, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                cached["frames"] = _attach_claims(cached.get("frames", []))
                return cached
            except Exception:
                pass

        with self._clip_boxes_lock:
            # Double-check cache after acquiring lock
            if os.path.isfile(cache_json):
                try:
                    with open(cache_json, "r", encoding="utf-8") as f:
                        cached = json.load(f)
                    cached["frames"] = _attach_claims(cached.get("frames", []))
                    return cached
                except Exception:
                    pass

            import torch
            from ultralytics import YOLO
            from ultralytics.trackers.bot_sort import BOTSORT
            from ultralytics.utils import IterableSimpleNamespace, YAML
            from ultralytics.utils.checks import check_yaml
            from .config import YOLO_WEIGHTS

            if self._yolo_overlay is None:
                self._yolo_overlay = YOLO(YOLO_WEIGHTS)

            cap = cv2.VideoCapture(clip_mp4_path)
            vid_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 960)
            fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 540)
            sample_fps = 2.5
            stride = max(1, int(round(vid_fps / sample_fps)))
            sampled: List[Tuple[float, np.ndarray]] = []
            fi = 0
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                if fi % stride == 0:
                    sampled.append((fi / vid_fps, fr))
                fi += 1
            cap.release()

            cfg = YAML.load(check_yaml("botsort.yaml"))
            cfg["gmc_method"] = None
            cfg["track_high_thresh"] = 0.32
            cfg["track_low_thresh"] = 0.12
            cfg["new_track_thresh"] = 0.35
            cfg["track_buffer"] = max(8, int(round(sample_fps * 5.0)))
            cfg["match_thresh"] = 0.80
            cfg["with_reid"] = False
            tracker = BOTSORT(IterableSimpleNamespace(**cfg))
            device = "cuda" if torch.cuda.is_available() else "cpu"

            raw_frames: List[Tuple[float, List[Tuple[int, List[int], float]]]] = []
            track_span: Dict[int, List[float]] = {}
            track_best_crop: Dict[int, Tuple[float, np.ndarray]] = {}

            for b0 in range(0, len(sampled), 16):
                batch = sampled[b0 : b0 + 16]
                res_list = self._yolo_overlay.predict(
                    [x[1] for x in batch],
                    classes=[0],
                    conf=0.35,
                    iou=0.55,
                    imgsz=640,
                    device=device,
                    verbose=False,
                )
                for (t_rel, img), res in zip(batch, res_list):
                    tracked = tracker.update(res.boxes.cpu(), img)
                    fboxes = []
                    if tracked is not None and len(tracked) > 0:
                        for row in tracked:
                            x1 = max(0, min(fw - 1, int(round(float(row[0])))))
                            y1 = max(0, min(fh - 1, int(round(float(row[1])))))
                            x2 = max(0, min(fw, int(round(float(row[2])))))
                            y2 = max(0, min(fh, int(round(float(row[3])))))
                            lid = int(row[4])
                            conf = float(row[5])
                            if (x2 - x1) < 16 or (y2 - y1) < 34:
                                continue
                            fboxes.append((lid, [x1, y1, x2, y2], round(conf, 2)))
                            t_abs = start_sec + t_rel
                            if lid not in track_span:
                                track_span[lid] = [t_abs, t_abs]
                            else:
                                track_span[lid][1] = t_abs
                            area = float((x2 - x1) * (y2 - y1)) * conf
                            if lid not in track_best_crop or area > track_best_crop[lid][0]:
                                crop = img[y1:y2, x1:x2]
                                if crop.size > 0:
                                    track_best_crop[lid] = (area, crop.copy())
                    raw_frames.append((t_rel, fboxes))

            # Match each live BoT-SORT lid -> best overlapping existing cXX.json tracklet_id
            cam_tracks = [
                tr for tr in self._tracklets_by_cam.get(cam_id, [])
                if tr["end_sec"] >= start_sec - 2.0 and tr["start_sec"] <= end_sec + 2.0
            ]
            pair_scores: List[Tuple[float, int, Dict]] = []
            for lid, (s0, s1) in track_span.items():
                l_hist = self._hsv_hist(track_best_crop[lid][1]) if lid in track_best_crop else None
                for tr in cam_tracks:
                    ov = max(0.0, min(s1, tr["end_sec"]) - max(s0, tr["start_sec"]))
                    if ov <= 0.0 and min(abs(s0 - tr["end_sec"]), abs(tr["start_sec"] - s1)) > 2.0:
                        continue
                    union = max(0.5, max(s1, tr["end_sec"]) - min(s0, tr["start_sec"]))
                    t_iou = ov / union
                    t_hist = self._get_tracklet_hist(tr)
                    h_sim = float(np.dot(l_hist, t_hist)) if (l_hist is not None and t_hist is not None) else 0.5
                    sc = 0.55 * t_iou + 0.45 * h_sim
                    pair_scores.append((sc, lid, tr))

            pair_scores.sort(key=lambda x: x[0], reverse=True)
            lid_to_tr: Dict[int, Dict] = {}
            used_tids = set()
            for sc, lid, tr in pair_scores:
                if lid in lid_to_tr or tr["tracklet_id"] in used_tids:
                    continue
                if sc >= 0.25:
                    lid_to_tr[lid] = tr
                    used_tids.add(tr["tracklet_id"])

            frames_out = []
            for t_rel, fboxes in raw_frames:
                row_boxes = []
                for lid, bbox, conf in fboxes:
                    tr = lid_to_tr.get(lid)
                    if tr is not None:
                        row_boxes.append(
                            {
                                "tracklet_id": tr["tracklet_id"],
                                "local_id": int(tr["local_id"]),
                                "bbox": bbox,
                                "conf": conf,
                            }
                        )
                    else:
                        row_boxes.append(
                            {
                                "tracklet_id": f"{cam_id}_LIVE{lid:03d}",
                                "local_id": lid,
                                "bbox": bbox,
                                "conf": conf,
                                "unindexed": True,
                            }
                        )
                frames_out.append({"t": round(t_rel, 3), "boxes": row_boxes})

            payload = {
                "cam_id": cam_id,
                "start_sec": start_sec,
                "dur_sec": dur_sec,
                "frame_width": fw,
                "frame_height": fh,
                "source": "ondemand_yolo",
                "frames": frames_out,
            }
            try:
                with open(cache_json + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(payload, f, separators=(",", ":"))
                os.replace(cache_json + ".tmp", cache_json)
            except OSError:
                pass

            payload["frames"] = _attach_claims(frames_out)
            return payload

    # ------------------------------------------------------------------
    # Person Lifecycle (Claim / Hop / Undo / Delete) — Zero Double-Tracking!
    # ------------------------------------------------------------------
    def start_person(self, tracklet_id: str, role: str = "shopper", note: str = "") -> Dict:
        with self._lock:
            tr = self._tracklets_by_id.get(tracklet_id)
            if not tr:
                raise KeyError(f"Tracklet '{tracklet_id}' not found in slice '{self.slice_name}'.")
            gt = self.load_gt()
            assigned = self._assigned_map(gt)
            if tracklet_id in assigned:
                raise ValueError(
                    f"Already tracked as {assigned[tracklet_id]}! Double-tracking is blocked."
                )

            prefix = self.preset.get("prefix", "SX")
            seq = int(gt.get("next_seq", len(gt.get("persons", [])) + 1))
            pid = f"{prefix}-P{seq:03d}"
            existing_pids = {p["person_id"] for p in gt.get("persons", [])}
            while pid in existing_pids:
                seq += 1
                pid = f"{prefix}-P{seq:03d}"
            gt["next_seq"] = seq + 1

            person = {
                "person_id": pid,
                "role": role,
                "status": "active",
                "note": note,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "tracklets": [self._make_tracklet_entry(tr)],
                "hops": [],
            }
            self._recompute_person_fields(person)
            gt["persons"].insert(0, person)
            self._save_gt(gt)
            return {"person": person, "state": self.get_state_summary()}

    def confirm_hop(
        self,
        person_id: str,
        candidate_tracklet_id: str,
        anchor_tracklet_id: Optional[str] = None,
        confirmed_rank: Optional[int] = None,
        source: str = "top5",
        cos_sim: Optional[float] = None,
        final_score: Optional[float] = None,
        stage: Optional[str] = None,
        beta: float = 0.0,
    ) -> Dict:
        with self._lock:
            gt = self.load_gt()
            person = next((p for p in gt["persons"] if p["person_id"] == person_id), None)
            if not person:
                raise KeyError(f"Person '{person_id}' not found.")
            tr = self._tracklets_by_id.get(candidate_tracklet_id)
            if not tr:
                raise KeyError(f"Candidate tracklet '{candidate_tracklet_id}' not found.")

            assigned = self._assigned_map(gt)
            if candidate_tracklet_id in assigned:
                owner = assigned[candidate_tracklet_id]
                if owner == person_id:
                    raise ValueError(f"Tracklet '{candidate_tracklet_id}' is already part of {person_id}.")
                raise ValueError(
                    f"Tracklet '{candidate_tracklet_id}' is already locked to {owner}! Double-tracking is blocked."
                )

            # Determine anchor tracklet (latest or user-selected)
            anchor = None
            if anchor_tracklet_id:
                anchor = next((t for t in person["tracklets"] if t["tracklet_id"] == anchor_tracklet_id), None)
            if anchor is None and person["tracklets"]:
                anchor = person["tracklets"][-1]

            # Run Algorithm 4 transition validation
            feas = "UNVERIFIED"
            dt = 0.0
            if anchor is not None:
                feas, dt, _win = self.graph.validate_transition(
                    from_cam=anchor["cam_id"],
                    to_cam=tr["cam_id"],
                    exit_time_s=anchor["end_sec"],
                    entry_time_s=tr["start_sec"],
                )
                # Algorithm 5 guarded edge weight update (only when beta > 0 & feasible local hop)
                if beta > 0.0 and final_score is not None:
                    self.graph.update_edge(
                        from_cam=anchor["cam_id"],
                        to_cam=tr["cam_id"],
                        delta_t=dt,
                        validation_status=feas,
                        stage=stage or "depth1",
                        score=float(final_score),
                        margin=0.10,
                        now_s=float(tr["start_sec"]),
                    )

            person["tracklets"].append(self._make_tracklet_entry(tr))
            person["hops"].append(
                {
                    "from_tracklet_id": anchor["tracklet_id"] if anchor else None,
                    "from_cam": anchor["cam_id"] if anchor else None,
                    "to_tracklet_id": candidate_tracklet_id,
                    "to_cam": tr["cam_id"],
                    "delta_t": round(dt, 2),
                    "feasibility": feas,
                    "confirmed_rank": confirmed_rank,
                    "source": source,  # top5 | top20 | browse_cam
                    "cos_sim": cos_sim,
                    "final_score": final_score,
                    "stage": stage,
                    "confirmed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            )
            self._recompute_person_fields(person)
            self._save_gt(gt)
            return {"person": person, "state": self.get_state_summary()}

    def remove_tracklet_from_person(self, person_id: str, tracklet_id: str) -> Dict:
        with self._lock:
            gt = self.load_gt()
            person = next((p for p in gt["persons"] if p["person_id"] == person_id), None)
            if not person:
                raise KeyError(f"Person '{person_id}' not found.")
            before = len(person["tracklets"])
            person["tracklets"] = [t for t in person["tracklets"] if t["tracklet_id"] != tracklet_id]
            if len(person["tracklets"]) == before:
                raise KeyError(f"Tracklet '{tracklet_id}' not in {person_id}.")
            person["hops"] = [h for h in person.get("hops", []) if h.get("to_tracklet_id") != tracklet_id]
            if not person["tracklets"]:
                gt["persons"] = [p for p in gt["persons"] if p["person_id"] != person_id]
                self._save_gt(gt)
                return {"deleted_person": person_id, "person": None, "state": self.get_state_summary()}
            self._recompute_person_fields(person)
            self._save_gt(gt)
            return {"person": person, "state": self.get_state_summary()}

    def update_person_status(self, person_id: str, status: Optional[str] = None, role: Optional[str] = None, note: Optional[str] = None) -> Dict:
        with self._lock:
            gt = self.load_gt()
            person = next((p for p in gt["persons"] if p["person_id"] == person_id), None)
            if not person:
                raise KeyError(f"Person '{person_id}' not found.")
            if status in ("active", "completed"):
                person["status"] = status
            if role in ("shopper", "staff", "mannequin"):
                person["role"] = role
            if note is not None:
                person["note"] = str(note)
            self._save_gt(gt)
            return {"person": person, "state": self.get_state_summary()}

    def delete_person(self, person_id: str) -> Dict:
        with self._lock:
            gt = self.load_gt()
            before = len(gt["persons"])
            gt["persons"] = [p for p in gt["persons"] if p["person_id"] != person_id]
            if len(gt["persons"]) == before:
                raise KeyError(f"Person '{person_id}' not found.")
            self._save_gt(gt)
            return {"deleted": person_id, "state": self.get_state_summary()}

    def merge_persons(self, target_id: str, source_ids: List[str]) -> Dict:
        """Merge one or more tracked persons into `target_id` without losing tracklets or hop logs."""
        with self._lock:
            gt = self.load_gt()
            persons = gt.get("persons", [])
            target = next((p for p in persons if p["person_id"] == target_id), None)
            if not target:
                raise KeyError(f"Target person '{target_id}' not found.")
            clean_sources = [sid for sid in source_ids if sid and sid != target_id]
            if not clean_sources:
                raise ValueError("Select at least one other person to merge into target.")

            existing_tids = {t["tracklet_id"] for t in target.get("tracklets", [])}
            merged_count = 0
            for sid in clean_sources:
                src = next((p for p in persons if p["person_id"] == sid), None)
                if not src:
                    continue
                for tr in src.get("tracklets", []):
                    if tr["tracklet_id"] not in existing_tids:
                        target["tracklets"].append(tr)
                        existing_tids.add(tr["tracklet_id"])
                for h in src.get("hops", []):
                    target.setdefault("hops", []).append(h)
                merged_count += 1

            if merged_count == 0:
                raise KeyError("None of the selected source persons were found.")

            src_set = set(clean_sources)
            gt["persons"] = [p for p in persons if p["person_id"] not in src_set]
            self._recompute_person_fields(target)
            self._save_gt(gt)
            return {
                "target_id": target_id,
                "merged_count": merged_count,
                "person": target,
                "state": self.get_state_summary(),
            }

    # ------------------------------------------------------------------
    # SRS/SDS Algorithm 3 + Algorithm 4 Candidate Ranking (Top-5 / Top-20 / Browse)
    # ------------------------------------------------------------------
    def _person_pooled_embedding(self, person: Dict) -> Optional[np.ndarray]:
        vecs = [
            self._emb_by_id[t["tracklet_id"]]
            for t in person.get("tracklets", [])
            if t["tracklet_id"] in self._emb_by_id
        ]
        if not vecs:
            return None
        mean_v = np.mean(np.stack(vecs, axis=0), axis=0)
        norm = float(np.linalg.norm(mean_v))
        return (mean_v / max(norm, 1e-12)).astype(np.float32)

    def get_candidates(
        self,
        person_id: str,
        anchor_tracklet_id: Optional[str] = None,
        beta: float = 0.0,
        gamma: float = 0.5,
        prefilter_feasible: bool = True,
        max_window_sec: float = 240.0,
        allow_same_cam: bool = True,
        direction: str = "forward",  # forward | both
        scope: str = "depth2",       # depth1 | depth2 | global
        top_k: int = 20,
    ) -> Dict:
        """Rank unclaimed candidates using SRS/SDS Algorithm 4 (pre-filter) + Algorithm 3."""
        with self._lock:
            gt = self.load_gt()
            person = next((p for p in gt["persons"] if p["person_id"] == person_id), None)
            if not person:
                raise KeyError(f"Person '{person_id}' not found.")

            q_emb = self._person_pooled_embedding(person)
            if q_emb is None:
                raise RuntimeError("No TransReID-SSL embeddings found for this slice. Run Stage 2 embeddings first.")

            anchor = None
            if anchor_tracklet_id:
                anchor = next((t for t in person["tracklets"] if t["tracklet_id"] == anchor_tracklet_id), None)
            if anchor is None:
                anchor = person["tracklets"][-1]

            anchor_cam = anchor["cam_id"]
            anchor_exit = float(anchor["end_sec"])
            anchor_start = float(anchor["start_sec"])

            assigned = self._assigned_map(gt)

            # Build unclaimed candidate gallery inside time window
            gallery: List[GalleryCandidate] = []
            for tid, tr in self._tracklets_by_id.items():
                if tid in assigned:
                    continue
                emb = self._emb_by_id.get(tid)
                if emb is None:
                    continue
                if direction == "forward":
                    if tr["start_sec"] < anchor_exit - 8.0 or tr["start_sec"] > anchor_exit + max_window_sec:
                        continue
                else:
                    if abs(tr["start_sec"] - anchor_start) > max_window_sec:
                        continue
                gallery.append(
                    GalleryCandidate(
                        candidate_id=tid,
                        cam_id=tr["cam_id"],
                        embedding=emb,
                        entry_time_s=float(tr["start_sec"]),
                        exit_time_s=float(tr["end_sec"]),
                        meta=tr,
                    )
                )

            max_hop = 1 if scope == "depth1" else (2 if scope == "depth2" else None)

            reid = TopologyConstrainedReID(
                graph=self.graph,
                beta=float(beta),
                gamma=float(gamma),
                prefilter_feasible=bool(prefilter_feasible and direction == "forward"),
            )
            ranked = reid.rank_candidates(
                query_emb=q_emb,
                exit_cam=anchor_cam,
                exit_time_s=anchor_exit,
                gallery=gallery,
                top_k=max(20, int(top_k)),
                max_hop=max_hop,
                allow_same_cam=allow_same_cam,
            )

            out_items = []
            for idx, m in enumerate(ranked, 1):
                tr = m.meta
                out_items.append(
                    {
                        "rank": idx,
                        "tracklet_id": m.candidate_id,
                        "cam_id": m.cam_id,
                        "cam_short": tr.get("cam_short", m.cam_id.upper()),
                        "floor": int(tr.get("floor", 0)),
                        "local_id": int(tr.get("local_id", 0)),
                        "start_sec": float(tr["start_sec"]),
                        "end_sec": float(tr["end_sec"]),
                        "start_clock": tr.get("start_clock", fmt_store_clock(tr["start_sec"])),
                        "end_clock": tr.get("end_clock", fmt_store_clock(tr["end_sec"])),
                        "duration_sec": float(tr.get("duration_sec", 0.0)),
                        "best_crop": tr.get("best_crop", ""),
                        "crops": tr.get("crops", [])[:5],
                        "hop": m.hop,
                        "stage": m.stage,
                        "cos_sim": m.cos_sim,
                        "edge_weight": m.edge_weight,
                        "final_score": m.final_score,
                        "delta_t": m.delta_t,
                        "feasibility": m.feasibility,
                    }
                )

            d1 = self.graph.bfs_depth(anchor_cam, max_depth=1)
            d2 = {k: v for k, v in self.graph.bfs_depth(anchor_cam, max_depth=2).items() if k not in d1}
            out_w = self.graph.normalized_out_weights(anchor_cam)
            return {
                "person_id": person_id,
                "anchor": anchor,
                "beta": beta,
                "prefilter_feasible": prefilter_feasible,
                "gallery_in_window": len(gallery),
                "total_ranked": len(out_items),
                "top5": out_items[:5],
                "top20": out_items[5:20],
                "reachable": {
                    "depth1": sorted(
                        [{"cam_id": c, "weight": round(out_w.get(c, 0.0), 3), "short": self.topo_by_id.get(c, {}).get("short", c)} for c in d1.keys()],
                        key=lambda x: x["weight"],
                        reverse=True,
                    ),
                    "depth2": sorted(list(d2.keys())),
                },
            }

    def browse_camera_window(
        self,
        cam_id: str,
        center_sec: float,
        before_sec: float = 15.0,
        after_sec: float = 180.0,
        person_id: Optional[str] = None,
    ) -> Dict:
        """Fallback browser when the true shopper was missed in Top-5 / Top-20."""
        with self._lock:
            gt = self.load_gt()
            assigned = self._assigned_map(gt)
            q_emb = None
            if person_id:
                person = next((p for p in gt["persons"] if p["person_id"] == person_id), None)
                if person:
                    q_emb = self._person_pooled_embedding(person)

            lo = center_sec - before_sec
            hi = center_sec + after_sec
            items = []
            for tr in self._tracklets_by_cam.get(cam_id, []):
                if tr["end_sec"] < lo or tr["start_sec"] > hi:
                    continue
                tid = tr["tracklet_id"]
                cos = None
                if q_emb is not None and tid in self._emb_by_id:
                    cos = round(float(np.dot(q_emb, self._emb_by_id[tid])), 4)
                items.append(
                    {
                        "tracklet_id": tid,
                        "cam_id": cam_id,
                        "cam_short": tr.get("cam_short", cam_id.upper()),
                        "floor": int(tr.get("floor", 0)),
                        "local_id": int(tr.get("local_id", 0)),
                        "start_sec": float(tr["start_sec"]),
                        "end_sec": float(tr["end_sec"]),
                        "start_clock": tr.get("start_clock", fmt_store_clock(tr["start_sec"])),
                        "end_clock": tr.get("end_clock", fmt_store_clock(tr["end_sec"])),
                        "duration_sec": float(tr.get("duration_sec", 0.0)),
                        "best_crop": tr.get("best_crop", ""),
                        "crops": tr.get("crops", [])[:4],
                        "assigned_pid": assigned.get(tid),
                        "cos_sim": cos,
                        "delta_t": round(float(tr["start_sec"]) - center_sec, 1),
                    }
                )
            return {
                "cam_id": cam_id,
                "window_start": fmt_store_clock(max(0.0, lo)),
                "window_end": fmt_store_clock(hi),
                "count": len(items),
                "tracklets": items,
            }

    # ==================================================================
    # CAMERA-BY-CAMERA WIZARD APIs (Time Flow + Within-Cam BoT-SORT Merge)
    # ==================================================================
    def _pair_is_physically_compatible(self, tr_a: Dict, tr_b: Dict) -> Tuple[bool, float, int]:
        """Bidirectional Algorithm 4 feasibility between any two tracklets.

        Returns `(feasible, signed_delta_t, hop)` where `signed_delta_t = b.start - a.end`
        when B is after A (or `-(a.start - b.end)` when B was earlier).
        """
        ca, cb = tr_a["cam_id"], tr_b["cam_id"]
        a0, a1 = float(tr_a["start_sec"]), float(tr_a["end_sec"])
        b0, b1 = float(tr_b["start_sec"]), float(tr_b["end_sec"])

        if ca == cb:
            overlap = min(a1, b1) - max(a0, b0)
            if overlap > 2.0:
                return (False, 0.0, 0)
            dt = (b0 - a1) if b0 >= a0 else -(a0 - b1)
            return (True, round(dt, 1), 0)

        path = self.graph.shortest_path(ca, cb)
        hop = (len(path) - 1) if path else 99
        pair = tuple(sorted((ca, cb)))
        if pair in OVERLAPPING_FOV_PAIRS:
            dt = round(b0 - a1, 1) if b0 >= a0 else round(-(a0 - b1), 1)
            return (True, dt, hop)

        # Non-overlapping cameras cannot overlap in time (> 1.5s)
        overlap = min(a1, b1) - max(a0, b0)
        if overlap > 1.5:
            return (False, 0.0, hop)

        # Check ordered direction with Algorithm 4
        if b0 >= a0:
            st, dt, _w = self.graph.validate_transition(ca, cb, a1, b0)
            return (st == "FEASIBLE", round(dt, 1), hop)
        else:
            st, dt, _w = self.graph.validate_transition(cb, ca, b1, a0)
            return (st == "FEASIBLE", round(-dt, 1), hop)

    def get_camera_queue(
        self,
        cam_id: str,
        sort_mode: str = "time",      # time | best_match
        filter_mode: str = "pending", # pending | all | assigned | skipped | noise
        min_dur: float = 0.0,
    ) -> Dict:
        """Return ordered tracklet queue for `cam_id` with instant best-subject similarity preview."""
        with self._lock:
            gt = self.load_gt()
            assigned = self._assigned_map(gt)
            skipped = set(gt.get("skipped_tracklets", []))
            noise = set(gt.get("noise_tracklets", []))
            persons = gt.get("persons", [])

            # Precompute matrix of registered subjects' pooled embeddings for <2ms scoring
            subj_ids: List[str] = []
            subj_embs: List[np.ndarray] = []
            subj_meta: Dict[str, Dict] = {}
            for p in persons:
                pe = self._person_pooled_embedding(p)
                if pe is not None:
                    subj_ids.append(p["person_id"])
                    subj_embs.append(pe)
                    subj_meta[p["person_id"]] = p
            subj_mat = np.stack(subj_embs, axis=0) if subj_embs else None

            raw_list = self._tracklets_by_cam.get(cam_id, [])
            items = []
            counts = {"total": len(raw_list), "pending": 0, "assigned": 0, "skipped": 0, "noise": 0}

            for tr in raw_list:
                tid = tr["tracklet_id"]
                dur = float(tr.get("duration_sec", 0.0))
                if tid in assigned:
                    st = "assigned"
                elif tid in noise:
                    st = "noise"
                elif tid in skipped:
                    st = "skipped"
                else:
                    st = "pending"
                counts[st] += 1

                if dur < min_dur and st == "pending":
                    continue
                if filter_mode != "all" and st != filter_mode:
                    continue

                crops, best_crop = self._filtered_crops(tr, gt)
                best_sid = None
                best_score = -1.0
                if subj_mat is not None and tid in self._emb_by_id:
                    sims = subj_mat @ self._emb_by_id[tid]
                    bi = int(np.argmax(sims))
                    best_score = round(float(sims[bi]), 4)
                    best_sid = subj_ids[bi]

                items.append(
                    {
                        "tracklet_id": tid,
                        "cam_id": cam_id,
                        "cam_short": tr.get("cam_short", cam_id.upper()),
                        "floor": int(tr.get("floor", 0)),
                        "local_id": int(tr.get("local_id", 0)),
                        "start_sec": float(tr["start_sec"]),
                        "end_sec": float(tr["end_sec"]),
                        "start_clock": tr.get("start_clock", fmt_store_clock(tr["start_sec"])),
                        "end_clock": tr.get("end_clock", fmt_store_clock(tr["end_sec"])),
                        "duration_sec": dur,
                        "num_frames": int(tr.get("num_frames", 0)),
                        "auto_flag": tr.get("auto_flag", "normal"),
                        "best_crop": best_crop,
                        "crops": crops,
                        "status": st,
                        "assigned_pid": assigned.get(tid),
                        "best_subject_id": best_sid,
                        "best_subject_score": best_score if best_sid else None,
                    }
                )

            if sort_mode == "best_match":
                items.sort(key=lambda x: (x["best_subject_score"] if x["best_subject_score"] is not None else -9.0), reverse=True)
            else:
                items.sort(key=lambda x: x["start_sec"])

            cam_ov = next((c for c in self._build_camera_overview(gt, assigned) if c["cam_id"] == cam_id), None)
            return {
                "cam_id": cam_id,
                "camera": cam_ov,
                "counts": counts,
                "sort_mode": sort_mode,
                "filter_mode": filter_mode,
                "items": items,
            }

    def get_tracklet_matches(
        self,
        tracklet_id: str,
        beta: float = 0.0,
        gamma: float = 0.5,
        scope: str = "depth2",
        prefilter_feasible: bool = True,
    ) -> Dict:
        """Return BOTH within-camera TransReID BoT-SORT split suggestions AND
        cross-camera Registered Subject Top-5 / Top-20 matches for `tracklet_id`.
        """
        with self._lock:
            tr = self._tracklets_by_id.get(tracklet_id)
            if not tr:
                raise KeyError(f"Tracklet '{tracklet_id}' not found.")
            gt = self.load_gt()
            assigned = self._assigned_map(gt)
            skipped = set(gt.get("skipped_tracklets", []))
            noise = set(gt.get("noise_tracklets", []))
            q_emb = self._emb_by_id.get(tracklet_id)

            crops, best_crop = self._filtered_crops(tr, gt)
            cam_id = tr["cam_id"]
            st = "assigned" if tracklet_id in assigned else (
                "noise" if tracklet_id in noise else ("skipped" if tracklet_id in skipped else "pending")
            )
            tr_info = {
                **tr,
                "crops": crops,
                "best_crop": best_crop,
                "status": st,
                "assigned_pid": assigned.get(tracklet_id),
            }

            # 1. WITHIN-CAMERA TransReID-SSL BoT-SORT Split / Re-Entry Candidates (non-overlapping in same cam)
            same_cam_matches: List[Dict] = []
            if q_emb is not None:
                for other in self._tracklets_by_cam.get(cam_id, []):
                    otid = other["tracklet_id"]
                    if otid == tracklet_id or otid in noise:
                        continue
                    oemb = self._emb_by_id.get(otid)
                    if oemb is None:
                        continue
                    # Cannot overlap heavily in time (> 2s) in the same camera
                    ov = min(float(tr["end_sec"]), float(other["end_sec"])) - max(float(tr["start_sec"]), float(other["start_sec"]))
                    if ov > 2.0:
                        continue
                    cos = float(np.dot(q_emb, oemb))
                    if cos < 0.48:
                        continue
                    ocrops, obest = self._filtered_crops(other, gt)
                    dt = round(float(other["start_sec"]) - float(tr["end_sec"]), 1) if other["start_sec"] >= tr["start_sec"] else round(-(float(tr["start_sec"]) - float(other["end_sec"])), 1)
                    same_cam_matches.append(
                        {
                            "tracklet_id": otid,
                            "cam_id": cam_id,
                            "local_id": int(other.get("local_id", 0)),
                            "start_sec": float(other["start_sec"]),
                            "end_sec": float(other["end_sec"]),
                            "start_clock": other.get("start_clock", fmt_store_clock(other["start_sec"])),
                            "end_clock": other.get("end_clock", fmt_store_clock(other["end_sec"])),
                            "duration_sec": float(other.get("duration_sec", 0.0)),
                            "best_crop": obest,
                            "crops": ocrops[:4],
                            "cos_sim": round(cos, 4),
                            "delta_t": dt,
                            "assigned_pid": assigned.get(otid),
                            "is_skipped": otid in skipped,
                        }
                    )
                same_cam_matches.sort(key=lambda x: x["cos_sim"], reverse=True)
                same_cam_matches = same_cam_matches[:8]

            # 2. REGISTERED SUBJECTS Top-5 / Top-20 Matches (SRS/SDS Algorithm 4 + Algorithm 3)
            max_hop = 1 if scope == "depth1" else (2 if scope == "depth2" else None)
            subj_ranked: List[Dict] = []
            if q_emb is not None:
                for p in gt.get("persons", []):
                    pid = p["person_id"]
                    if assigned.get(tracklet_id) == pid:
                        continue
                    p_emb = self._person_pooled_embedding(p)
                    if p_emb is None:
                        continue

                    # Check physical compatibility against ALL tracklets of this registered subject
                    # and pick the closest-in-time compatible anchor tracklet!
                    infeasible_conflict = False
                    best_anchor = None
                    best_anchor_abs_dt = 1e9
                    best_anchor_hop = 99
                    best_anchor_dt = 0.0
                    same_cam_already = False

                    for pt in p.get("tracklets", []):
                        ok, dt, hop = self._pair_is_physically_compatible(pt, tr)
                        if not ok:
                            # If simultaneous in non-overlapping cam -> hard conflict!
                            ca, cb = pt["cam_id"], tr["cam_id"]
                            ov = min(float(pt["end_sec"]), float(tr["end_sec"])) - max(float(pt["start_sec"]), float(tr["start_sec"]))
                            if ov > 2.0 and (ca == cb or tuple(sorted((ca, cb))) not in OVERLAPPING_FOV_PAIRS):
                                infeasible_conflict = True
                                break
                            continue
                        if pt["cam_id"] == cam_id:
                            same_cam_already = True
                        if abs(dt) < best_anchor_abs_dt:
                            best_anchor_abs_dt = abs(dt)
                            best_anchor = pt
                            best_anchor_hop = hop
                            best_anchor_dt = dt

                    if prefilter_feasible and (infeasible_conflict or best_anchor is None):
                        continue

                    if best_anchor is None:
                        # Fallback when prefilter is OFF
                        best_anchor = p["tracklets"][-1]
                        path = self.graph.shortest_path(best_anchor["cam_id"], cam_id)
                        best_anchor_hop = 0 if best_anchor["cam_id"] == cam_id else ((len(path) - 1) if path else 99)
                        best_anchor_dt = round(float(tr["start_sec"]) - float(best_anchor["end_sec"]), 1)

                    if max_hop is not None and best_anchor_hop > max_hop:
                        continue

                    cos = float(np.dot(q_emb, p_emb))
                    stage = "same_cam" if best_anchor_hop == 0 else ("depth1" if best_anchor_hop == 1 else ("depth2" if best_anchor_hop == 2 else "global"))
                    w_hat = self.graph.path_weight(best_anchor["cam_id"], cam_id) if best_anchor_hop in (1, 2) else 0.0
                    bonus = float(beta) * (float(gamma) ** max(0, best_anchor_hop - 1)) * w_hat if best_anchor_hop in (1, 2) else 0.0
                    final_s = cos * (1.0 + bonus)

                    # Gather up to 4 representative crops from this subject
                    rep_crops = []
                    for pt in p.get("tracklets", []):
                        bc = pt.get("best_crop")
                        if bc and bc not in rep_crops:
                            rep_crops.append(bc)
                        if len(rep_crops) >= 4:
                            break

                    subj_ranked.append(
                        {
                            "person_id": pid,
                            "role": p.get("role", "shopper"),
                            "status": p.get("status", "active"),
                            "cover_crop": p.get("cover_crop", ""),
                            "crops": rep_crops,
                            "camera_path": p.get("camera_path", []),
                            "unique_cameras": p.get("unique_cameras", []),
                            "num_tracklets": len(p.get("tracklets", [])),
                            "first_clock": p.get("first_clock", ""),
                            "last_clock": p.get("last_clock", ""),
                            "anchor_cam": best_anchor["cam_id"],
                            "anchor_tracklet_id": best_anchor["tracklet_id"],
                            "hop": best_anchor_hop,
                            "stage": stage,
                            "same_cam_reentry": same_cam_already,
                            "delta_t": best_anchor_dt,
                            "cos_sim": round(cos, 4),
                            "edge_weight": round(w_hat, 4),
                            "final_score": round(final_s, 4),
                            "feasibility": "INFEASIBLE" if infeasible_conflict else "FEASIBLE",
                        }
                    )

                subj_ranked.sort(key=lambda x: x["final_score"], reverse=True)
                for idx, item in enumerate(subj_ranked, 1):
                    item["rank"] = idx

            return {
                "tracklet": tr_info,
                "same_cam_matches": same_cam_matches,
                "subject_top5": subj_ranked[:5],
                "subject_more": subj_ranked[5:20],
                "total_subjects_registered": len(gt.get("persons", [])),
            }

    def wizard_register_new(
        self,
        tracklet_id: str,
        merge_tracklet_ids: Optional[List[str]] = None,
        role: str = "shopper",
        top1_ai_score: Optional[float] = None,
        top1_ai_pid: Optional[str] = None,
    ) -> Dict:
        """Register `tracklet_id` (+ optional within-camera BoT-SORT splits) as a NEW Subject."""
        with self._lock:
            gt = self.load_gt()
            assigned = self._assigned_map(gt)
            all_ids = [tracklet_id] + [x for x in (merge_tracklet_ids or []) if x and x != tracklet_id]
            for tid in all_ids:
                if tid not in self._tracklets_by_id:
                    raise KeyError(f"Tracklet '{tid}' not found.")
                if tid in assigned:
                    raise ValueError(f"Tracklet '{tid}' is already locked to {assigned[tid]}.")

            prefix = self.preset.get("prefix", "SX")
            seq = int(gt.get("next_seq", len(gt.get("persons", [])) + 1))
            pid = f"{prefix}-P{seq:03d}"
            existing_pids = {p["person_id"] for p in gt.get("persons", [])}
            while pid in existing_pids:
                seq += 1
                pid = f"{prefix}-P{seq:03d}"
            gt["next_seq"] = seq + 1

            entries = []
            for tid in all_ids:
                tr = self._tracklets_by_id[tid]
                crops, best = self._filtered_crops(tr, gt)
                ent = self._make_tracklet_entry(tr)
                ent["crops"] = crops[:8]
                ent["best_crop"] = best
                entries.append(ent)

            person = {
                "person_id": pid,
                "role": role,
                "status": "active",
                "note": "",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "tracklets": entries,
                "hops": [],
            }
            self._recompute_person_fields(person)
            gt["persons"].insert(0, person)

            # Clear from skipped/noise if previously marked
            id_set = set(all_ids)
            gt["skipped_tracklets"] = [x for x in gt.get("skipped_tracklets", []) if x not in id_set]
            gt["noise_tracklets"] = [x for x in gt.get("noise_tracklets", []) if x not in id_set]

            # Record BoT-SORT within-camera merge metric if multiple same-cam splits were unified!
            if len(all_ids) > 1:
                gt.setdefault("botsort_merges", []).append(
                    {
                        "person_id": pid,
                        "cam_id": self._tracklets_by_id[tracklet_id]["cam_id"],
                        "tracklet_ids": all_ids,
                        "merged_count": len(all_ids) - 1,
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                )

            # Log SRS/SDS Table 46 FPR event if AI suggested an existing subject strongly (>=0.70)
            if top1_ai_score is not None and float(top1_ai_score) >= 0.70 and top1_ai_pid:
                gt.setdefault("fpr_events", []).append(
                    {
                        "new_person_id": pid,
                        "tracklet_id": tracklet_id,
                        "false_top1_pid": top1_ai_pid,
                        "false_top1_score": round(float(top1_ai_score), 4),
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                )

            self._save_gt(gt)
            return {"person": person, "state": self.get_state_summary()}

    def wizard_assign_to_subject(
        self,
        tracklet_id: str,
        person_id: str,
        merge_tracklet_ids: Optional[List[str]] = None,
        anchor_tracklet_id: Optional[str] = None,
        confirmed_rank: Optional[int] = None,
        source: str = "top5",
        cos_sim: Optional[float] = None,
        final_score: Optional[float] = None,
        stage: Optional[str] = None,
        beta: float = 0.0,
    ) -> Dict:
        """Assign `tracklet_id` (+ optional within-cam splits) into an existing Registered Subject."""
        with self._lock:
            gt = self.load_gt()
            person = next((p for p in gt["persons"] if p["person_id"] == person_id), None)
            if not person:
                raise KeyError(f"Subject '{person_id}' not found.")
            assigned = self._assigned_map(gt)
            all_ids = [tracklet_id] + [x for x in (merge_tracklet_ids or []) if x and x != tracklet_id]
            for tid in all_ids:
                if tid not in self._tracklets_by_id:
                    raise KeyError(f"Tracklet '{tid}' not found.")
                owner = assigned.get(tid)
                if owner and owner != person_id:
                    raise ValueError(f"Tracklet '{tid}' is already locked to {owner}.")

            existing_tids = {t["tracklet_id"] for t in person["tracklets"]}
            existing_cams = {t["cam_id"] for t in person["tracklets"]}
            to_add = [tid for tid in all_ids if tid not in existing_tids]
            if not to_add:
                raise ValueError("Selected tracklets are already part of this subject.")

            # Find anchor for hop logging
            anchor = None
            if anchor_tracklet_id:
                anchor = next((t for t in person["tracklets"] if t["tracklet_id"] == anchor_tracklet_id), None)
            if anchor is None and person["tracklets"]:
                anchor = person["tracklets"][-1]

            primary_tr = self._tracklets_by_id[tracklet_id]
            same_cam_merges = 0

            for tid in to_add:
                tr = self._tracklets_by_id[tid]
                if tr["cam_id"] in existing_cams:
                    same_cam_merges += 1
                existing_cams.add(tr["cam_id"])
                crops, best = self._filtered_crops(tr, gt)
                ent = self._make_tracklet_entry(tr)
                ent["crops"] = crops[:8]
                ent["best_crop"] = best
                person["tracklets"].append(ent)

            # Log cross-camera or re-entry hop for live Rank-1 / Rank-5 tracking
            feas = "FEASIBLE"
            dt = 0.0
            if anchor is not None:
                ok, dt, _hop = self._pair_is_physically_compatible(anchor, primary_tr)
                feas = "FEASIBLE" if ok else "INFEASIBLE"
                if beta > 0.0 and final_score is not None and anchor["cam_id"] != primary_tr["cam_id"]:
                    self.graph.update_edge(
                        from_cam=anchor["cam_id"],
                        to_cam=primary_tr["cam_id"],
                        delta_t=abs(dt),
                        validation_status=feas,
                        stage=stage or "depth1",
                        score=float(final_score),
                        margin=0.10,
                        now_s=float(primary_tr["start_sec"]),
                    )

            person.setdefault("hops", []).append(
                {
                    "from_tracklet_id": anchor["tracklet_id"] if anchor else None,
                    "from_cam": anchor["cam_id"] if anchor else None,
                    "to_tracklet_id": tracklet_id,
                    "to_cam": primary_tr["cam_id"],
                    "delta_t": dt,
                    "feasibility": feas,
                    "confirmed_rank": confirmed_rank,
                    "source": source,
                    "cos_sim": cos_sim,
                    "final_score": final_score,
                    "stage": stage,
                    "confirmed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            )

            if same_cam_merges > 0:
                gt.setdefault("botsort_merges", []).append(
                    {
                        "person_id": person_id,
                        "cam_id": primary_tr["cam_id"],
                        "tracklet_ids": to_add,
                        "merged_count": same_cam_merges,
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                )

            id_set = set(to_add)
            gt["skipped_tracklets"] = [x for x in gt.get("skipped_tracklets", []) if x not in id_set]
            gt["noise_tracklets"] = [x for x in gt.get("noise_tracklets", []) if x not in id_set]
            self._recompute_person_fields(person)
            self._save_gt(gt)
            return {"person": person, "state": self.get_state_summary()}

    def wizard_mark_tracklet(self, tracklet_id: str, status: str) -> Dict:
        """Mark a tracklet as `skipped`, `noise`, or restore to `pending`."""
        with self._lock:
            if tracklet_id not in self._tracklets_by_id:
                raise KeyError(f"Tracklet '{tracklet_id}' not found.")
            gt = self.load_gt()
            sk = [x for x in gt.get("skipped_tracklets", []) if x != tracklet_id]
            ns = [x for x in gt.get("noise_tracklets", []) if x != tracklet_id]
            if status == "skipped":
                sk.append(tracklet_id)
            elif status == "noise":
                ns.append(tracklet_id)
            elif status != "pending":
                raise ValueError(f"Invalid status '{status}'.")
            gt["skipped_tracklets"] = sk
            gt["noise_tracklets"] = ns
            self._save_gt(gt)
            return {"tracklet_id": tracklet_id, "status": status, "state": self.get_state_summary()}

    def wizard_remove_crop(self, tracklet_id: str, crop_rel: str) -> Dict:
        """Remove a bad / ID-switch crop frame from a tracklet (non-destructive on raw videos)."""
        with self._lock:
            tr = self._tracklets_by_id.get(tracklet_id)
            if not tr:
                raise KeyError(f"Tracklet '{tracklet_id}' not found.")
            gt = self.load_gt()
            rm_map = gt.setdefault("removed_crops", {})
            rm_list = rm_map.setdefault(tracklet_id, [])
            if crop_rel not in rm_list:
                rm_list.append(crop_rel)

            # Also keep in-memory & any assigned person's tracklet clean
            crops, best = self._filtered_crops(tr, gt)
            for p in gt.get("persons", []):
                changed = False
                for pt in p.get("tracklets", []):
                    if pt["tracklet_id"] == tracklet_id:
                        pt["crops"] = crops[:8]
                        pt["best_crop"] = best
                        changed = True
                if changed:
                    self._recompute_person_fields(p)
            self._save_gt(gt)
            return {"tracklet_id": tracklet_id, "remaining_crops": crops, "best_crop": best, "state": self.get_state_summary()}

    def wizard_set_camera_status(self, cam_id: str, status: str) -> Dict:
        """Mark a camera as `done`, `in_progress`, or `todo`."""
        with self._lock:
            if status not in ("done", "in_progress", "todo"):
                raise ValueError("status must be done | in_progress | todo")
            gt = self.load_gt()
            cs = gt.setdefault("camera_status", {})
            if status == "todo":
                cs.pop(cam_id, None)
            else:
                cs[cam_id] = status
            self._save_gt(gt)
            return {"cam_id": cam_id, "status": status, "state": self.get_state_summary()}
