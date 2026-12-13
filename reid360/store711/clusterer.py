"""Stage 2 & 3: TransReID-SSL ViT-B/16+ICS Embedding Extraction, Rev 4.0 Topology
Clustering, Distinct Person Counting, and Human-in-the-Loop Verification Store.
"""

from __future__ import annotations

import collections
import glob
import json
import os
import threading
import time
from typing import Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch

from reid360.studio.reid_engine import LiveReIDEngine
from .config import fmt_store_clock, get_slice_paths, load_topology_v4


def _all_pairs_hops(adjacency: Dict[str, List[str]]) -> Dict[Tuple[str, str], int]:
    """Compute shortest hop distances on the Rev 4.0 20-camera store graph."""
    dists: Dict[Tuple[str, str], int] = {}
    nodes = list(adjacency.keys())
    for src in nodes:
        q = collections.deque([(src, 0)])
        seen = {src}
        while q:
            u, d = q.popleft()
            dists[(src, u)] = d
            for v in adjacency.get(u, []):
                if v not in seen:
                    seen.add(v)
                    q.append((v, d + 1))
    return dists


def _intervals_overlap(a0: float, a1: float, b0: float, b1: float, tol: float = 2.5) -> bool:
    return min(a1, b1) - max(a0, b0) > tol


def _time_gap(a0: float, a1: float, b0: float, b1: float) -> float:
    if a1 < b0:
        return b0 - a1
    if b1 < a0:
        return a0 - b1
    return 0.0


# Camera pairs with TRUE physically overlapping FOV pixels (where 1 person can
# legitimately be visible in BOTH cameras at the exact same second).
# All other camera pairs CANNOT contain the same person simultaneously!
OVERLAPPING_FOV_PAIRS: Set[Tuple[str, str]] = {
    tuple(sorted(p))
    for p in [
        ("c02", "c05"),
        ("c04", "c05"),
        ("c07", "c20"),
        ("c18", "c19"),
        ("c03", "c19"),
        ("c09", "c10"),
        ("c10", "c11"),
        ("c12", "c13"),
        ("c14", "c16"),
        ("c15", "c16"),
        ("c17", "c09"),
        ("c17", "c12"),
        ("c17", "c14"),
        ("c17", "c18"),
        ("c09", "c12"),
        ("c12", "c14"),
    ]
}


def _violates_physics(
    ta: Dict,
    tb: Dict,
    hop_map: Dict[Tuple[str, str], int],
) -> bool:
    """Return True if tracklets ta and tb CANNOT physically be the same person."""
    ca, cb = ta["cam_id"], tb["cam_id"]
    s0a, s1a = ta["start_sec"], ta["end_sec"]
    s0b, s1b = tb["start_sec"], tb["end_sec"]

    # 1. Same camera: cannot overlap in time (> 2.0s)
    if ca == cb:
        return _intervals_overlap(s0a, s1a, s0b, s1b, tol=2.0)

    pair = (ca, cb) if ca < cb else (cb, ca)
    hop = hop_map.get((ca, cb), 99)

    # 2. Overlapping FOV pairs: simultaneous visibility IS physically valid!
    if pair in OVERLAPPING_FOV_PAIRS:
        return False

    # 3. Non-overlapping cameras: NEVER allowed to overlap in time (> 1.5s)!
    if _intervals_overlap(s0a, s1a, s0b, s1b, tol=1.5):
        return True

    # 4. Minimum physical walking time based on Rev 4.0 graph hop distance & floor change
    gap = _time_gap(s0a, s1a, s0b, s1b)
    cross_floor = int(ta.get("floor", 0)) != int(tb.get("floor", 0))
    if hop == 1:
        min_walk = 2.0 if cross_floor else 0.0  # stairs c18 <-> c02 takes >= 2s
    elif hop == 2:
        min_walk = 5.0 if cross_floor else 3.5
    else:
        min_walk = max(8.0, hop * 4.5) + (4.0 if cross_floor else 0.0)

    return gap < min_walk


class Store711Clusterer:
    """Runs Stage 2 (TransReID-SSL embeddings) and Stage 3 (Rev 4.0 Topology clustering)."""

    def __init__(
        self,
        slice_name: str = "slice_30m",
        model_name: str = "transreid_ssl_vit_base_ics",
        reid_threshold: float = 0.72,
        topology_gating: bool = True,
    ) -> None:
        self.slice_name = slice_name
        self.paths = get_slice_paths(slice_name)
        self.model_name = model_name
        self.reid_threshold = float(reid_threshold)
        self.topology_gating = bool(topology_gating)

    def load_all_tracklets(self) -> List[Dict]:
        tracklets: List[Dict] = []
        for p in sorted(glob.glob(os.path.join(self.paths["tracks_dir"], "c*.json"))):
            try:
                d = json.load(open(p, "r", encoding="utf-8"))
                if d.get("status") != "done":
                    continue
                for tr in d.get("tracklets", []):
                    tr_copy = dict(tr)
                    tr_copy["floor"] = int(d.get("floor", 0))
                    tr_copy["cam_short"] = d.get("short", tr["cam_id"])
                    tracklets.append(tr_copy)
            except Exception:
                continue
        tracklets.sort(key=lambda x: (x["start_sec"], x["cam_id"], x["local_id"]))
        return tracklets

    def run_stage2_embeddings(
        self,
        on_progress: Optional[Callable[[Dict], None]] = None,
    ) -> Tuple[List[Dict], np.ndarray]:
        """Extract L2-normalized TransReID-SSL embeddings for every tracklet."""
        tracklets = self.load_all_tracklets()
        if not tracklets:
            raise RuntimeError("No completed camera tracklets found for Stage 2.")

        t0 = time.perf_counter()
        engine = LiveReIDEngine(self.model_name)
        crops_root = self.paths["crops_dir"]

        embs = np.zeros((len(tracklets), engine.dim), dtype=np.float32)
        valid_indices: List[int] = []

        # Batch crops across tracklets for fast GPU utilization
        pending_imgs: List[np.ndarray] = []
        pending_owner: List[int] = []
        sums = np.zeros((len(tracklets), engine.dim), dtype=np.float32)
        counts = np.zeros(len(tracklets), dtype=np.int32)

        def _flush() -> None:
            if not pending_imgs:
                return
            vecs = engine.extract_crops(pending_imgs)
            for owner_i, vec in zip(pending_owner, vecs):
                sums[owner_i] += vec
                counts[owner_i] += 1
            pending_imgs.clear()
            pending_owner.clear()

        for i, tr in enumerate(tracklets):
            for rel in tr.get("crops", []):
                abs_p = os.path.join(crops_root, rel.replace("/", os.sep))
                if os.path.isfile(abs_p):
                    im = cv2.imread(abs_p)
                    if im is not None and im.size > 0:
                        pending_imgs.append(im)
                        pending_owner.append(i)
                        if len(pending_imgs) >= 32:
                            _flush()
            if on_progress and (i % 25 == 0 or i == len(tracklets) - 1):
                on_progress(
                    {
                        "stage": "embeddings",
                        "done": i + 1,
                        "total": len(tracklets),
                        "pct": round(100.0 * (i + 1) / max(1, len(tracklets)), 1),
                        "model": self.model_name,
                    }
                )
        _flush()

        for i in range(len(tracklets)):
            if counts[i] > 0:
                v = sums[i] / float(counts[i])
                n = float(np.linalg.norm(v))
                embs[i] = v / max(n, 1e-12)
                valid_indices.append(i)

        # Free GPU weights immediately after Stage 2
        del engine
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        emb_path = os.path.join(self.paths["embeddings_dir"], "tracklet_embeddings.npy")
        idx_path = os.path.join(self.paths["embeddings_dir"], "tracklet_index.json")
        np.save(emb_path, embs)
        with open(idx_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model": self.model_name,
                    "dim": int(embs.shape[1]),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "tracklets": tracklets,
                },
                f,
                indent=2,
            )
        return tracklets, embs

    def run_stage3_clustering(
        self,
        reid_threshold: Optional[float] = None,
        topology_gating: Optional[bool] = None,
        locked_clusters: Optional[List[Dict]] = None,
    ) -> Dict:
        """Cluster tracklets into Global Identities using Rev 5.0 2-Floor Store Topology.

        If `locked_clusters` is provided (e.g. human-confirmed shoppers/staff/mannequins),
        those clusters and their tracklets are preserved untouched and ONLY the remaining
        unverified tracklets are re-clustered.
        """
        thresh = self.reid_threshold if reid_threshold is None else float(reid_threshold)
        use_topo = self.topology_gating if topology_gating is None else bool(topology_gating)

        emb_path = os.path.join(self.paths["embeddings_dir"], "tracklet_embeddings.npy")
        idx_path = os.path.join(self.paths["embeddings_dir"], "tracklet_index.json")
        if not (os.path.isfile(emb_path) and os.path.isfile(idx_path)):
            all_tracklets, all_embs = self.run_stage2_embeddings()
        else:
            all_embs = np.load(emb_path).astype(np.float32)
            idx_data = json.load(open(idx_path, "r", encoding="utf-8"))
            all_tracklets = idx_data["tracklets"]

        locked = list(locked_clusters or [])
        locked_tids: Set[str] = {
            tr["tracklet_id"] for cl in locked for tr in cl.get("tracklets", [])
        }
        if locked_tids:
            keep_rows = [i for i, t in enumerate(all_tracklets) if t["tracklet_id"] not in locked_tids]
            tracklets = [all_tracklets[i] for i in keep_rows]
            embs = all_embs[keep_rows] if keep_rows else np.zeros((0, all_embs.shape[1]), dtype=np.float32)
        else:
            tracklets = all_tracklets
            embs = all_embs

        n = len(tracklets)
        topo = load_topology_v4()
        hop_map = _all_pairs_hops(topo.get("adjacency", {}))

        # Mean-center + L2-normalize using global dataset mean (consistent even when locking clusters)
        mu = all_embs.mean(axis=0, keepdims=True)
        ec = embs - mu if n > 0 else embs
        if n > 0:
            ec = ec / np.maximum(np.linalg.norm(ec, axis=1, keepdims=True), 1e-12)

        # Full centered cosine similarity matrix [N, N]
        sim_mat = np.clip(ec @ ec.T, -1.0, 1.0) if n > 0 else np.zeros((0, 0), dtype=np.float32)

        # Collect feasible candidate edges (i, j) with strict physics + topology gating
        min_sim = thresh - 0.03
        ii, jj = np.where(np.triu(sim_mat, k=1) >= min_sim)
        edges: List[Tuple[float, float, int, int, int]] = []
        for i_np, j_np in zip(ii, jj):
            i, j = int(i_np), int(j_np)
            ti = tracklets[i]
            tj = tracklets[j]

            # Hard physical exclusion (simultaneous in non-overlapping cams OR impossible teleport speed!)
            if _violates_physics(ti, tj, hop_map):
                continue

            ci, s0i, s1i = ti["cam_id"], ti["start_sec"], ti["end_sec"]
            cj, s0j, s1j = tj["cam_id"], tj["start_sec"], tj["end_sec"]
            raw_sim = float(sim_mat[i, j])
            gap = _time_gap(s0i, s1i, s0j, s1j)
            hop = 0 if ci == cj else hop_map.get((ci, cj), 99)

            if use_topo:
                if hop == 0:
                    # Same-camera re-entry / occlusion recovery
                    if gap > 90.0:
                        continue
                    req = thresh
                    score = raw_sim + 0.015
                elif hop == 1:
                    # Direct 1-hop physical neighbor (overlapping FOV or direct walkway/stairs)
                    if gap > 100.0:
                        continue
                    req = thresh - 0.025
                    score = raw_sim + 0.035
                elif hop == 2:
                    # 2-hop neighbor (in case person skipped 1 intermediate cam)
                    if gap > 120.0:
                        continue
                    req = thresh + 0.03
                    score = raw_sim
                else:
                    # Disallow direct 3+ hop teleports! Shoppers chain via 1-hop/2-hop paths.
                    continue
            else:
                if gap > 180.0:
                    continue
                req = thresh
                score = raw_sim

            if raw_sim >= req:
                edges.append((score, raw_sim, i, j, hop))

        # Sort strongest matches first & merge with strict cluster-wide physics + purity guards
        edges.sort(key=lambda x: -x[0])
        parent = list(range(n))
        members: Dict[int, List[int]] = {i: [i] for i in range(n)}
        protos: Dict[int, np.ndarray] = {i: ec[i].copy() for i in range(n)}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for score, raw_sim, i, j, hop in edges:
            ri, rj = find(i), find(j)
            if ri == rj:
                continue
            mi, mj = members[ri], members[rj]

            # 1. Prototype agreement guard (stops transitive drift!)
            proto_sim = float(np.dot(protos[ri], protos[rj]))
            if proto_sim < (thresh - 0.04):
                continue

            # 2. Cluster-wide physical consistency: EVERY pair across clusters must obey physics!
            conflict = False
            for a in mi:
                ta = tracklets[a]
                for b in mj:
                    if _violates_physics(ta, tracklets[b], hop_map):
                        conflict = True
                        break
                if conflict:
                    break
            if conflict:
                continue

            # 3. Complete-linkage / low-percentile purity guard (prevents lookalike snowballing)
            sub_sims = sim_mat[np.ix_(mi, mj)]
            if float(np.mean(sub_sims)) < (thresh - 0.04) or float(np.percentile(sub_sims, 15)) < (thresh - 0.12):
                continue

            # Merge rj into ri
            parent[rj] = ri
            members[ri].extend(mj)
            del members[rj]
            del protos[rj]
            new_p = np.mean(ec[members[ri]], axis=0)
            protos[ri] = new_p / max(float(np.linalg.norm(new_p)), 1e-12)

        # Build clean cluster objects sorted by multi-camera richness & earliest entry time
        raw_groups = list(members.values())
        raw_groups.sort(
            key=lambda g: (
                -len({tracklets[k]["cam_id"] for k in g}),
                min(tracklets[k]["start_sec"] for k in g),
            )
        )

        # Reserve existing IDs of locked clusters so newly clustered IDs never collide!
        used_nums = {
            int(c["cluster_id"].split("-")[1])
            for c in locked
            if "-" in c.get("cluster_id", "") and c["cluster_id"].split("-")[1].isdigit()
        }
        next_id_num = 1

        def _alloc_cid() -> str:
            nonlocal next_id_num
            while next_id_num in used_nums:
                next_id_num += 1
            cid_str = f"P-{next_id_num:04d}"
            used_nums.add(next_id_num)
            next_id_num += 1
            return cid_str

        clusters = []
        cluster_protos = []
        for grp in raw_groups:
            grp_sorted = sorted(grp, key=lambda k: (tracklets[k]["start_sec"], tracklets[k]["cam_id"]))
            t_list = [tracklets[k] for k in grp_sorted]
            proto = np.mean(ec[grp_sorted], axis=0)
            proto = proto / max(float(np.linalg.norm(proto)), 1e-12)
            cluster_protos.append(proto)

            cams_seen = []
            for t in t_list:
                if not cams_seen or cams_seen[-1] != t["cam_id"]:
                    cams_seen.append(t["cam_id"])
            floors = sorted({int(t["floor"]) for t in t_list})
            start_sec = min(t["start_sec"] for t in t_list)
            end_sec = max(t["end_sec"] for t in t_list)

            # Pick cleanest high-area crop as cover thumbnail
            cover_t = max(t_list, key=lambda t: t["avg_conf"] * (t["avg_area"] ** 0.5))

            # Auto-suggest label if every tracklet is static/staff candidate
            flags = {t.get("auto_flag", "normal") for t in t_list}
            if flags == {"static_candidate"}:
                auto_label = "mannequin"
            elif "staff_candidate" in flags and len(cams_seen) == 1:
                auto_label = "staff"
            else:
                auto_label = "unverified"

            clusters.append(
                {
                    "cluster_id": _alloc_cid(),
                    "label": auto_label,  # unverified | shopper | staff | mannequin | noise
                    "auto_suggested": auto_label,
                    "num_tracklets": len(t_list),
                    "unique_cameras": sorted({t["cam_id"] for t in t_list}),
                    "camera_path": cams_seen,
                    "floors": floors,
                    "visited_both_floors": len(floors) >= 2,
                    "first_sec": round(start_sec, 2),
                    "last_sec": round(end_sec, 2),
                    "first_clock": fmt_store_clock(start_sec),
                    "last_clock": fmt_store_clock(end_sec),
                    "dwell_sec": round(max(0.0, end_sec - start_sec), 1),
                    "cover_crop": cover_t["best_crop"],
                    "tracklets": t_list,
                    "suggestions": [],
                }
            )

        # Compute Top-5 nearest other clusters for 1-click Merge suggestions in Review UI
        if cluster_protos:
            p_mat = np.stack(cluster_protos, axis=0)
            c_sim = np.clip(p_mat @ p_mat.T, -1.0, 1.0)
            for i, cl in enumerate(clusters):
                row = c_sim[i].copy()
                row[i] = -1.0
                top_k = np.argsort(-row)[:5]
                sug = []
                for j in top_k:
                    if row[j] < 0.35:
                        continue
                    sug.append(
                        {
                            "cluster_id": clusters[j]["cluster_id"],
                            "similarity": round(float(row[j]) * 100.0, 1),
                            "cover_crop": clusters[j]["cover_crop"],
                            "camera_path": clusters[j]["camera_path"][:5],
                            "first_clock": clusters[j]["first_clock"],
                        }
                    )
                cl["suggestions"] = sug

        # Put all human-locked clusters right at the top untouched!
        final_clusters = locked + clusters

        payload = {
            "slice_name": self.slice_name,
            "model": self.model_name,
            "reid_threshold": thresh,
            "topology_gating": use_topo,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "summary": _compute_summary(final_clusters),
            "clusters": final_clusters,
        }
        with open(self.paths["clusters_json"], "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        # Initialize verified_gt.json if not yet created
        if not os.path.isfile(self.paths["verified_gt_json"]):
            with open(self.paths["verified_gt_json"], "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        return payload


def _compute_summary(clusters: List[Dict]) -> Dict:
    total_tracklets = sum(len(c["tracklets"]) for c in clusters)
    by_label = collections.Counter(c.get("label", "unverified") for c in clusters)
    cam_counts = collections.Counter()
    gf_ids, f1_ids, both_ids = 0, 0, 0
    multi_cam_ids = 0
    active_clusters = [c for c in clusters if c.get("label") not in ("mannequin", "noise")]
    for c in active_clusters:
        fl = set(c.get("floors", []))
        if 0 in fl:
            gf_ids += 1
        if 1 in fl:
            f1_ids += 1
        if 0 in fl and 1 in fl:
            both_ids += 1
        if len(c.get("unique_cameras", [])) >= 2:
            multi_cam_ids += 1
        for tr in c["tracklets"]:
            cam_counts[tr["cam_id"]] += 1

    shoppers_est = len(clusters) - by_label["staff"] - by_label["mannequin"] - by_label["noise"]
    return {
        "raw_botsort_tracklets": total_tracklets,
        "total_clusters": len(clusters),
        "distinct_shoppers_est": max(0, shoppers_est),
        "confirmed_shoppers": by_label["shopper"],
        "unverified": by_label["unverified"],
        "staff": by_label["staff"],
        "mannequin": by_label["mannequin"],
        "noise": by_label["noise"],
        "multi_cam_identities": multi_cam_ids,
        "ground_floor_visitors": gf_ids,
        "first_floor_visitors": f1_ids,
        "cross_floor_visitors": both_ids,
        "per_camera_tracklets": dict(sorted(cam_counts.items())),
    }


class VerifiedGTStore:
    """Thread-safe, memory-cached human-in-the-loop editor over verified_gt.json."""

    def __init__(self, slice_name: str = "slice_30m") -> None:
        self.paths = get_slice_paths(slice_name)
        self.backups_dir = os.path.join(self.paths["base"], "backups")
        os.makedirs(self.backups_dir, exist_ok=True)
        self._lock = threading.RLock()
        self._cache: Optional[Dict] = None
        self._cache_mtime: float = -1.0
        self._last_auto_backup: float = 0.0

    def create_backup(self, tag: str = "auto") -> Optional[str]:
        with self._lock:
            target = self.paths["verified_gt_json"]
            if not os.path.isfile(target):
                return None
            stamp = time.strftime("%Y%m%d_%H%M%S")
            bpath = os.path.join(self.backups_dir, f"verified_gt_{stamp}_{tag}.json")
            with open(target, "rb") as src_f, open(bpath, "wb") as dst_f:
                dst_f.write(src_f.read())
            # Keep last 25 backups cleanly
            bfiles = sorted(glob.glob(os.path.join(self.backups_dir, "verified_gt_*.json")))
            for old in bfiles[:-25]:
                try:
                    os.remove(old)
                except OSError:
                    pass
            return os.path.basename(bpath)

    def list_backups(self) -> List[str]:
        bfiles = sorted(glob.glob(os.path.join(self.backups_dir, "verified_gt_*.json")), reverse=True)
        return [os.path.basename(p) for p in bfiles]

    def restore_latest_backup(self) -> Dict:
        with self._lock:
            bfiles = sorted(glob.glob(os.path.join(self.backups_dir, "verified_gt_*.json")), reverse=True)
            if not bfiles:
                raise FileNotFoundError("No backup snapshots exist yet.")
            with open(bfiles[0], "r", encoding="utf-8") as f:
                data = json.load(f)
            return self.save(data, skip_backup=True)

    def load(self) -> Optional[Dict]:
        with self._lock:
            target = self.paths["verified_gt_json"]
            if not os.path.isfile(target):
                target = self.paths["clusters_json"]
            if not os.path.isfile(target):
                return None
            mtime = os.path.getmtime(target)
            if self._cache is not None and mtime == self._cache_mtime:
                return self._cache
            with open(target, "r", encoding="utf-8") as f:
                self._cache = json.load(f)
            self._cache_mtime = mtime
            return self._cache

    def save(self, data: Dict, skip_backup: bool = False) -> Dict:
        with self._lock:
            now_ts = time.time()
            if not skip_backup and (now_ts - self._last_auto_backup) >= 120.0:
                self.create_backup("auto")
                self._last_auto_backup = now_ts
            clusters = data.get("clusters", [])
            valid_ids = {c["cluster_id"] for c in clusters}
            # Scrub any merged/deleted IDs from every cluster's cached suggestions!
            for c in clusters:
                if c.get("suggestions"):
                    c["suggestions"] = [
                        sg for sg in c["suggestions"]
                        if sg.get("cluster_id") in valid_ids and sg.get("cluster_id") != c["cluster_id"]
                    ]
            data["summary"] = _compute_summary(clusters)
            data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            target = self.paths["verified_gt_json"]
            tmp = f"{target}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            # Retry atomic replace briefly in case Windows Defender scans the file
            last_err = None
            for attempt in range(8):
                try:
                    os.replace(tmp, target)
                    last_err = None
                    break
                except PermissionError as exc:
                    last_err = exc
                    time.sleep(0.06 * (attempt + 1))
            if last_err is not None:
                # Fallback direct write under lock if replace still blocked
                with open(target, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            self._cache = data
            self._cache_mtime = os.path.getmtime(target)
            return data

    def set_label(self, cluster_id: str, label: str) -> Dict:
        with self._lock:
            data = self.load()
            if not data:
                raise FileNotFoundError("Clusters not generated yet.")
            for c in data["clusters"]:
                if c["cluster_id"] == cluster_id:
                    c["label"] = label
                    break
            return self.save(data)

    def merge_clusters(self, target_id: str, source_id: str) -> Dict:
        with self._lock:
            if target_id == source_id:
                raise ValueError("Cannot merge cluster into itself.")
            data = self.load()
            if not data:
                raise FileNotFoundError("Clusters not generated yet.")
            tgt = next((c for c in data["clusters"] if c["cluster_id"] == target_id), None)
            src = next((c for c in data["clusters"] if c["cluster_id"] == source_id), None)
            if not tgt or not src:
                missing = target_id if not tgt else source_id
                raise KeyError(f"Cluster {missing} was already merged or does not exist.")
            merged_tr = sorted(
                tgt["tracklets"] + src["tracklets"],
                key=lambda x: (x["start_sec"], x["cam_id"]),
            )
            _rebuild_cluster_fields(tgt, merged_tr)
            if tgt["label"] == "unverified":
                tgt["label"] = "shopper"
            data["clusters"] = [c for c in data["clusters"] if c["cluster_id"] != source_id]
            return self.save(data)

    def split_tracklet(self, cluster_id: str, tracklet_id: str) -> Dict:
        with self._lock:
            data = self.load()
            if not data:
                raise FileNotFoundError("Clusters not generated yet.")
            cl = next((c for c in data["clusters"] if c["cluster_id"] == cluster_id), None)
            if not cl or len(cl["tracklets"]) < 2:
                raise ValueError("Need at least 2 tracklets to split.")
            target_tr = next((t for t in cl["tracklets"] if t["tracklet_id"] == tracklet_id), None)
            if not target_tr:
                raise KeyError("Tracklet not found.")
            remaining = [t for t in cl["tracklets"] if t["tracklet_id"] != tracklet_id]
            _rebuild_cluster_fields(cl, remaining)

            existing_nums = [int(c["cluster_id"].split("-")[1]) for c in data["clusters"] if "-" in c["cluster_id"]]
            next_num = (max(existing_nums) if existing_nums else 0) + 1
            new_cl = {
                "cluster_id": f"P-{next_num:04d}",
                "label": "unverified",
                "auto_suggested": "unverified",
                "suggestions": [],
                "tracklets": [],
            }
            _rebuild_cluster_fields(new_cl, [target_tr])
            data["clusters"].insert(0, new_cl)
            return self.save(data)

    def remove_crop(self, cluster_id: str, tracklet_id: str, crop_rel: str) -> Dict:
        with self._lock:
            data = self.load()
            if not data:
                raise FileNotFoundError("Clusters not generated yet.")
            cl = next((c for c in data["clusters"] if c["cluster_id"] == cluster_id), None)
            if not cl:
                raise KeyError("Cluster not found.")
            tr = next((t for t in cl["tracklets"] if t["tracklet_id"] == tracklet_id), None)
            if not tr:
                raise KeyError("Tracklet not found.")
            crops = [c for c in tr.get("crops", []) if c != crop_rel]
            if not crops:
                raise ValueError("Cannot remove the last remaining crop of a tracklet (use Split Out instead).")
            tr["crops"] = crops
            if tr.get("best_crop") == crop_rel:
                tr["best_crop"] = crops[0]
            _rebuild_cluster_fields(cl, cl["tracklets"])
            return self.save(data)

    def merge_many(self, cluster_ids: List[str]) -> Dict:
        """Merge 2+ selected clusters into a single Global Identity."""
        with self._lock:
            unique_ids = list(dict.fromkeys(cluster_ids))
            if len(unique_ids) < 2:
                raise ValueError("Select at least 2 clusters to merge.")
            data = self.load()
            if not data:
                raise FileNotFoundError("Clusters not generated yet.")
            by_id = {c["cluster_id"]: c for c in data["clusters"]}
            found = [by_id[cid] for cid in unique_ids if cid in by_id]
            if len(found) < 2:
                raise KeyError("Selected cluster IDs were already merged or not found.")
            found.sort(key=lambda c: c["first_sec"])
            anchor = found[0]
            drop_set = {c["cluster_id"] for c in found[1:]}
            all_tr = []
            for c in found:
                all_tr.extend(c["tracklets"])
            all_tr.sort(key=lambda x: (x["start_sec"], x["cam_id"]))
            _rebuild_cluster_fields(anchor, all_tr)
            if anchor["label"] == "unverified":
                anchor["label"] = "shopper"
            data["clusters"] = [c for c in data["clusters"] if c["cluster_id"] not in drop_set]
            saved = self.save(data)
            return {"merged_id": anchor["cluster_id"], "data": saved}

    def label_many(self, cluster_ids: List[str], label: str) -> Dict:
        with self._lock:
            id_set = set(cluster_ids)
            data = self.load()
            if not data:
                raise FileNotFoundError("Clusters not generated yet.")
            for c in data["clusters"]:
                if c["cluster_id"] in id_set:
                    c["label"] = label
            return self.save(data)

    def find_similar(self, cluster_id: str, top_k: int = 8) -> List[Dict]:
        """Compute live mean-centered TransReID-SSL similarity against all other clusters."""
        data = self.load()
        if not data:
            return []
        emb_path = os.path.join(self.paths["embeddings_dir"], "tracklet_embeddings.npy")
        idx_path = os.path.join(self.paths["embeddings_dir"], "tracklet_index.json")
        if not (os.path.isfile(emb_path) and os.path.isfile(idx_path)):
            return []
        embs = np.load(emb_path).astype(np.float32)
        idx_d = json.load(open(idx_path, "r", encoding="utf-8"))
        tid_to_row = {t["tracklet_id"]: i for i, t in enumerate(idx_d.get("tracklets", []))}

        # Mean-center embeddings identically to Stage 3
        ec = embs - embs.mean(axis=0, keepdims=True)
        ec = ec / np.maximum(np.linalg.norm(ec, axis=1, keepdims=True), 1e-12)

        def _proto(cl: Dict) -> Optional[np.ndarray]:
            rows = [tid_to_row[t["tracklet_id"]] for t in cl.get("tracklets", []) if t["tracklet_id"] in tid_to_row]
            if not rows:
                return None
            p = np.mean(ec[rows], axis=0)
            return p / max(float(np.linalg.norm(p)), 1e-12)

        target_cl = next((c for c in data["clusters"] if c["cluster_id"] == cluster_id), None)
        if not target_cl:
            return []
        tp = _proto(target_cl)
        if tp is None:
            return []

        scored = []
        for c in data["clusters"]:
            if c["cluster_id"] == cluster_id:
                continue
            cp = _proto(c)
            if cp is None:
                continue
            sim = float(np.dot(tp, cp))
            scored.append((sim, c))
        scored.sort(key=lambda x: -x[0])
        out = []
        for sim, c in scored[:top_k]:
            out.append(
                {
                    "cluster_id": c["cluster_id"],
                    "similarity": round(sim * 100.0, 1),
                    "cover_crop": c["cover_crop"],
                    "camera_path": c["camera_path"][:5],
                    "first_clock": c["first_clock"],
                }
            )
        return out


def prune_tracklet_outliers(
    slice_name: str = "slice_30m",
    min_medoid_sim: float = 0.56,
) -> Dict:
    """Detect & strip single-frame BoT-SORT ID-switch outlier crops inside each tracklet.

    Uses fast GPU OSNet AIN-x1.0 (500 FPS, ~25s for all 30-min crops) to compare
    the crops inside each tracklet against its medoid crop and remove obvious
    passing-person intruders (e.g., another shopper crossing in front).
    """
    paths = get_slice_paths(slice_name)
    idx_path = os.path.join(paths["embeddings_dir"], "tracklet_index.json")
    gt_store = VerifiedGTStore(slice_name)
    gt_data = gt_store.load()
    if not gt_data:
        raise FileNotFoundError("No clusters found to clean.")

    crops_root = paths["crops_dir"]
    # Collect all multi-crop tracklets (>= 3 crops)
    tr_by_id: Dict[str, Dict] = {}
    for cl in gt_data.get("clusters", []):
        for tr in cl.get("tracklets", []):
            tr_by_id[tr["tracklet_id"]] = tr

    crop_keys: List[Tuple[str, str]] = []
    imgs: List[np.ndarray] = []
    for tid, tr in tr_by_id.items():
        if len(tr.get("crops", [])) < 3:
            continue
        for rel in tr["crops"]:
            abs_p = os.path.join(crops_root, rel.replace("/", os.sep))
            if os.path.isfile(abs_p):
                im = cv2.imread(abs_p)
                if im is not None and im.size > 0:
                    crop_keys.append((tid, rel))
                    imgs.append(im)

    if not imgs:
        return {"pruned_crops": 0, "affected_tracklets": 0, "data": gt_data}

    engine = LiveReIDEngine("osnet_ain_x1_0")
    all_vecs = []
    for start in range(0, len(imgs), 64):
        all_vecs.append(engine.extract_crops(imgs[start : start + 64]))
    del engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mat = np.concatenate(all_vecs, axis=0)
    # Mean-center + L2-normalize across all crops for calibrated intra-tracklet similarity
    mat = mat - mat.mean(axis=0, keepdims=True)
    mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)

    by_tid: Dict[str, List[Tuple[str, np.ndarray]]] = collections.defaultdict(list)
    for (tid, rel), vec in zip(crop_keys, mat):
        by_tid[tid].append((rel, vec))

    pruned_crops = 0
    affected_tracklets = 0
    pruned_map: Dict[str, List[str]] = {}

    for tid, items in by_tid.items():
        if len(items) < 3:
            continue
        vecs = np.stack([v for _, v in items], axis=0)
        smat = vecs @ vecs.T
        # Medoid = crop with highest average similarity to all other crops in this tracklet
        avg_s = (smat.sum(axis=1) - 1.0) / max(1, len(items) - 1)
        medoid_i = int(np.argmax(avg_s))
        medoid_sims = smat[medoid_i]
        # Prune any crop whose similarity to the medoid is way below normal intra-tracklet agreement
        keep = [rel for idx, (rel, _) in enumerate(items) if idx == medoid_i or float(medoid_sims[idx]) >= min_medoid_sim]
        if len(keep) < 2:
            # Always keep top 2 closest to medoid
            top2 = np.argsort(-medoid_sims)[:2]
            keep = [items[i][0] for i in sorted(top2.tolist())]
        if len(keep) < len(items):
            pruned_crops += len(items) - len(keep)
            affected_tracklets += 1
            pruned_map[tid] = keep
            tr = tr_by_id[tid]
            tr["crops"] = keep
            if tr.get("best_crop") not in keep:
                tr["best_crop"] = keep[0]

    # Rebuild cluster cover crops & persist to verified_gt.json + tracklet_index.json
    for cl in gt_data.get("clusters", []):
        _rebuild_cluster_fields(cl, cl["tracklets"])
    saved = gt_store.save(gt_data)

    if os.path.isfile(idx_path) and pruned_map:
        idx_d = json.load(open(idx_path, "r", encoding="utf-8"))
        for tr in idx_d.get("tracklets", []):
            if tr["tracklet_id"] in pruned_map:
                tr["crops"] = pruned_map[tr["tracklet_id"]]
                if tr.get("best_crop") not in tr["crops"]:
                    tr["best_crop"] = tr["crops"][0]
        with open(idx_path, "w", encoding="utf-8") as f:
            json.dump(idx_d, f, indent=2)

    return {
        "pruned_crops": pruned_crops,
        "affected_tracklets": affected_tracklets,
        "data": saved,
    }


def _rebuild_cluster_fields(cl: Dict, tracklets: List[Dict]) -> None:
    cl["tracklets"] = tracklets
    cl["num_tracklets"] = len(tracklets)
    cams_seen = []
    for t in tracklets:
        if not cams_seen or cams_seen[-1] != t["cam_id"]:
            cams_seen.append(t["cam_id"])
    cl["unique_cameras"] = sorted({t["cam_id"] for t in tracklets})
    cl["camera_path"] = cams_seen
    floors = sorted({int(t.get("floor", 0)) for t in tracklets})
    cl["floors"] = floors
    cl["visited_both_floors"] = len(floors) >= 2
    s0 = min(t["start_sec"] for t in tracklets)
    s1 = max(t["end_sec"] for t in tracklets)
    cl["first_sec"] = round(s0, 2)
    cl["last_sec"] = round(s1, 2)
    cl["first_clock"] = fmt_store_clock(s0)
    cl["last_clock"] = fmt_store_clock(s1)
    cl["dwell_sec"] = round(max(0.0, s1 - s0), 1)
    best = max(tracklets, key=lambda t: t["avg_conf"] * (t["avg_area"] ** 0.5))
    cl["cover_crop"] = best["best_crop"]
