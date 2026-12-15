"""SRS/SDS v4 Core Algorithms for ReID-360 (Algorithms 1-6).

Implements the exact six algorithms specified in `SRS_SDS_Revised_v4.docx` with
two real-world 711 Super Store refinements:
  1. Overlapping FOV pairs (`OVERLAPPING_FOV_PAIRS`) permit small negative/zero
     `delta_t` in Algorithm 4 (`ValidateTransition`), while non-overlapping pairs
     enforce strict physical minimum walking times.
  2. Algorithm 4 can be applied as a *pre-filter* inside Algorithm 3
     (`TopologyConstrainedReID`) so physically impossible teleports are rejected
     *before* visual ranking, and `beta = 0.0` disables frequency-weight bias
     for high-entropy open-retail environments (supermarket ablation).

Pure Python + NumPy only (no GPU required) so unit tests and GitHub Actions CI
execute in milliseconds.
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

# Camera pairs in 711 MaxBachat Super Store (Rev 5.0) whose fields of view share
# real overlapping floor pixels (a shopper can legitimately appear in both at once).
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

# Cross-floor bridge pairs in 711 Rev 5.0 (Ground Floor <-> First Floor staircase).
STAIR_BRIDGES: Set[Tuple[str, str]] = {tuple(sorted(("c18", "c02")))}


# =============================================================================
# Algorithm 1: TrackletEmbedding
# =============================================================================
@dataclass
class CropSample:
    """Metadata + optional embedding for a single detected person crop."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    frame_size: Tuple[int, int]      # (frame_w, frame_h)
    embedding: Optional[np.ndarray] = None
    timestamp: float = 0.0
    quality: float = 1.0


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError("Cannot L2-normalize a zero-norm embedding vector.")
    return (arr / norm).astype(np.float32)


def select_tracklet_crops(
    crops: Sequence[CropSample],
    n_max: Optional[int] = 16,
    h_min: int = 64,
    edge_margin: int = 2,
    dedup_cosine_thresh: Optional[float] = None,
) -> List[CropSample]:
    """Select clean, temporally diverse crops from a tracklet (Algorithm 1 steps 1-4).

    - Rejects empty tracklets with ValueError (UT-03).
    - Filters out crops with height < `h_min` or touching frame borders.
    - Falls back to the largest crop if all crops fail filtering.
    - Optionally drops near-duplicate consecutive frames (when embeddings are
      attached and `dedup_cosine_thresh` is set, e.g. 0.985 for benchmark testing).
    - If `n_max` is provided and `len(kept) > n_max`, subsamples `n_max` crops
      spread evenly over time. Pass `n_max=None` to keep ALL valid crops (rich mode).
    """
    if not crops:
        raise ValueError("Empty tracklet: at least one crop is required.")

    def _height(c: CropSample) -> int:
        return max(0, int(c.bbox[3]) - int(c.bbox[1]))

    def _area(c: CropSample) -> int:
        return max(0, int(c.bbox[2]) - int(c.bbox[0])) * _height(c)

    def _touches_edge(c: CropSample) -> bool:
        x1, y1, x2, y2 = c.bbox
        fw, fh = c.frame_size
        return (
            x1 <= edge_margin
            or y1 <= edge_margin
            or x2 >= (fw - edge_margin)
            or y2 >= (fh - edge_margin)
        )

    kept = [c for c in crops if _height(c) >= h_min and not _touches_edge(c)]
    if not kept:
        kept = [max(crops, key=_area)]

    kept = sorted(kept, key=lambda c: c.timestamp)

    # Optional near-duplicate frame dropping (used in testing/benchmark mode)
    if dedup_cosine_thresh is not None and len(kept) > 1:
        deduped: List[CropSample] = [kept[0]]
        last_emb = _l2_normalize(kept[0].embedding) if kept[0].embedding is not None else None
        for item in kept[1:]:
            if item.embedding is not None and last_emb is not None:
                cur_emb = _l2_normalize(item.embedding)
                if float(np.dot(last_emb, cur_emb)) >= dedup_cosine_thresh:
                    continue
                last_emb = cur_emb
            deduped.append(item)
        kept = deduped

    if n_max is not None and n_max > 0 and len(kept) > n_max:
        indices = np.linspace(0, len(kept) - 1, num=n_max, dtype=int)
        # Preserve order while deduplicating indices if any
        seen_idx: Set[int] = set()
        sampled: List[CropSample] = []
        for idx in indices:
            ii = int(idx)
            if ii not in seen_idx:
                seen_idx.add(ii)
                sampled.append(kept[ii])
        kept = sampled

    return kept


def compute_tracklet_embedding(
    crops: Sequence[CropSample],
    embedder: Optional[Callable[[CropSample], np.ndarray]] = None,
    n_max: Optional[int] = 16,
    h_min: int = 64,
    edge_margin: int = 2,
    dedup_cosine_thresh: Optional[float] = None,
    prune_outlier_sim: Optional[float] = None,
) -> np.ndarray:
    """Algorithm 1 (TrackletEmbedding): Produce one unit-norm embedding q in R^d.

    Works either with precomputed `CropSample.embedding` vectors or a callable
    `embedder(crop) -> np.ndarray`. Optionally applies medoid outlier pruning
    (`prune_outlier_sim`, e.g., 0.56) to reject BoT-SORT ID-switch frames before
    mean pooling.
    """
    selected = select_tracklet_crops(
        crops=crops,
        n_max=n_max,
        h_min=h_min,
        edge_margin=edge_margin,
        dedup_cosine_thresh=dedup_cosine_thresh,
    )

    embs: List[np.ndarray] = []
    for c in selected:
        raw = c.embedding if c.embedding is not None else (embedder(c) if embedder is not None else None)
        if raw is None:
            raise ValueError("CropSample has no precomputed embedding and no embedder was provided.")
        embs.append(_l2_normalize(raw))

    mat = np.stack(embs, axis=0)

    # Optional intra-tracklet medoid outlier pruning (drops single-frame ID switches)
    if prune_outlier_sim is not None and mat.shape[0] >= 3:
        sim_mat = mat @ mat.T
        medoid_idx = int(np.argmax(sim_mat.mean(axis=1)))
        keep_mask = sim_mat[medoid_idx] >= float(prune_outlier_sim)
        if int(keep_mask.sum()) >= 1:
            mat = mat[keep_mask]

    pooled = mat.mean(axis=0)
    return _l2_normalize(pooled)


# =============================================================================
# Algorithms 2, 4, 5: Directed Weighted Topology Graph + Validation + Learning
# =============================================================================
@dataclass
class TopologyEdge:
    src: str
    dst: str
    t_min_s: float = 1.5
    t_max_s: float = 240.0
    frequency: int = 1
    last_observed_s: float = 0.0
    last_delta_s: Optional[float] = None
    samples: List[float] = field(default_factory=list)


class TopologyGraph:
    """Directed weighted camera network graph implementing Algorithms 2, 4, and 5."""

    def __init__(
        self,
        nodes: Iterable[str],
        edges: Iterable[TopologyEdge],
        decay_lambda: float = 0.0001925,  # ln(2)/3600 -> 1-hour half-life
        overlapping_pairs: Optional[Set[Tuple[str, str]]] = None,
    ) -> None:
        self.nodes: Set[str] = set(nodes)
        self.edges: Dict[Tuple[str, str], TopologyEdge] = {}
        self.out_adj: Dict[str, List[str]] = {n: [] for n in self.nodes}
        self.decay_lambda = float(decay_lambda)
        self.overlapping_pairs: Set[Tuple[str, str]] = (
            set(overlapping_pairs) if overlapping_pairs is not None else set(OVERLAPPING_FOV_PAIRS)
        )
        for e in edges:
            self.nodes.add(e.src)
            self.nodes.add(e.dst)
            self.out_adj.setdefault(e.src, [])
            self.out_adj.setdefault(e.dst, [])
            self.edges[(e.src, e.dst)] = e
            if e.dst not in self.out_adj[e.src]:
                self.out_adj[e.src].append(e.dst)

    @classmethod
    def from_store_topology(
        cls,
        topo_json: Dict,
        decay_lambda: float = 0.0001925,
        default_t_max_s: float = 1800.0,
    ) -> "TopologyGraph":
        """Build a directed graph from 711 Rev 5.0 `topology_v5.json`."""
        nodes = [c["id"] for c in topo_json.get("cameras", [])]
        edges: List[TopologyEdge] = []
        seen: Set[Tuple[str, str]] = set()
        for c in topo_json.get("cameras", []):
            src = c["id"]
            for dst in c.get("neighbors", []):
                if src == dst or (src, dst) in seen:
                    continue
                seen.add((src, dst))
                pair = tuple(sorted((src, dst)))
                if pair in OVERLAPPING_FOV_PAIRS:
                    t_min = -5.0
                elif pair in STAIR_BRIDGES:
                    t_min = 8.0
                else:
                    t_min = 2.5
                edges.append(
                    TopologyEdge(
                        src=src,
                        dst=dst,
                        t_min_s=t_min,
                        t_max_s=default_t_max_s,
                        frequency=1,
                    )
                )
        return cls(nodes=nodes, edges=edges, decay_lambda=decay_lambda)

    # --- BFS Reachability Helpers (UT-04, UT-05) ---
    def bfs_depth(self, src: str, max_depth: int) -> Dict[str, int]:
        """Return `{cam_id: hop_distance}` for all reachable cameras with `1 <= hop <= max_depth`."""
        if src not in self.nodes or max_depth <= 0:
            return {}
        visited: Dict[str, int] = {}
        q: collections.deque[Tuple[str, int]] = collections.deque([(src, 0)])
        seen: Set[str] = {src}
        while q:
            u, d = q.popleft()
            if d >= max_depth:
                continue
            for v in self.out_adj.get(u, []):
                if v not in seen:
                    seen.add(v)
                    visited[v] = d + 1
                    q.append((v, d + 1))
        return visited

    def shortest_path(self, src: str, dst: str) -> Optional[List[str]]:
        """Shortest directed path `[src, ..., dst]`, or None if unreachable."""
        if src not in self.nodes or dst not in self.nodes:
            return None
        if src == dst:
            return [src]
        q: collections.deque[List[str]] = collections.deque([[src]])
        seen: Set[str] = {src}
        while q:
            path = q.popleft()
            u = path[-1]
            for v in self.out_adj.get(u, []):
                if v == dst:
                    return path + [v]
                if v not in seen:
                    seen.add(v)
                    q.append(path + [v])
        return None

    # --- Algorithm 2: EdgeWeight (UT-06, UT-07) ---
    def edge_weight(
        self,
        src: str,
        dst: str,
        elapsed_since_obs_s: float = 0.0,
        delta_s: Optional[float] = None,
    ) -> float:
        """Algorithm 2: `w = N * exp(-lambda * t) * f(delta in [t_min, t_max])`."""
        e = self.edges.get((src, dst))
        if e is None:
            return 0.0
        check_delta = delta_s if delta_s is not None else e.last_delta_s
        if check_delta is not None and not (e.t_min_s <= check_delta <= e.t_max_s):
            return 0.0
        t = max(0.0, float(elapsed_since_obs_s))
        return float(e.frequency) * math.exp(-self.decay_lambda * t)

    def normalized_out_weights(self, src: str, now_s: Optional[float] = None) -> Dict[str, float]:
        """Return normalized outgoing edge weights `w_hat(src -> X)` summing to 1.0."""
        outs = self.out_adj.get(src, [])
        if not outs:
            return {}
        raw: Dict[str, float] = {}
        for dst in outs:
            e = self.edges[(src, dst)]
            elapsed = max(0.0, (now_s - e.last_observed_s)) if now_s is not None else 0.0
            raw[dst] = self.edge_weight(src, dst, elapsed_since_obs_s=elapsed)
        total = sum(raw.values())
        if total <= 1e-12:
            # Uniform fallback so weights are never NaN
            u = 1.0 / len(outs)
            return {dst: u for dst in outs}
        return {dst: val / total for dst, val in raw.items()}

    def path_weight(self, src: str, dst: str, now_s: Optional[float] = None) -> float:
        """Normalized transition weight for 1-hop or 2-hop target camera `dst` from `src`."""
        if src == dst:
            return 0.0
        w1 = self.normalized_out_weights(src, now_s=now_s)
        if dst in w1:
            return w1[dst]
        # 2-hop: best intermediate path product
        best = 0.0
        for mid, p1 in w1.items():
            w2 = self.normalized_out_weights(mid, now_s=now_s)
            if dst in w2:
                best = max(best, p1 * w2[dst])
        return best

    # --- Algorithm 4: ValidateTransition ---
    def validate_transition(
        self,
        from_cam: str,
        to_cam: str,
        exit_time_s: float,
        entry_time_s: float,
    ) -> Tuple[str, float, Optional[Tuple[float, float]]]:
        """Algorithm 4: Returns `(status, delta_t, window)` where status is
        `FEASIBLE`, `INFEASIBLE`, or `UNVERIFIED`.
        """
        delta_t = float(entry_time_s) - float(exit_time_s)
        if from_cam == to_cam:
            # Same-camera re-appearance after exit (must not overlap heavily)
            if delta_t >= -1.5:
                return ("FEASIBLE", delta_t, (-1.5, 1800.0))
            return ("INFEASIBLE", delta_t, (-1.5, 1800.0))

        pair = tuple(sorted((from_cam, to_cam)))
        is_overlap = pair in self.overlapping_pairs

        path = self.shortest_path(from_cam, to_cam)
        if path is None:
            return ("UNVERIFIED", delta_t, None)

        # Sum [t_min, t_max] along shortest path edges
        t_min_sum = 0.0
        t_max_sum = 0.0
        for u, v in zip(path[:-1], path[1:]):
            e = self.edges[(u, v)]
            t_min_sum += e.t_min_s
            t_max_sum += e.t_max_s

        # Non-overlapping pairs cannot have delta_t <= 0
        if not is_overlap and delta_t <= 0.0:
            return ("INFEASIBLE", delta_t, (t_min_sum, t_max_sum))

        if t_min_sum <= delta_t <= t_max_sum:
            return ("FEASIBLE", delta_t, (t_min_sum, t_max_sum))
        return ("INFEASIBLE", delta_t, (t_min_sum, t_max_sum))

    # --- Algorithm 5: UpdateEdge ---
    def update_edge(
        self,
        from_cam: str,
        to_cam: str,
        delta_t: float,
        validation_status: str,
        stage: str,
        score: float,
        margin: float,
        now_s: float,
        tau_upd: float = 0.72,
        delta_m: float = 0.06,
    ) -> Optional[float]:
        """Algorithm 5: Guarded edge-weight update (only feasible, local, high-margin matches)."""
        if validation_status != "FEASIBLE" or stage == "global":
            return None
        if score < tau_upd or margin < delta_m:
            return None
        e = self.edges.get((from_cam, to_cam))
        if e is None:
            return None
        e.frequency += 1
        e.samples.append(float(delta_t))
        e.last_delta_s = float(delta_t)
        e.last_observed_s = float(now_s)
        return self.edge_weight(from_cam, to_cam, elapsed_since_obs_s=0.0, delta_s=delta_t)


# =============================================================================
# Algorithm 3: TopologyConstrainedReID (with Algo 4 Pre-Filter + beta=0 mode)
# =============================================================================
@dataclass
class GalleryCandidate:
    candidate_id: str
    cam_id: str
    embedding: np.ndarray
    entry_time_s: float
    exit_time_s: float
    meta: Dict = field(default_factory=dict)


@dataclass
class RankedMatch:
    candidate_id: str
    cam_id: str
    hop: int
    stage: str               # depth1 | depth2 | global
    cos_sim: float
    edge_weight: float
    final_score: float
    delta_t: float
    feasibility: str         # FEASIBLE | INFEASIBLE | UNVERIFIED
    meta: Dict = field(default_factory=dict)


class TopologyConstrainedReID:
    """Algorithm 3 with integrated Algorithm 4 travel-time pre-filtering.

    Parameters
    ----------
    graph : TopologyGraph
        Directed weighted camera topology graph.
    tau1, tau2, tau3 : float
        Acceptance thresholds for depth-1, depth-2, and global fallback stages.
        Recommended monotonic ordering: `tau1 <= tau2 <= tau3` (trust adjacent
        neighbors more readily than far-away jumps).
    beta : float
        Topology edge-weight bonus multiplier (`0.0` = supermarket mode without
        frequency bias; `0.05..0.25` = corridor mode with Algo 2 bonus).
    gamma : float
        Depth-2 bonus decay factor in `(0, 1]`.
    prefilter_feasible : bool
        When True (recommended), runs Algorithm 4 BEFORE scoring to eliminate
        physically impossible transitions up front.
    """

    def __init__(
        self,
        graph: TopologyGraph,
        tau1: float = 0.62,
        tau2: float = 0.68,
        tau3: float = 0.76,
        beta: float = 0.0,
        gamma: float = 0.5,
        prefilter_feasible: bool = True,
    ) -> None:
        self.graph = graph
        self.tau1 = float(tau1)
        self.tau2 = float(tau2)
        self.tau3 = float(tau3)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.prefilter_feasible = bool(prefilter_feasible)

    def _score_pool(
        self,
        q_norm: np.ndarray,
        exit_cam: str,
        exit_time_s: float,
        pool: Sequence[GalleryCandidate],
        hops_map: Dict[str, int],
        stage: str,
        now_s: Optional[float],
    ) -> List[RankedMatch]:
        ranked: List[RankedMatch] = []
        for cand in pool:
            feas, dt, _win = self.graph.validate_transition(
                from_cam=exit_cam,
                to_cam=cand.cam_id,
                exit_time_s=exit_time_s,
                entry_time_s=cand.entry_time_s,
            )
            if self.prefilter_feasible and feas == "INFEASIBLE":
                continue

            c_norm = _l2_normalize(cand.embedding)
            cos = float(np.dot(q_norm, c_norm))
            hop = hops_map.get(cand.cam_id, 99) if cand.cam_id != exit_cam else 0

            if stage in ("depth1", "depth2") and hop in (1, 2):
                w_hat = self.graph.path_weight(exit_cam, cand.cam_id, now_s=now_s)
                bonus = self.beta * (self.gamma ** (hop - 1)) * w_hat
            else:
                w_hat = 0.0
                bonus = 0.0

            final_s = cos * (1.0 + bonus)
            ranked.append(
                RankedMatch(
                    candidate_id=cand.candidate_id,
                    cam_id=cand.cam_id,
                    hop=hop,
                    stage=stage,
                    cos_sim=round(cos, 4),
                    edge_weight=round(w_hat, 4),
                    final_score=round(final_s, 4),
                    delta_t=round(dt, 2),
                    feasibility=feas,
                    meta=cand.meta,
                )
            )
        ranked.sort(key=lambda r: r.final_score, reverse=True)
        return ranked

    def search_staged(
        self,
        query_emb: np.ndarray,
        exit_cam: str,
        exit_time_s: float,
        gallery: Sequence[GalleryCandidate],
        top_k: int = 5,
        now_s: Optional[float] = None,
        allow_same_cam: bool = False,
    ) -> Dict:
        """Run full Depth-1 -> Depth-2 -> Global search (Algorithm 3 + Algorithm 4).

        Returns a dict containing:
          - `decision`: `"ACCEPT"` or `"NEW"`
          - `accepted_stage`: `"depth1" | "depth2" | "global" | None`
          - `best`: top `RankedMatch` or None
          - `margin`: gap between #1 and #2 scores
          - `top_k`: merged best ranked matches (up to `top_k`)
          - `candidates_searched`: number of candidates evaluated (for Candidate Reduction %)
          - `total_gallery`: total candidates in gallery
        """
        q_norm = _l2_normalize(query_emb)
        by_cam: Dict[str, List[GalleryCandidate]] = collections.defaultdict(list)
        for cand in gallery:
            if not allow_same_cam and cand.cam_id == exit_cam:
                continue
            by_cam[cand.cam_id].append(cand)

        d1_map = self.graph.bfs_depth(exit_cam, max_depth=1)
        d2_full = self.graph.bfs_depth(exit_cam, max_depth=2)
        d2_only = {c: h for c, h in d2_full.items() if c not in d1_map}

        searched_ids: Set[str] = set()
        all_scored: Dict[str, RankedMatch] = {}

        def _collect(cams: Iterable[str]) -> List[GalleryCandidate]:
            out: List[GalleryCandidate] = []
            for cid in cams:
                for cand in by_cam.get(cid, []):
                    if cand.candidate_id not in searched_ids:
                        searched_ids.add(cand.candidate_id)
                        out.append(cand)
            return out

        def _best_and_margin(matches: List[RankedMatch]) -> Tuple[Optional[RankedMatch], float]:
            if not matches:
                return None, 0.0
            if len(matches) == 1:
                return matches[0], float(matches[0].final_score)
            return matches[0], round(matches[0].final_score - matches[1].final_score, 4)

        # Stage 1: Depth-1 neighbors
        pool1 = _collect(d1_map.keys())
        r1 = self._score_pool(q_norm, exit_cam, exit_time_s, pool1, d1_map, "depth1", now_s)
        for m in r1:
            all_scored[m.candidate_id] = m
        best1, margin1 = _best_and_margin(r1)
        if best1 is not None and best1.final_score >= self.tau1:
            return {
                "decision": "ACCEPT",
                "accepted_stage": "depth1",
                "best": best1,
                "margin": margin1,
                "top_k": r1[:top_k],
                "candidates_searched": len(searched_ids),
                "total_gallery": len(gallery),
            }

        # Stage 2: Depth-2 neighbors (weights decayed by gamma)
        pool2 = _collect(d2_only.keys())
        r2 = self._score_pool(q_norm, exit_cam, exit_time_s, pool2, d2_full, "depth2", now_s)
        for m in r2:
            all_scored[m.candidate_id] = m
        combined12 = sorted(all_scored.values(), key=lambda r: r.final_score, reverse=True)
        best2, margin2 = _best_and_margin(combined12)
        if best2 is not None and best2.final_score >= self.tau2:
            return {
                "decision": "ACCEPT",
                "accepted_stage": "depth2",
                "best": best2,
                "margin": margin2,
                "top_k": combined12[:top_k],
                "candidates_searched": len(searched_ids),
                "total_gallery": len(gallery),
            }

        # Stage 3: Global fallback across remaining cameras
        rem_cams = [c for c in by_cam.keys() if c not in d2_full]
        pool3 = _collect(rem_cams)
        r3 = self._score_pool(q_norm, exit_cam, exit_time_s, pool3, d2_full, "global", now_s)
        for m in r3:
            all_scored[m.candidate_id] = m
        combined_all = sorted(all_scored.values(), key=lambda r: r.final_score, reverse=True)
        best3, margin3 = _best_and_margin(combined_all)
        if best3 is not None and best3.final_score >= self.tau3:
            return {
                "decision": "ACCEPT",
                "accepted_stage": "global",
                "best": best3,
                "margin": margin3,
                "top_k": combined_all[:top_k],
                "candidates_searched": len(searched_ids),
                "total_gallery": len(gallery),
            }

        return {
            "decision": "NEW",
            "accepted_stage": None,
            "best": best3,
            "margin": margin3,
            "top_k": combined_all[:top_k],
            "candidates_searched": len(searched_ids),
            "total_gallery": len(gallery),
        }

    def rank_candidates(
        self,
        query_emb: np.ndarray,
        exit_cam: str,
        exit_time_s: float,
        gallery: Sequence[GalleryCandidate],
        top_k: int = 20,
        max_hop: Optional[int] = None,
        now_s: Optional[float] = None,
        allow_same_cam: bool = True,
    ) -> List[RankedMatch]:
        """Rank all valid candidates for interactive Top-5 / Top-20 operator grading.

        Applies Algorithm 4 feasibility pre-filtering (if enabled), computes
        Algorithm 3 scores (`cos * (1 + beta * gamma^(h-1) * w_hat)`), and adds
        a gentle stage preference only through the SRS formula (no arbitrary hacks).
        """
        q_norm = _l2_normalize(query_emb)
        d1_map = self.graph.bfs_depth(exit_cam, max_depth=1)
        d2_full = self.graph.bfs_depth(exit_cam, max_depth=2)

        ranked: List[RankedMatch] = []
        for cand in gallery:
            if not allow_same_cam and cand.cam_id == exit_cam:
                continue
            hop = 0 if cand.cam_id == exit_cam else d2_full.get(cand.cam_id, 99)
            if hop == 99 and cand.cam_id != exit_cam:
                p = self.graph.shortest_path(exit_cam, cand.cam_id)
                hop = (len(p) - 1) if p else 99
            if max_hop is not None and hop > max_hop:
                continue

            stage = "depth1" if hop in (0, 1) else ("depth2" if hop == 2 else "global")
            res = self._score_pool(
                q_norm=q_norm,
                exit_cam=exit_cam,
                exit_time_s=exit_time_s,
                pool=[cand],
                hops_map={cand.cam_id: hop},
                stage=stage,
                now_s=now_s,
            )
            if res:
                ranked.append(res[0])

        ranked.sort(key=lambda r: r.final_score, reverse=True)
        return ranked[:top_k]


# =============================================================================
# Algorithm 6: TimeoutMonitor
# =============================================================================
@dataclass
class InTransitIdentity:
    global_id: str
    last_cam: str
    exit_time_s: float
    timeout_s: float
    state: str = "InTransit"  # InTransit | Overdue | Reacquired


@dataclass
class TimeoutAlert:
    global_id: str
    last_cam: str
    last_seen_s: float
    expected_next_cam: Optional[str]
    expected_prob: float
    elapsed_s: float
    resolved: bool = False


class TimeoutMonitor:
    """Algorithm 6: Raises overdue alerts with predicted next camera from Algo 2."""

    def __init__(self, graph: TopologyGraph, default_timeout_s: float = 180.0) -> None:
        self.graph = graph
        self.default_timeout_s = float(default_timeout_s)
        self.in_transit: Dict[str, InTransitIdentity] = {}
        self.alerts: Dict[str, TimeoutAlert] = {}

    def mark_exit(self, global_id: str, cam_id: str, exit_time_s: float, timeout_s: Optional[float] = None) -> None:
        self.in_transit[global_id] = InTransitIdentity(
            global_id=global_id,
            last_cam=cam_id,
            exit_time_s=float(exit_time_s),
            timeout_s=float(timeout_s if timeout_s is not None else self.default_timeout_s),
            state="InTransit",
        )

    def mark_reacquired(self, global_id: str) -> None:
        if global_id in self.in_transit:
            self.in_transit[global_id].state = "Reacquired"
            del self.in_transit[global_id]
        if global_id in self.alerts:
            self.alerts[global_id].resolved = True

    def tick(self, now_s: float) -> List[TimeoutAlert]:
        """Advance monitor to `now_s` and return newly raised alerts."""
        raised: List[TimeoutAlert] = []
        for gid, item in self.in_transit.items():
            deadline = item.exit_time_s + item.timeout_s
            if now_s >= deadline and item.state == "InTransit":
                weights = self.graph.normalized_out_weights(item.last_cam, now_s=now_s)
                if weights:
                    nxt = max(weights.keys(), key=lambda c: weights[c])
                    prob = weights[nxt]
                else:
                    nxt, prob = None, 0.0
                alert = TimeoutAlert(
                    global_id=gid,
                    last_cam=item.last_cam,
                    last_seen_s=item.exit_time_s,
                    expected_next_cam=nxt,
                    expected_prob=round(prob, 4),
                    elapsed_s=round(now_s - item.exit_time_s, 2),
                )
                item.state = "Overdue"
                self.alerts[gid] = alert
                raised.append(alert)
        return raised
