"""Unit tests for SRS/SDS v4 Algorithms 1-6 (covers SRS Table 36 UT-01..UT-12)."""

from __future__ import annotations

import json
import os
import numpy as np
import pytest

from reid360.store711.srs_engine import (
    CropSample,
    GalleryCandidate,
    TimeoutMonitor,
    TopologyConstrainedReID,
    TopologyEdge,
    TopologyGraph,
    compute_tracklet_embedding,
)


def _unit_vec(vals) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float32)
    return v / np.linalg.norm(v)


def _sample_graph() -> TopologyGraph:
    # A -> B, A -> C, B -> D (exact SRS UT-04 / UT-05 graph)
    edges = [
        TopologyEdge("A", "B", t_min_s=5.0, t_max_s=60.0, frequency=1),
        TopologyEdge("A", "C", t_min_s=5.0, t_max_s=60.0, frequency=1),
        TopologyEdge("B", "D", t_min_s=5.0, t_max_s=60.0, frequency=1),
    ]
    return TopologyGraph(nodes=["A", "B", "C", "D", "E"], edges=edges, overlapping_pairs=set())


# --- Algorithm 1: TrackletEmbedding (UT-01, UT-02, UT-03) ---
def test_ut01_tracklet_embedding_is_unit_norm():
    rng = np.random.default_rng(42)
    crops = [
        CropSample(
            bbox=(100, 100, 180, 260),
            frame_size=(1280, 720),
            embedding=rng.normal(size=128).astype(np.float32),
            timestamp=float(i),
        )
        for i in range(5)
    ]
    q = compute_tracklet_embedding(crops)
    assert q.shape == (128,)
    assert abs(float(np.linalg.norm(q)) - 1.0) <= 1e-5


def test_ut02_single_crop_mean_pooling():
    raw = np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32)
    crops = [CropSample(bbox=(50, 50, 120, 200), frame_size=(1280, 720), embedding=raw)]
    q = compute_tracklet_embedding(crops)
    np.testing.assert_allclose(q, np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32), atol=1e-5)


def test_ut03_empty_tracklet_raises_value_error():
    with pytest.raises(ValueError):
        compute_tracklet_embedding([])


def test_algo1_outlier_pruning_drops_id_switch():
    good = _unit_vec([1.0, 0.0, 0.0, 0.0])
    bad = _unit_vec([0.0, 1.0, 0.0, 0.0])
    crops = [
        CropSample(bbox=(100, 100, 180, 260), frame_size=(1280, 720), embedding=good, timestamp=float(i))
        for i in range(4)
    ] + [
        CropSample(bbox=(100, 100, 180, 260), frame_size=(1280, 720), embedding=bad, timestamp=5.0)
    ]
    q = compute_tracklet_embedding(crops, prune_outlier_sim=0.56)
    assert float(np.dot(q, good)) > 0.999


# --- Algorithm 2 & BFS (UT-04, UT-05, UT-06, UT-07) ---
def test_ut04_ut05_bfs_depth1_and_depth2():
    g = _sample_graph()
    d1 = g.bfs_depth("A", max_depth=1)
    assert set(d1.keys()) == {"B", "C"}
    d2 = g.bfs_depth("A", max_depth=2)
    assert set(d2.keys()) == {"B", "C", "D"}
    assert d2["D"] == 2


def test_ut06_ut07_edge_weight_window():
    g = _sample_graph()
    g.edges[("A", "B")].frequency = 10
    assert g.edge_weight("A", "B", elapsed_since_obs_s=0.0, delta_s=20.0) == pytest.approx(10.0)
    assert g.edge_weight("A", "B", elapsed_since_obs_s=0.0, delta_s=999.0) == 0.0


# --- Algorithm 4: ValidateTransition ---
def test_algo4_validate_transition_statuses():
    g = _sample_graph()
    assert g.validate_transition("A", "B", 10.0, 25.0)[0] == "FEASIBLE"
    assert g.validate_transition("A", "B", 10.0, 11.0)[0] == "INFEASIBLE"  # dt=1 < 5
    assert g.validate_transition("A", "B", 10.0, 5.0)[0] == "INFEASIBLE"   # dt <= 0
    assert g.validate_transition("A", "E", 10.0, 25.0)[0] == "UNVERIFIED"  # isolated node


def test_algo4_711_overlapping_fov_allows_simultaneous_detection():
    topo_path = os.path.join(
        os.path.dirname(__file__), "..", "reid360", "store711", "topology_v5.json"
    )
    with open(topo_path, "r", encoding="utf-8") as f:
        topo = json.load(f)
    g = TopologyGraph.from_store_topology(topo)
    # c14 and c16 have overlapping FOV in Aisle 3 -> dt=0 must be FEASIBLE
    assert g.validate_transition("c14", "c16", 100.0, 100.0)[0] == "FEASIBLE"
    # c18 (GF stairs) -> c02 (F1 cosmetics) requires >= 6s -> dt=1s must be INFEASIBLE
    assert g.validate_transition("c18", "c02", 100.0, 101.0)[0] == "INFEASIBLE"
    assert g.validate_transition("c18", "c02", 100.0, 118.0)[0] == "FEASIBLE"


# --- Algorithm 3 + Algorithm 4 Pre-Filtering & Beta=0 Supermarket Mode ---
def test_algo3_prefilter_blocks_teleport_lookalike():
    g = _sample_graph()
    engine = TopologyConstrainedReID(g, tau1=0.70, tau2=0.75, tau3=0.82, beta=0.0, prefilter_feasible=True)
    q = _unit_vec([1.0, 0.0, 0.0, 0.0])

    gallery = [
        # Identical lookalike in B at dt=1s (impossible teleport!) -> must be blocked
        GalleryCandidate("lookalike_teleport", "B", _unit_vec([1.0, 0.0, 0.0, 0.0]), 101.0, 110.0),
        # True shopper in B at dt=15s -> must win!
        GalleryCandidate("true_shopper", "B", _unit_vec([0.92, 0.39, 0.0, 0.0]), 115.0, 125.0),
    ]
    res = engine.search_staged(q, exit_cam="A", exit_time_s=100.0, gallery=gallery)
    assert res["decision"] == "ACCEPT"
    assert res["accepted_stage"] == "depth1"
    assert res["best"].candidate_id == "true_shopper"


def test_algo3_depth1_skips_far_cameras_candidate_reduction():
    g = _sample_graph()
    engine = TopologyConstrainedReID(g, tau1=0.75, tau2=0.80, tau3=0.85, beta=0.0)
    q = _unit_vec([1.0, 0.0, 0.0, 0.0])
    gallery = [
        GalleryCandidate("b_match", "B", _unit_vec([0.95, 0.31, 0.0, 0.0]), 120.0, 130.0),
        GalleryCandidate("d_far", "D", _unit_vec([0.98, 0.19, 0.0, 0.0]), 125.0, 135.0),
        GalleryCandidate("e_iso", "E", _unit_vec([0.99, 0.14, 0.0, 0.0]), 125.0, 135.0),
    ]
    res = engine.search_staged(q, exit_cam="A", exit_time_s=100.0, gallery=gallery)
    assert res["accepted_stage"] == "depth1"
    assert res["candidates_searched"] == 1  # Never touched D or E!


def test_algo5_update_edge_guards_against_bad_updates():
    g = _sample_graph()
    # Global fallback must NEVER update edge
    assert g.update_edge("A", "B", 20.0, "FEASIBLE", "global", 0.95, 0.30, now_s=120.0) is None
    # Low margin must NEVER update edge
    assert g.update_edge("A", "B", 20.0, "FEASIBLE", "depth1", 0.95, 0.01, now_s=120.0) is None
    # Valid confident local match updates frequency 1 -> 2
    w = g.update_edge("A", "B", 20.0, "FEASIBLE", "depth1", 0.88, 0.15, now_s=120.0)
    assert w == pytest.approx(2.0)
    assert g.edges[("A", "B")].frequency == 2


def test_algo6_timeout_monitor_raises_and_resolves():
    g = _sample_graph()
    g.edges[("A", "B")].frequency = 9
    g.edges[("A", "C")].frequency = 1
    mon = TimeoutMonitor(g, default_timeout_s=60.0)
    mon.mark_exit("P-0001", "A", exit_time_s=100.0)
    assert mon.tick(150.0) == []
    alerts = mon.tick(165.0)
    assert len(alerts) == 1
    assert alerts[0].expected_next_cam == "B"
    mon.mark_reacquired("P-0001")
    assert mon.alerts["P-0001"].resolved is True
