#!/usr/bin/env python3
"""
eval_topology.py - Evaluates Topology-Aware Search (Tiered 1-Hop -> Global Fallback
and Next-Camera Handoff) on existing tracklet embeddings using saivt_topology.json,
measuring accuracy, search-space reduction, real query latency, and visual rescue cases.
"""

import argparse
import collections
import csv
import json
import os
import time

import numpy as np


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_TOPOLOGY_JSON = os.path.join(REPO_ROOT, "reid360", "benchmark", "saivt_topology.json")
DEFAULT_TOPO_LEADERBOARD = os.path.join(REPO_ROOT, "reid360", "benchmark", "topology_leaderboard.json")

TAU_SWEEP = [0.00, 0.78, 0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.93, 0.94, 0.945, 0.95, 0.96]


def l2_normalize_rows(arr):
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


def load_topology(topo_json=DEFAULT_TOPOLOGY_JSON):
    with open(topo_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    adj = {int(k): [int(x) for x in v] for k, v in data["adjacency"].items()}
    return data, adj


def load_model_embeddings(emb_dir):
    """Load tracklet embeddings, metadata, representative crops, and extraction stats."""
    embs = l2_normalize_rows(np.load(os.path.join(emb_dir, "tracklet_embeddings.npy")).astype(np.float32))
    meta = []
    idx_map = {}
    with open(os.path.join(emb_dir, "tracklet_metadata.csv"), "r", newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            pid, cam = int(r["subject_id"]), int(r["camera_id"])
            meta.append({"subject_id": pid, "camera_id": cam, "num_frames": int(r["num_frames"])})
            idx_map[(pid, cam)] = i

    grouped = collections.defaultdict(list)
    fmeta = os.path.join(emb_dir, "frame_metadata.csv")
    if os.path.isfile(fmeta):
        with open(fmeta, "r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                grouped[(int(r["subject_id"]), int(r["camera_id"]))].append(
                    (int(r["frame_id"]), r["crop_file"])
                )
    rep_crops = {}
    for k, flist in grouped.items():
        flist.sort(key=lambda x: x[0])
        rep_crops[k] = flist[len(flist) // 2][1]

    stats = {}
    sp = os.path.join(emb_dir, "stats.json")
    if os.path.isfile(sp):
        with open(sp, "r", encoding="utf-8") as f:
            stats = json.load(f)

    return embs, meta, idx_map, rep_crops, stats


def compute_ap(matches):
    num_rel = int(matches.sum())
    if num_rel == 0:
        return 0.0
    cum_tp = np.cumsum(matches, dtype=np.float64)
    ranks = np.arange(1, len(matches) + 1, dtype=np.float64)
    return float(cum_tp[matches].sum() / ranks[matches].sum() if False else (cum_tp[matches] / ranks[matches]).sum() / num_rel)


def benchmark_query_latency(embs, cams, pids, adj, valid_indices, tau=0.95, repeats=100):
    """Measure real vector-search microseconds/query for Global vs 1-Hop vs Tiered Fallback."""
    # Pre-build per-camera gallery index slices (as a real indexed camera router does)
    cam_global_slices = {c: embs[cams != c] for c in range(1, 9)}
    cam_nbr_slices = {c: embs[np.isin(cams, adj[c])] for c in range(1, 9)}
    q_list = [(int(i), int(cams[i])) for i in valid_indices]
    n_q = len(q_list)

    # Global search timing
    t0 = time.perf_counter()
    for _ in range(repeats):
        for qi, cq in q_list:
            _ = int(np.argmax(cam_global_slices[cq] @ embs[qi]))
    global_us = (time.perf_counter() - t0) * 1e6 / (repeats * n_q)

    # 1-Hop local-only search timing
    t0 = time.perf_counter()
    for _ in range(repeats):
        for qi, cq in q_list:
            _ = int(np.argmax(cam_nbr_slices[cq] @ embs[qi]))
    local_us = (time.perf_counter() - t0) * 1e6 / (repeats * n_q)

    # Tiered 1-Hop -> Global Fallback timing
    t0 = time.perf_counter()
    for _ in range(repeats):
        for qi, cq in q_list:
            scores_n = cam_nbr_slices[cq] @ embs[qi]
            if float(scores_n.max()) >= tau:
                _ = int(np.argmax(scores_n))
            else:
                _ = int(np.argmax(cam_global_slices[cq] @ embs[qi]))
    tiered_us = (time.perf_counter() - t0) * 1e6 / (repeats * n_q)

    return {
        "repeats": repeats,
        "global_us_per_query": round(global_us, 2),
        "one_hop_us_per_query": round(local_us, 2),
        "tiered_us_per_query": round(tiered_us, 2),
        "one_hop_speedup_x": round(global_us / local_us, 2) if local_us > 0 else 1.0,
        "tiered_speedup_x": round(global_us / tiered_us, 2) if tiered_us > 0 else 1.0,
    }


def evaluate_tiered_fallback(sim_matrix, pids, cams, adj):
    """Evaluate 1-Hop -> Global Fallback across tau thresholds on all valid queries."""
    valid_indices = []
    for i in range(len(pids)):
        gal_g = np.where(cams != cams[i])[0]
        if np.any(pids[gal_g] == pids[i]):
            valid_indices.append(i)

    global_avg_cands = float(np.mean([int(np.sum(cams != cams[i])) for i in valid_indices]))
    sweep_results = []

    for tau in TAU_SWEEP:
        r1s, r5s, r10s, aps, cands = [], [], [], [], []
        fallbacks = 0
        for i in valid_indices:
            pq, cq = pids[i], cams[i]
            gal_g = np.where(cams != cq)[0]
            gal_n = np.where(np.isin(cams, adj[cq]))[0]
            sc_n = sim_matrix[i, gal_n]
            best_n_sim = float(sc_n.max())

            if best_n_sim >= tau:
                conf_n = gal_n[sc_n >= tau]
                conf_n = conf_n[np.argsort(-sim_matrix[i, conf_n], kind="mergesort")]
                conf_set = set(conf_n.tolist())
                rest = np.array([idx for idx in gal_g if idx not in conf_set], dtype=np.int64)
                rest = rest[np.argsort(-sim_matrix[i, rest], kind="mergesort")]
                full_rank = np.concatenate([conf_n, rest])
                cands.append(len(gal_n))
            else:
                fallbacks += 1
                full_rank = gal_g[np.argsort(-sim_matrix[i, gal_g], kind="mergesort")]
                cands.append(len(gal_g))

            m = pids[full_rank] == pq
            r1s.append(bool(m[0]))
            r5s.append(bool(m[:5].any()))
            r10s.append(bool(m[:10].any()))
            cum = np.cumsum(m, dtype=np.float64)
            ranks = np.arange(1, len(m) + 1, dtype=np.float64)
            aps.append(float((cum[m] / ranks[m]).sum() / m.sum()))

        avg_c = float(np.mean(cands))
        n_v = len(valid_indices)
        sweep_results.append(
            {
                "tau": tau,
                "valid_queries": n_v,
                "rank1": round(100.0 * float(np.mean(r1s)), 2),
                "rank5": round(100.0 * float(np.mean(r5s)), 2),
                "rank10": round(100.0 * float(np.mean(r10s)), 2),
                "mAP": round(100.0 * float(np.mean(aps)), 2),
                "avg_candidates": round(avg_c, 1),
                "global_avg_candidates": round(global_avg_cands, 1),
                "search_saved_pct": round(100.0 * (1.0 - avg_c / global_avg_cands), 2),
                "local_resolved_pct": round(100.0 * (n_v - fallbacks) / n_v, 2),
                "fallback_pct": round(100.0 * fallbacks / n_v, 2),
            }
        )

    return valid_indices, sweep_results


def evaluate_next_camera_handoff(sim_matrix, pids, cams, idx_map, transitions, adj, rep_crops, meta):
    """
    Evaluate Global vs Topology 1-Hop Search on exact next-camera handoff transitions.
    Other sightings of the same person (in other cameras) are excluded as junk; all other
    identities remain distractors. Collects visual Topology Rescue cases.
    """
    g_r1, g_r5, g_r10, g_mrr, g_cands = [], [], [], [], []
    t_r1, t_r5, t_r10, t_mrr, t_cands = [], [], [], [], []
    per_cam = {str(c): {"transitions": 0, "g_r1": [], "t_r1": [], "g_cands": [], "t_cands": []} for c in range(1, 9)}
    rescue_cases = []
    skipped_missing = 0
    in_1hop_count = 0

    all_idx = np.arange(len(pids))
    for tr in transitions:
        pid = tr["subject_id"]
        cq = tr["from_cam"]
        cnxt = tr["to_cam"]
        if (pid, cq) not in idx_map or (pid, cnxt) not in idx_map:
            skipped_missing += 1
            continue

        qi = idx_map[(pid, cq)]
        ti = idx_map[(pid, cnxt)]

        # Global pool: all other cameras (different subject OR exact target tracklet ti)
        mask_g = (cams != cq) & ((pids != pid) | (all_idx == ti))
        gal_g = np.where(mask_g)[0]
        ord_g = gal_g[np.argsort(-sim_matrix[qi, gal_g], kind="mergesort")]
        rg = int(np.where(ord_g == ti)[0][0]) + 1
        top_g = int(ord_g[0])

        g_r1.append(rg == 1)
        g_r5.append(rg <= 5)
        g_r10.append(rg <= 10)
        g_mrr.append(1.0 / rg)
        g_cands.append(len(gal_g))

        # Topology 1-Hop pool (fallback to global if next camera is not 1-hop)
        if cnxt in adj[cq]:
            in_1hop_count += 1
            mask_n = np.isin(cams, adj[cq]) & ((pids != pid) | (all_idx == ti))
            gal_n = np.where(mask_n)[0]
            ord_n = gal_n[np.argsort(-sim_matrix[qi, gal_n], kind="mergesort")]
            rt = int(np.where(ord_n == ti)[0][0]) + 1
            top_t = int(ord_n[0])
            c_t = len(gal_n)
        else:
            rt = rg
            top_t = top_g
            c_t = len(gal_g)

        t_r1.append(rt == 1)
        t_r5.append(rt <= 5)
        t_r10.append(rt <= 10)
        t_mrr.append(1.0 / rt)
        t_cands.append(c_t)

        sc_key = str(cq)
        per_cam[sc_key]["transitions"] += 1
        per_cam[sc_key]["g_r1"].append(rg == 1)
        per_cam[sc_key]["t_r1"].append(rt == 1)
        per_cam[sc_key]["g_cands"].append(len(gal_g))
        per_cam[sc_key]["t_cands"].append(c_t)

        # Record clean "Topology Rescue" case: Global #1 picked an unreachable distractor,
        # while Topology 1-Hop #1 found the exact target tracklet!
        if rg > 1 and rt == 1 and (int(cams[top_g]) not in adj[cq]) and meta[qi]["num_frames"] >= 10:
            rescue_cases.append(
                {
                    "subject_id": pid,
                    "from_cam": cq,
                    "to_cam": cnxt,
                    "global_rank_of_true": rg,
                    "topo_rank_of_true": rt,
                    "global_candidates": len(gal_g),
                    "topo_candidates": c_t,
                    "saved_pct": round(100.0 * (1.0 - c_t / len(gal_g)), 1),
                    "neighbors": adj[cq],
                    "query": {
                        "subject_id": pid,
                        "camera_id": cq,
                        "num_frames": meta[qi]["num_frames"],
                        "rep_crop": rep_crops.get((pid, cq), ""),
                    },
                    "global_top1_wrong": {
                        "subject_id": int(pids[top_g]),
                        "camera_id": int(cams[top_g]),
                        "score": round(float(sim_matrix[qi, top_g]), 4),
                        "rep_crop": rep_crops.get((int(pids[top_g]), int(cams[top_g])), ""),
                    },
                    "topo_top1_match": {
                        "subject_id": pid,
                        "camera_id": cnxt,
                        "score": round(float(sim_matrix[qi, ti]), 4),
                        "rep_crop": rep_crops.get((pid, cnxt), ""),
                    },
                }
            )

    # Sort rescue cases so the clearest visual stories (big rank jump + high target score) come first
    rescue_cases.sort(key=lambda r: (r["global_rank_of_true"], r["topo_top1_match"]["score"]), reverse=True)

    per_cam_summary = {}
    for c_str, cd in per_cam.items():
        if cd["transitions"] == 0:
            per_cam_summary[c_str] = {
                "transitions": 0, "global_r1": 0.0, "topo_r1": 0.0, "delta_r1": 0.0,
                "global_cands": 0.0, "topo_cands": 0.0, "saved_pct": 0.0,
            }
            continue
        gr1 = 100.0 * float(np.mean(cd["g_r1"]))
        tr1 = 100.0 * float(np.mean(cd["t_r1"]))
        gc = float(np.mean(cd["g_cands"]))
        tc = float(np.mean(cd["t_cands"]))
        per_cam_summary[c_str] = {
            "transitions": cd["transitions"],
            "global_r1": round(gr1, 2),
            "topo_r1": round(tr1, 2),
            "delta_r1": round(tr1 - gr1, 2),
            "global_cands": round(gc, 1),
            "topo_cands": round(tc, 1),
            "saved_pct": round(100.0 * (1.0 - tc / gc), 1) if gc > 0 else 0.0,
        }

    gc_avg = float(np.mean(g_cands))
    tc_avg = float(np.mean(t_cands))
    return {
        "total_transitions": len(g_r1),
        "skipped_missing": skipped_missing,
        "in_1hop_count": in_1hop_count,
        "in_1hop_pct": round(100.0 * in_1hop_count / len(g_r1), 2) if g_r1 else 0.0,
        "global": {
            "rank1": round(100.0 * float(np.mean(g_r1)), 2),
            "rank5": round(100.0 * float(np.mean(g_r5)), 2),
            "rank10": round(100.0 * float(np.mean(g_r10)), 2),
            "mrr": round(100.0 * float(np.mean(g_mrr)), 2),
            "avg_candidates": round(gc_avg, 1),
        },
        "topology_1hop": {
            "rank1": round(100.0 * float(np.mean(t_r1)), 2),
            "rank5": round(100.0 * float(np.mean(t_r5)), 2),
            "rank10": round(100.0 * float(np.mean(t_r10)), 2),
            "mrr": round(100.0 * float(np.mean(t_mrr)), 2),
            "avg_candidates": round(tc_avg, 1),
            "search_saved_pct": round(100.0 * (1.0 - tc_avg / gc_avg), 2) if gc_avg > 0 else 0.0,
        },
        "per_camera": per_cam_summary,
        "rescue_count": len(rescue_cases),
        "rescue_cases": rescue_cases[:8],
    }


def evaluate_model_topology(emb_dir, model_id, topo_json=DEFAULT_TOPOLOGY_JSON):
    topo_data, adj = load_topology(topo_json)
    embs, meta, idx_map, rep_crops, stats = load_model_embeddings(emb_dir)
    pids = np.array([m["subject_id"] for m in meta], dtype=np.int32)
    cams = np.array([m["camera_id"] for m in meta], dtype=np.int32)
    sim_matrix = embs @ embs.T

    valid_indices, sweep_results = evaluate_tiered_fallback(sim_matrix, pids, cams, adj)
    latency = benchmark_query_latency(embs, cams, pids, adj, valid_indices, tau=0.95, repeats=100)
    handoff = evaluate_next_camera_handoff(
        sim_matrix, pids, cams, idx_map, topo_data["transitions"], adj, rep_crops, meta
    )

    by_tau = {str(item["tau"]): item for item in sweep_results}
    global_r1 = sweep_results[-1]["rank1"]
    # Pick lowest non-zero tau that preserves Global Rank-1 within 0.30% (max search savings)
    adaptive_candidates = [
        item for item in sweep_results if item["tau"] > 0 and item["rank1"] >= global_r1 - 0.30
    ]
    best_op = adaptive_candidates[0] if adaptive_candidates else sweep_results[-1]

    return {
        "model_id": model_id,
        "stats": stats,
        "latency": latency,
        "tiered_fallback_sweep": sweep_results,
        "recommended_operating_point": best_op,
        "recommended_tau_0_95": by_tau.get("0.95"),
        "recommended_tau_0_94": by_tau.get("0.94"),
        "next_camera_handoff": handoff,
    }


def update_topology_leaderboard(leaderboard_path, result, eval_path):
    if os.path.isfile(leaderboard_path):
        with open(leaderboard_path, "r", encoding="utf-8") as f:
            board = json.load(f)
    else:
        board = {"models": {}}
    board.setdefault("models", {})

    mid = result["model_id"]
    board["models"][mid] = {
        "model_id": mid,
        "family": result["stats"].get("family", ""),
        "variant": result["stats"].get("variant", ""),
        "latency": result["latency"],
        "recommended_operating_point": result["recommended_operating_point"],
        "recommended_tau_0_95": result["recommended_tau_0_95"],
        "recommended_tau_0_94": result["recommended_tau_0_94"],
        "next_camera_handoff": {
            "total_transitions": result["next_camera_handoff"]["total_transitions"],
            "global": result["next_camera_handoff"]["global"],
            "topology_1hop": result["next_camera_handoff"]["topology_1hop"],
            "rescue_count": result["next_camera_handoff"]["rescue_count"],
        },
        "eval_path": eval_path,
    }
    os.makedirs(os.path.dirname(os.path.abspath(leaderboard_path)), exist_ok=True)
    with open(leaderboard_path, "w", encoding="utf-8") as f:
        json.dump(board, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Topology-Aware Search on tracklet embeddings.")
    parser.add_argument("--emb_dir", required=True, help="Model embeddings directory")
    parser.add_argument("--model_id", required=True, help="Model ID key")
    parser.add_argument("--topo_json", default=DEFAULT_TOPOLOGY_JSON, help="Path to saivt_topology.json")
    parser.add_argument("--leaderboard", default=DEFAULT_TOPO_LEADERBOARD, help="Path to topology_leaderboard.json")
    args = parser.parse_args()

    result = evaluate_model_topology(args.emb_dir, args.model_id, topo_json=args.topo_json)
    out_path = os.path.join(args.emb_dir, "topology_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    rel_path = os.path.relpath(out_path, REPO_ROOT).replace("\\", "/")
    update_topology_leaderboard(args.leaderboard, result, rel_path)

    ho = result["next_camera_handoff"]
    t95 = result["recommended_tau_0_95"]
    lat = result["latency"]
    print(f"=== {args.model_id} Topology-Aware Search Evaluation ===")
    print(
        f"[Next-Camera Handoff ({ho['total_transitions']} transitions)] "
        f"Global R1={ho['global']['rank1']}% (cands={ho['global']['avg_candidates']}) -> "
        f"Topo 1-Hop R1={ho['topology_1hop']['rank1']}% (cands={ho['topology_1hop']['avg_candidates']}, "
        f"-{ho['topology_1hop']['search_saved_pct']}% search space) | Rescues: {ho['rescue_count']}"
    )
    print(
        f"[Tiered 1-Hop->Global (tau=0.95)] "
        f"R1={t95['rank1']}% | Avg Cands={t95['avg_candidates']} (-{t95['search_saved_pct']}%) | "
        f"Local={t95['local_resolved_pct']}%"
    )
    print(
        f"[Search Latency] Global={lat['global_us_per_query']} us/q | "
        f"1-Hop={lat['one_hop_us_per_query']} us/q ({lat['one_hop_speedup_x']}x) | "
        f"Tiered={lat['tiered_us_per_query']} us/q ({lat['tiered_speedup_x']}x)"
    )
    print(f"Saved {out_path} and updated {args.leaderboard}")


if __name__ == "__main__":
    main()
