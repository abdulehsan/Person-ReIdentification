#!/usr/bin/env python3
"""
eval_tracklets.py - Reusable, UI-ready cross-camera tracklet evaluator for SAIVT-SoftBio.
Scores L2-normalized tracklet embeddings across cameras (C' != C), computes CMC & mAP,
per-camera & pairwise camera-to-camera breakdowns, per-query top-K results for UI visual
inspection, and updates a central results_leaderboard.json.
"""

import argparse
import collections
import csv
import json
import os

import numpy as np


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_LEADERBOARD = os.path.join(REPO_ROOT, "reid360", "benchmark", "results_leaderboard.json")


def l2_normalize_rows(arr):
    """L2-normalize a 2D float32 numpy array row-wise."""
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


def load_tracklet_bundle(emb_dir):
    """Load tracklet embeddings, metadata, representative middle crops, and extraction stats."""
    emb_path = os.path.join(emb_dir, "tracklet_embeddings.npy")
    tmeta_path = os.path.join(emb_dir, "tracklet_metadata.csv")
    fmeta_path = os.path.join(emb_dir, "frame_metadata.csv")
    stats_path = os.path.join(emb_dir, "stats.json")

    tracklet_embs = np.load(emb_path).astype(np.float32)

    tracklet_meta = []
    with open(tmeta_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tracklet_meta.append(
                {
                    "subject_id": int(row["subject_id"]),
                    "camera_id": int(row["camera_id"]),
                    "num_frames": int(row["num_frames"]),
                }
            )

    if len(tracklet_meta) != tracklet_embs.shape[0]:
        raise ValueError(
            f"Metadata row count ({len(tracklet_meta)}) != embedding rows ({tracklet_embs.shape[0]})"
        )

    # Pick deterministic middle frame crop per (subject_id, camera_id) for UI previews
    grouped_frames = collections.defaultdict(list)
    if os.path.isfile(fmeta_path):
        with open(fmeta_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (int(row["subject_id"]), int(row["camera_id"]))
                grouped_frames[key].append((int(row["frame_id"]), row["crop_file"]))

    rep_crops = {}
    for key, frame_list in grouped_frames.items():
        frame_list.sort(key=lambda x: x[0])
        rep_crops[key] = frame_list[len(frame_list) // 2][1]

    stats = {}
    if os.path.isfile(stats_path):
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)

    return tracklet_embs, tracklet_meta, rep_crops, stats


def compute_ap(matches):
    """Compute standard Average Precision for a boolean relevance vector."""
    num_rel = int(matches.sum())
    if num_rel == 0:
        return 0.0
    cum_tp = np.cumsum(matches, dtype=np.float64)
    ranks = np.arange(1, len(matches) + 1, dtype=np.float64)
    precisions = cum_tp / ranks
    return float(precisions[matches].sum() / num_rel)


def evaluate_tracklets(tracklet_embs, tracklet_meta, rep_crops=None, top_k=10):
    """
    Evaluate cross-camera tracklet retrieval (gallery excludes query's own camera).
    Returns a UI-ready dictionary with overall, per_camera, camera_pair_matrix,
    and per_query_top_k results.
    """
    rep_crops = rep_crops or {}
    embs = l2_normalize_rows(tracklet_embs)
    sim_matrix = embs @ embs.T

    pids = np.array([m["subject_id"] for m in tracklet_meta], dtype=np.int32)
    cams = np.array([m["camera_id"] for m in tracklet_meta], dtype=np.int32)

    cmc_max_rank = 20
    all_aps = []
    all_cmc = []
    excluded_queries = []
    per_cam_aps = collections.defaultdict(list)
    per_cam_cmc = collections.defaultdict(list)
    per_cam_excluded = collections.Counter()
    per_query_top_k = []

    for i, meta in enumerate(tracklet_meta):
        pid_q = meta["subject_id"]
        cam_q = meta["camera_id"]

        # Strictly cross-camera gallery (C' != C)
        gal_indices = np.where(cams != cam_q)[0]
        scores = sim_matrix[i, gal_indices]
        order = np.argsort(-scores, kind="mergesort")
        ranked_idx = gal_indices[order]
        matches = pids[ranked_idx] == pid_q

        if not matches.any():
            excluded_queries.append(
                {
                    "subject_id": pid_q,
                    "camera_id": cam_q,
                    "num_frames": meta["num_frames"],
                    "rep_crop": rep_crops.get((pid_q, cam_q), ""),
                }
            )
            per_cam_excluded[cam_q] += 1
            continue

        ap = compute_ap(matches)
        cmc = np.array([1.0 if matches[:r].any() else 0.0 for r in range(1, cmc_max_rank + 1)])

        all_aps.append(ap)
        all_cmc.append(cmc)
        per_cam_aps[cam_q].append(ap)
        per_cam_cmc[cam_q].append(cmc)

        top_entries = []
        for rank_idx, g_idx in enumerate(ranked_idx[:top_k]):
            pid_g = int(pids[g_idx])
            cam_g = int(cams[g_idx])
            top_entries.append(
                {
                    "rank": rank_idx + 1,
                    "subject_id": pid_g,
                    "camera_id": cam_g,
                    "score": round(float(sim_matrix[i, g_idx]), 4),
                    "is_match": bool(matches[rank_idx]),
                    "rep_crop": rep_crops.get((pid_g, cam_g), ""),
                }
            )

        per_query_top_k.append(
            {
                "subject_id": pid_q,
                "camera_id": cam_q,
                "num_frames": meta["num_frames"],
                "rep_crop": rep_crops.get((pid_q, cam_q), ""),
                "num_positives": int(matches.sum()),
                "ap": round(ap * 100.0, 2),
                "rank1_hit": bool(matches[0]),
                "top_k": top_entries,
            }
        )

    mean_cmc = np.mean(all_cmc, axis=0) * 100.0 if all_cmc else np.zeros(cmc_max_rank)
    mean_ap = float(np.mean(all_aps) * 100.0) if all_aps else 0.0

    overall = {
        "total_tracklets": len(tracklet_meta),
        "valid_queries": len(all_aps),
        "excluded_count": len(excluded_queries),
        "excluded_queries": excluded_queries,
        "rank1": round(float(mean_cmc[0]), 2),
        "rank5": round(float(mean_cmc[4]), 2),
        "rank10": round(float(mean_cmc[9]), 2),
        "mAP": round(mean_ap, 2),
        "cmc_curve": {str(r): round(float(mean_cmc[r - 1]), 2) for r in range(1, cmc_max_rank + 1)},
    }

    unique_cams = sorted({int(c) for c in cams})
    per_camera = {}
    for c in unique_cams:
        c_aps = per_cam_aps[c]
        c_cmc = np.mean(per_cam_cmc[c], axis=0) * 100.0 if per_cam_cmc[c] else np.zeros(cmc_max_rank)
        per_camera[str(c)] = {
            "queries": len(c_aps),
            "excluded": int(per_cam_excluded[c]),
            "rank1": round(float(c_cmc[0]), 2),
            "rank5": round(float(c_cmc[4]), 2),
            "rank10": round(float(c_cmc[9]), 2),
            "mAP": round(float(np.mean(c_aps) * 100.0), 2) if c_aps else 0.0,
        }

    # Pairwise camera-to-camera retrieval matrix (query in cam q -> gallery = cam g)
    camera_pair_matrix = {}
    for cam_q in unique_cams:
        q_indices = np.where(cams == cam_q)[0]
        for cam_g in unique_cams:
            if cam_q == cam_g:
                continue
            g_indices = np.where(cams == cam_g)[0]
            g_pids = pids[g_indices]
            pair_aps = []
            pair_r1 = []
            for qi in q_indices:
                pq = pids[qi]
                if not np.any(g_pids == pq):
                    continue
                pair_scores = sim_matrix[qi, g_indices]
                order = np.argsort(-pair_scores, kind="mergesort")
                matches = g_pids[order] == pq
                pair_aps.append(compute_ap(matches))
                pair_r1.append(1.0 if matches[0] else 0.0)
            camera_pair_matrix[f"c{cam_q}_to_c{cam_g}"] = {
                "query_cam": cam_q,
                "target_cam": cam_g,
                "shared_subjects": len(pair_aps),
                "rank1": round(float(np.mean(pair_r1) * 100.0), 2) if pair_r1 else None,
                "mAP": round(float(np.mean(pair_aps) * 100.0), 2) if pair_aps else None,
            }

    return {
        "overall": overall,
        "per_camera": per_camera,
        "camera_pair_matrix": camera_pair_matrix,
        "per_query_top_k": per_query_top_k,
    }


def update_leaderboard(leaderboard_path, model_id, stats, overall, per_camera, eval_path=""):
    """Upsert a compact model summary entry into results_leaderboard.json."""
    if os.path.isfile(leaderboard_path):
        with open(leaderboard_path, "r", encoding="utf-8") as f:
            board = json.load(f)
    else:
        board = {"models": {}}

    if "models" not in board or not isinstance(board["models"], dict):
        board["models"] = {}

    board["models"][model_id] = {
        "model_id": model_id,
        "family": stats.get("family", ""),
        "variant": stats.get("variant", ""),
        "weights": stats.get("weights", ""),
        "batch_size": stats.get("batch_size"),
        "visual_params_M": stats.get("visual_params_M"),
        "total_params_M": stats.get("total_params_M"),
        "checkpoint_MB": stats.get("checkpoint_MB"),
        "pure_gpu_infer_sec": stats.get("pure_gpu_infer_sec"),
        "total_wall_sec": stats.get("total_wall_sec"),
        "ms_per_image_infer": stats.get("ms_per_image_infer"),
        "fps_infer": stats.get("fps_infer"),
        "peak_vram_allocated_MB": stats.get("peak_vram_allocated_MB"),
        "peak_vram_reserved_MB": stats.get("peak_vram_reserved_MB"),
        "total_tracklets": overall["total_tracklets"],
        "valid_queries": overall["valid_queries"],
        "excluded_count": overall["excluded_count"],
        "rank1": overall["rank1"],
        "rank5": overall["rank5"],
        "rank10": overall["rank10"],
        "mAP": overall["mAP"],
        "per_camera": per_camera,
        "eval_path": eval_path,
    }

    os.makedirs(os.path.dirname(os.path.abspath(leaderboard_path)), exist_ok=True)
    with open(leaderboard_path, "w", encoding="utf-8") as f:
        json.dump(board, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Evaluate cross-camera tracklet embeddings.")
    parser.add_argument("--emb_dir", required=True, help="Directory with tracklet_embeddings.npy & metadata")
    parser.add_argument("--model_id", required=True, help="Unique model ID key for leaderboard")
    parser.add_argument("--top_k", type=int, default=10, help="Top-K retrieved matches stored per query for UI")
    parser.add_argument("--leaderboard", default=DEFAULT_LEADERBOARD, help="Path to results_leaderboard.json")
    args = parser.parse_args()

    tracklet_embs, tracklet_meta, rep_crops, stats = load_tracklet_bundle(args.emb_dir)
    results = evaluate_tracklets(tracklet_embs, tracklet_meta, rep_crops=rep_crops, top_k=args.top_k)

    eval_out = {
        "model_id": args.model_id,
        "stats": stats,
        **results,
    }
    eval_path = os.path.join(args.emb_dir, "eval_results.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)

    rel_eval_path = os.path.relpath(eval_path, REPO_ROOT).replace("\\", "/")
    update_leaderboard(
        args.leaderboard,
        args.model_id,
        stats,
        results["overall"],
        results["per_camera"],
        eval_path=rel_eval_path,
    )

    ov = results["overall"]
    print(f"=== {args.model_id} Cross-Camera Tracklet Evaluation ===")
    print(
        f"Tracklets: {ov['total_tracklets']} | Valid Queries: {ov['valid_queries']} | "
        f"Excluded: {ov['excluded_count']}"
    )
    print(
        f"Rank-1: {ov['rank1']:.2f}% | Rank-5: {ov['rank5']:.2f}% | "
        f"Rank-10: {ov['rank10']:.2f}% | mAP: {ov['mAP']:.2f}%"
    )
    print(f"Saved detailed UI-ready results to {eval_path}")
    print(f"Updated leaderboard at {args.leaderboard}")


if __name__ == "__main__":
    main()
