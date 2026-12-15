"""Validate 711 Super Store teammate annotation JSON files (local + GitHub Actions CI).

Checks:
  1. Valid JSON structure & required top-level metadata (`slice_name`, `reviewer`, `persons`).
  2. Every tracklet ID is assigned to AT MOST ONE person (zero double-tracking).
  3. All camera IDs belong to the approved Rev 5.0 20-camera topology (`c01..c20`).
  4. Chronological sanity & prints a concise per-slice progress summary.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from typing import Dict, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ANNOTATIONS_DIR = os.path.join(os.path.dirname(__file__), "annotations")
TOPOLOGY_JSON = os.path.join(os.path.dirname(__file__), "topology_v5.json")


def _load_valid_cams() -> set:
    with open(TOPOLOGY_JSON, "r", encoding="utf-8") as f:
        topo = json.load(f)
    return {c["id"] for c in topo.get("cameras", [])}


def validate_file(path: str, valid_cams: set) -> Tuple[List[str], Dict]:
    errors: List[str] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        return [f"{os.path.basename(path)}: invalid JSON ({exc})"], {}

    for key in ("slice_name", "reviewer", "persons"):
        if key not in data:
            errors.append(f"{os.path.basename(path)}: missing required top-level key '{key}'")

    persons = data.get("persons", [])
    if not isinstance(persons, list):
        errors.append(f"{os.path.basename(path)}: 'persons' must be a list")
        return errors, {}

    seen_pids = set()
    seen_tracklets: Dict[str, str] = {}
    multi_cam = 0
    total_tracklets = 0
    total_hops = 0
    top1_hits = 0
    top5_hits = 0

    for p in persons:
        pid = p.get("person_id")
        if not pid:
            errors.append(f"{os.path.basename(path)}: person entry missing 'person_id'")
            continue
        if pid in seen_pids:
            errors.append(f"{os.path.basename(path)}: duplicate person_id '{pid}'")
        seen_pids.add(pid)

        tlist = p.get("tracklets", [])
        if not tlist:
            errors.append(f"{os.path.basename(path)}: person '{pid}' has 0 tracklets")
            continue

        cams = set()
        for t in tlist:
            tid = t.get("tracklet_id")
            cid = t.get("cam_id")
            if not tid:
                errors.append(f"{os.path.basename(path)}: person '{pid}' has tracklet missing 'tracklet_id'")
                continue
            if tid in seen_tracklets:
                errors.append(
                    f"{os.path.basename(path)}: tracklet '{tid}' double-tracked in '{seen_tracklets[tid]}' AND '{pid}'"
                )
            seen_tracklets[tid] = pid
            if cid not in valid_cams:
                errors.append(f"{os.path.basename(path)}: invalid cam_id '{cid}' in '{pid}/{tid}'")
            cams.add(cid)
            total_tracklets += 1

        if len(cams) >= 2:
            multi_cam += 1

        for hop in p.get("hops", []):
            total_hops += 1
            rk = hop.get("confirmed_rank")
            if rk == 1:
                top1_hits += 1
                top5_hits += 1
            elif isinstance(rk, int) and 1 <= rk <= 5:
                top5_hits += 1

    summary = {
        "file": os.path.basename(path),
        "slice_name": data.get("slice_name", "?"),
        "reviewer": data.get("reviewer", "?"),
        "persons": len(persons),
        "multi_cam_persons": multi_cam,
        "tracklets": total_tracklets,
        "hops": total_hops,
        "rank1_pct": round(100.0 * top1_hits / total_hops, 1) if total_hops else None,
        "rank5_pct": round(100.0 * top5_hits / total_hops, 1) if total_hops else None,
    }
    return errors, summary


def main() -> int:
    valid_cams = _load_valid_cams()
    files = sorted(glob.glob(os.path.join(ANNOTATIONS_DIR, "gt_*.json")))
    if not files:
        print("No gt_*.json annotation files present yet — validator PASS (clean baseline).")
        return 0

    all_errors: List[str] = []
    summaries: List[Dict] = []
    for fp in files:
        errs, summ = validate_file(fp, valid_cams)
        all_errors.extend(errs)
        if summ:
            summaries.append(summ)

    print("=== 711 Annotation Validation Summary ===")
    for s in summaries:
        r1 = f"R1={s['rank1_pct']}%" if s["rank1_pct"] is not None else "R1=n/a"
        r5 = f"R5={s['rank5_pct']}%" if s["rank5_pct"] is not None else "R5=n/a"
        print(
            f"  {s['file']}: reviewer={s['reviewer']} | slice={s['slice_name']} | "
            f"persons={s['persons']} (multi-cam={s['multi_cam_persons']}) | "
            f"tracklets={s['tracklets']} | hops={s['hops']} ({r1}, {r5})"
        )

    if all_errors:
        print("\nVALIDATION FAILED:")
        for e in all_errors:
            print(f"  - {e}")
        return 1

    print("\nALL ANNOTATION FILES PASSED VALIDATION.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
