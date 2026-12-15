#!/usr/bin/env python3
"""Launch the 711 Super Store Pipeline, SRS/SDS Hopping & Collaborative Annotation Studio."""

import argparse
import os
import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 711 Super Store Collaborative Studio")
    parser.add_argument("--slice", default=None, help="Slice name (slice_30m | slice_1_abdullah | slice_2_taha | slice_3_arham)")
    parser.add_argument("--videos-dir", default=None, help="Folder containing the 20 c01..c20 .mp4 files")
    parser.add_argument("--out-dir", default=None, help="Output pipeline folder (tracks/crops/embeddings)")
    parser.add_argument("--reviewer", default=None, help="Default reviewer name (abdullah | taha | arham)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8060, help="Bind port")
    args = parser.parse_args()

    if args.slice:
        os.environ["STORE711_SLICE"] = args.slice
    if args.videos_dir:
        os.environ["STORE711_VIDEOS_DIR"] = os.path.abspath(args.videos_dir)
    if args.out_dir:
        os.environ["STORE711_OUT_DIR"] = os.path.abspath(args.out_dir)
    if args.reviewer:
        os.environ["STORE711_REVIEWER"] = args.reviewer.strip().lower()

    slice_lbl = os.environ.get("STORE711_SLICE", "slice_30m")
    print(f"Starting 711 Super Store Studio [slice={slice_lbl}] at http://{args.host}:{args.port}")
    uvicorn.run(
        "reid360.store711.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
