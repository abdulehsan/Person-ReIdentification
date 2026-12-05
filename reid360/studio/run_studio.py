#!/usr/bin/env python3
"""Launch the ReID-360 Live Multi-Camera Surveillance Studio."""

import argparse
import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ReID-360 Live Command Center")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8050, help="Bind port")
    args = parser.parse_args()
    print(f"Starting ReID-360 Command Center at http://{args.host}:{args.port}")
    uvicorn.run(
        "reid360.studio.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
