#!/usr/bin/env python3
"""Launch the 711 Super Store 30-Minute Pipeline & Verification Studio."""

import argparse
import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 711 Super Store 30-Min Pipeline Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8060, help="Bind port")
    args = parser.parse_args()
    print(f"Starting 711 Super Store Pipeline & Review Studio at http://{args.host}:{args.port}")
    uvicorn.run(
        "reid360.store711.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
