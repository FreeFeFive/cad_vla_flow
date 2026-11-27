#!/usr/bin/env python3
"""Start the upload and 3D results interface for the paper model."""
import argparse

import uvicorn

from inference_web.server import DEFAULT_RUNS, create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--gpu", default="0", help="用于推理的物理GPU编号")
    parser.add_argument("--runs", type=str, default=str(DEFAULT_RUNS))
    args = parser.parse_args()
    uvicorn.run(
        create_app(args.runs, args.gpu),
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
