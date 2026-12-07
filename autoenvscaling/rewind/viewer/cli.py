"""Launch the Rewind Viewer FastAPI server."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from autoenvscaling.rewind.viewer.app import create_app
from autoenvscaling.rewind.viewer.demo import seed_demo_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Rewind Viewer web server.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"),
                        help="Directory containing REWIND experiment run folders.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--demo", action="store_true",
                        help="Seed a schema-compliant demo run in --runs-dir if absent.")
    args = parser.parse_args(argv)

    if args.demo:
        seed_demo_run(args.runs_dir)

    app = create_app(args.runs_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
