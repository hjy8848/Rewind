"""FastAPI application and Server-Sent Events stream for Rewind Viewer."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from autoenvscaling.rewind.viewer.store import RunStore

DEFAULT_STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    runs_dir: Path,
    *,
    static_dir: Path | None = None,
    sse_poll_interval: float = 1.0,
) -> FastAPI:
    store = RunStore(runs_dir)
    app = FastAPI(title="Rewind Viewer", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health():
        return {"status": "ok", "runs_dir": str(store.runs_dir)}

    @app.get("/api/runs")
    def list_runs():
        return {"runs": store.list_runs()}

    @app.get("/api/runs/{run_id}/overview")
    def run_overview(run_id: str):
        try:
            return store.get_overview(run_id)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

    @app.get("/api/runs/{run_id}/metrics")
    def run_metrics(run_id: str):
        try:
            return store.get_metrics(run_id)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

    @app.get("/api/runs/{run_id}/tasks/{task_id}")
    def task_detail(run_id: str, task_id: str):
        try:
            return store.get_task(run_id, task_id)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

    @app.get("/api/runs/{run_id}/tasks/{task_id}/file")
    def task_file(run_id: str, task_id: str, path: str = Query(..., min_length=1)):
        try:
            return store.get_task_file(run_id, task_id, path)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/api/runs/{run_id}/traces/{trace_id}")
    def trace_detail(run_id: str, trace_id: str):
        try:
            return store.get_trace(run_id, trace_id)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

    @app.get("/api/runs/{run_id}/evolution/{task_id}")
    def task_evolution(run_id: str, task_id: str):
        try:
            return store.get_evolution(run_id, task_id)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

    @app.get("/api/runs/{run_id}/stream")
    async def stream_run(run_id: str):
        try:
            last_sig = store.get_signature(run_id)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

        async def event_generator():
            nonlocal last_sig
            yield f"event: connected\ndata: {json.dumps({'run_id': run_id, 'ts': time.time()})}\n\n"
            ticks = 0
            while True:
                await asyncio.sleep(sse_poll_interval)
                ticks += 1
                try:
                    current_sig = store.get_signature(run_id)
                except (KeyError, ValueError):
                    break
                if current_sig != last_sig:
                    last_sig = current_sig
                    overview = store.get_overview(run_id)
                    payload = {
                        "run_id": run_id,
                        "ts": time.time(),
                        "task_count": len(overview["tasks"]),
                        "budget": overview["budget"],
                    }
                    yield f"event: run_updated\ndata: {json.dumps(payload)}\n\n"
                elif ticks % 15 == 0:
                    yield f"event: heartbeat\ndata: {json.dumps({'ts': time.time()})}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    resolved_static = static_dir if static_dir is not None else DEFAULT_STATIC_DIR
    if resolved_static.is_dir() and (resolved_static / "index.html").is_file():
        assets_dir = resolved_static / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}")
        def spa_fallback(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="not found")
            candidate = (resolved_static / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and resolved_static.resolve() in candidate.parents
            ):
                return FileResponse(candidate)
            return FileResponse(resolved_static / "index.html")

    return app
