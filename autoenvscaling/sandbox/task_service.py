"""Serve offline task validation to a proposer through its private loopback relay."""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

from aiohttp import web

from autoenvscaling.sandbox.docker_backend import _tar_dir, run_command


class TaskService:
    def __init__(self, root: Path, scope: list[str], client_env: dict[str, str]):
        self._root = root.resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._scope = scope
        self._env = client_env
        self._lock = asyncio.Lock()

    async def validate(self, request: web.Request) -> web.Response:
        if request.query.get("only") not in (None, "reference", "empty"):
            raise web.HTTPBadRequest(text="only must be reference or empty")
        return await self._trial(request, "validate", 0)

    async def solve(self, request: web.Request) -> web.Response:
        try:
            attempts = int(request.query.get("n", "1"))
        except ValueError as exc:
            raise web.HTTPBadRequest(text="n must be an integer") from exc
        if not 1 <= attempts <= 8:
            raise web.HTTPBadRequest(text="n must be between 1 and 8")
        return await self._trial(request, "solve", attempts)

    async def _trial(self, request: web.Request, kind: str, attempts: int) -> web.Response:
        if self._lock.locked():
            raise web.HTTPTooManyRequests(text="a child trial is already running")
        body = await request.read()
        async with self._lock:
            report = await self.run(body, kind=kind, attempts=attempts,
                                    hints=request.query.get("hints"), only=request.query.get("only"))
        return web.json_response(report)

    async def run(self, archive: bytes, *, kind: str = "validate", attempts: int = 0,
                  hints: str | None = None, only: str | None = None) -> dict:
        work = Path(tempfile.mkdtemp(prefix="task-", dir=self._root))
        task = work / "task"
        task.mkdir()
        try:
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as bundle:
                members = bundle.getmembers()
                if any(not (entry.isreg() or entry.isdir()) for entry in members):
                    raise ValueError("task archives must contain only regular files and directories")
                bundle.extractall(task, members=members, filter="data")
        except (tarfile.TarError, ValueError, OSError) as exc:
            return {"passed": False, "error": f"invalid task archive: {exc}"}
        (work / "request.json").write_text(json.dumps(
            {"kind": kind, "n": attempts, "hints": hints, "only": only}))
        with tempfile.TemporaryDirectory(prefix="aes-task-runtime-") as runtime:
            result = await run_command(
                [*self._scope, "unshare", "-Urnm", "sh", "-ec",
                 'mount --bind "$1" /tmp; mount --bind /tmp /var/tmp; shift; '
                 'ip link set lo up; exec "$@"', "sh", runtime, sys.executable,
                 "-m", "autoenvscaling.sandbox.apptainer_tasks", str(task), str(work)],
                env={**self._env, "APPTAINER_TMPDIR": "/tmp", "TMPDIR": "/tmp"},
                inherit_env=False, timeout=720,
            )
        (work / "worker.log").write_bytes(result.stdout + b"\n" + result.stderr)
        report = work / "report.json"
        if not report.is_file():
            return {"passed": False, "error": f"offline trial failed: {result.stderr.decode(errors='replace')[-1800:]}"}
        return json.loads(report.read_text())


def request_trial(endpoint: str, task: Path, *, kind: str = "validate",
                  n: int = 1, hints: str | None = None, only: str | None = None) -> dict:
    import httpx
    with httpx.Client(timeout=735, trust_env=False) as client:
        params = {"n": str(n)}
        if hints is not None:
            params["hints"] = hints
        if only is not None:
            params["only"] = only
        response = client.post(f"{endpoint}/tools/{kind}", params=params, content=_tar_dir(task))
        response.raise_for_status()
        return response.json()
