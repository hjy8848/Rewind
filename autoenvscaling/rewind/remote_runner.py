"""Dual-host Harbor Docker trial runner for pooling CPU/Docker slots across hosts (e.g. a3 + a2)."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import tarfile
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

from autoenvscaling.rewind.runner import DOCKER_ENVIRONMENT, DockerPublicNetworkRunner
from autoenvscaling.validation.harbor_runner import (
    AgentSpec,
    HarborRunner,
    RunResult,
    TrialOutcome,
    TrialRunner,
)


def _dir_digest(task_dir: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(task_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(task_dir).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(path.read_bytes())
            h.update(b"\0")
    return h.hexdigest()[:24]


def _tar_dir_bytes(directory: Path, *, max_file_mb: int = 20) -> bytes:
    buf = io.BytesIO()
    limit = max_file_mb * 1024 * 1024
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.stat().st_size <= limit:
                tf.add(path, arcname=path.relative_to(directory).as_posix())
    return buf.getvalue()


def _extract_tar_bytes(data: bytes, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        tf.extractall(dest, filter="data")


def _rewrite_obj(obj: Any, rewrites: list[tuple[str, str]]) -> Any:
    if not rewrites:
        return obj
    if isinstance(obj, str):
        for old, new in rewrites:
            obj = obj.replace(old, new)
        return obj
    if isinstance(obj, dict):
        return {k: _rewrite_obj(v, rewrites) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rewrite_obj(v, rewrites) for v in obj]
    return obj


class RemoteHarborRunner:
    """TrialRunner client that delegates Harbor trials to a remote worker over HTTP."""

    def __init__(self, base_url: str, jobs_root: Path, *, timeout_sec: float = 2400.0):
        self.base_url = base_url.rstrip("/")
        self.jobs_root = Path(jobs_root)
        self.timeout_sec = timeout_sec
        self._uploaded: set[str] = set()
        self._upload_locks: dict[str, asyncio.Lock] = {}

    async def _ensure_task(self, session: aiohttp.ClientSession, task_dir: Path) -> str:
        digest = _dir_digest(task_dir)
        if digest in self._uploaded:
            return digest
        lock = self._upload_locks.setdefault(digest, asyncio.Lock())
        async with lock:
            if digest in self._uploaded:
                return digest
            async with session.head(f"{self.base_url}/tasks/{digest}") as resp:
                if resp.status == 200:
                    self._uploaded.add(digest)
                    return digest
            payload = await asyncio.to_thread(_tar_dir_bytes, task_dir)
            async with session.put(f"{self.base_url}/tasks/{digest}", data=payload) as resp:
                resp.raise_for_status()
            self._uploaded.add(digest)
            return digest

    async def run(
        self,
        task_dir: Path,
        agent: AgentSpec,
        *,
        n_attempts: int = 1,
        label: str = "trial",
        instruction: str | None = None,
        public_network: bool = False,
        allowed_hosts: tuple[str, ...] = (),
        trial_slots: asyncio.Semaphore | None = None,
    ) -> RunResult:
        del trial_slots  # Remote worker enforces its own slot semaphore.
        timeout = aiohttp.ClientTimeout(total=self.timeout_sec)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            digest = await self._ensure_task(session, Path(task_dir))
            body = {
                "task_digest": digest,
                "agent": {
                    "name": agent.name,
                    "model_name": agent.model_name,
                    "kwargs": dict(agent.kwargs),
                    "env": dict(agent.env),
                    "timeout_sec": agent.timeout_sec,
                    "extra_allowed_hosts": list(agent.extra_allowed_hosts),
                    "import_path": agent.import_path,
                },
                "n_attempts": n_attempts,
                "label": label,
                "instruction": instruction,
                "public_network": public_network,
                "allowed_hosts": list(allowed_hosts),
            }
            async with session.post(f"{self.base_url}/run", json=body) as resp:
                resp.raise_for_status()
                data = await resp.json()

        job_dir = self.jobs_root / label / f"remote-{uuid.uuid4().hex[:10]}"
        job_dir.mkdir(parents=True, exist_ok=True)
        outcomes: list[TrialOutcome] = []
        for item in data["outcomes"]:
            trial_dir = None
            tar_b64 = item.pop("trial_tar_b64", None)
            if tar_b64:
                trial_dir = job_dir / item["trial_name"]
                await asyncio.to_thread(_extract_tar_bytes, base64.b64decode(tar_b64), trial_dir)
            item["trial_dir"] = trial_dir
            outcomes.append(TrialOutcome(**item))
        return RunResult(outcomes=outcomes, job_dir=job_dir)


class MultiHostRunner:
    """Spread trials dynamically across local + remote Harbor runners by free slot capacity."""

    def __init__(self, runners: list[tuple[TrialRunner, int]]):
        if not runners:
            raise ValueError("MultiHostRunner requires at least one runner")
        self._runners = [r for r, _ in runners]
        self._caps = [c for _, c in runners]
        self._sems = [asyncio.Semaphore(c) for _, c in runners]
        self._in_use = [0] * len(runners)
        self.concurrency = sum(self._caps)

    def _allocate(self, n_attempts: int) -> list[tuple[int, int]]:
        """Choose (host_idx, count) pairs weighted by currently free slots."""
        free = [max(0, cap - used) for cap, used in zip(self._caps, self._in_use)]
        if n_attempts == 1:
            # Prefer host with most free slots (ties favor index 0 = local).
            best = max(range(len(self._runners)), key=lambda i: (free[i], self._caps[i] - self._in_use[i]))
            return [(best, 1)]
        weights = [f if sum(free) > 0 else c for f, c in zip(free, self._caps)]
        total_w = sum(weights) or 1
        alloc = [0] * len(self._runners)
        rem = n_attempts
        for i, w in enumerate(weights):
            share = min(rem, int(n_attempts * w / total_w))
            alloc[i] = share
            rem -= share
        order = sorted(range(len(self._runners)), key=lambda i: (-free[i], self._in_use[i]))
        for idx in range(rem):
            alloc[order[idx % len(order)]] += 1
        return [(i, cnt) for i, cnt in enumerate(alloc) if cnt > 0]

    async def _run_on(self, idx: int, task_dir: Path, agent: AgentSpec, n: int, kwargs: dict) -> RunResult:
        self._in_use[idx] += n
        try:
            runner = self._runners[idx]
            backend = runner.runner if isinstance(runner, DockerPublicNetworkRunner) else runner
            if isinstance(backend, HarborRunner):
                return await runner.run(task_dir, agent, n_attempts=n, trial_slots=self._sems[idx], **kwargs)
            return await runner.run(task_dir, agent, n_attempts=n, **kwargs)
        finally:
            self._in_use[idx] -= n

    async def run(self, task_dir: Path, agent: AgentSpec, *, n_attempts: int = 1, **kwargs) -> RunResult:
        kwargs.pop("trial_slots", None)
        plan = self._allocate(n_attempts)
        if len(plan) == 1:
            idx, cnt = plan[0]
            return await self._run_on(idx, task_dir, agent, cnt, kwargs)
        parts = await asyncio.gather(*(self._run_on(idx, task_dir, agent, cnt, kwargs) for idx, cnt in plan))
        outcomes = [o for part in parts for o in part.outcomes]
        return RunResult(outcomes=outcomes, job_dir=parts[0].job_dir)


def _create_worker_app(work_dir: Path, slots: int, rewrites: list[tuple[str, str]]) -> web.Application:
    tasks_dir = work_dir / "tasks"
    jobs_dir = work_dir / "jobs"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(slots)
    runner = DockerPublicNetworkRunner(
        HarborRunner(jobs_dir, env_type="docker", max_concurrent=slots,
                     environment_import_path=DOCKER_ENVIRONMENT)
    )
    in_use = {"count": 0}

    async def health(_request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "slots": slots, "in_use": in_use["count"]})

    async def has_task(request: web.Request) -> web.Response:
        digest = request.match_info["digest"]
        return web.Response(status=200 if (tasks_dir / digest / "task.toml").is_file() else 404)

    async def put_task(request: web.Request) -> web.Response:
        digest = request.match_info["digest"]
        dest = tasks_dir / digest
        if not (dest / "task.toml").is_file():
            raw = await request.read()
            tmp = Path(tempfile.mkdtemp(dir=tasks_dir, prefix=f".{digest}-"))
            await asyncio.to_thread(_extract_tar_bytes, raw, tmp)
            if not dest.exists():
                tmp.replace(dest)
            else:
                import shutil
                shutil.rmtree(tmp, ignore_errors=True)
        return web.Response(status=200)

    async def run_trials(request: web.Request) -> web.Response:
        body = await request.json()
        digest = body["task_digest"]
        task_dir = tasks_dir / digest
        if not (task_dir / "task.toml").is_file():
            return web.Response(status=404, text=f"unknown task digest {digest}")
        raw_agent = body["agent"]
        kwargs = _rewrite_obj(raw_agent.get("kwargs", {}), rewrites)
        if kwargs.get("solution_dir"):
            kwargs["solution_dir"] = str(task_dir / "solution")
        env = _rewrite_obj(raw_agent.get("env", {}), rewrites)
        agent = AgentSpec(
            name=raw_agent["name"],
            model_name=raw_agent.get("model_name"),
            kwargs=kwargs,
            env=env,
            timeout_sec=raw_agent.get("timeout_sec"),
            extra_allowed_hosts=tuple(raw_agent.get("extra_allowed_hosts", ())),
            import_path=raw_agent.get("import_path"),
        )
        n_attempts = int(body.get("n_attempts", 1))
        in_use["count"] += n_attempts
        try:
            result = await runner.run(
                task_dir,
                agent,
                n_attempts=n_attempts,
                label=body.get("label", "trial"),
                instruction=body.get("instruction"),
                trial_slots=sem,
            )
        finally:
            in_use["count"] -= n_attempts

        out = []
        for outcome in result.outcomes:
            row = asdict(outcome)
            tdir = outcome.trial_dir
            row["trial_dir"] = None
            if tdir is not None and tdir.is_dir():
                tar_bytes = await asyncio.to_thread(_tar_dir_bytes, tdir)
                row["trial_tar_b64"] = base64.b64encode(tar_bytes).decode("ascii")
            out.append(row)
        return web.json_response({"outcomes": out})

    app = web.Application(client_max_size=256 * 1024 * 1024)
    app.router.add_get("/health", health)
    app.router.add_head("/tasks/{digest}", has_task)
    app.router.add_put("/tasks/{digest}", put_task)
    app.router.add_post("/run", run_trials)
    return app


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18680)
    parser.add_argument("--work-dir", type=Path, default=Path("/root/hejingyu/remote-worker"))
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--rewrite", action="append", default=[], help="OLD=NEW string rewrite for agent env/kwargs")
    args = parser.parse_args(argv)
    rewrites = [tuple(item.split("=", 1)) for item in args.rewrite if "=" in item]
    app = _create_worker_app(args.work_dir, args.slots, rewrites)
    web.run_app(app, host=args.host, port=args.port, print=lambda s: print(s, flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
