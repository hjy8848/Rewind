"""Host-side HTTP task service for Docker proposer sandboxes.

Allows ``aes-validate`` and ``solver_model`` inside a Docker proposer container to run Harbor
child trials on the host without exposing ``/var/run/docker.sock`` or requiring Docker-in-Docker.
Uses the exact same ``/tools/validate`` and ``/tools/solve`` HTTP contract as
``autoenvscaling.sandbox.task_service``.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Self

from aiohttp import web
from harbor.utils.container_cache import docker_build_context_hash

from autoenvscaling.calibration.solver import SolverEndpoint, run_solver
from autoenvscaling.config import Settings
from autoenvscaling.proposer.solver_tool import build_report
from autoenvscaling.rewind.runner import DOCKER_ENVIRONMENT, DockerPublicNetworkRunner, RewindRunner
from autoenvscaling.tasks import HarborTask
from autoenvscaling.validation.admission import EXECUTION_CHECKS, has_infra_error, validate
from autoenvscaling.validation.harbor_runner import HarborRunner, TrialRunner

logger = logging.getLogger(__name__)
ENV_DOCKER_NETWORK = "REWIND_DOCKER_NETWORK"


def docker_network_gateway(network_name: str, *, docker: str = "docker") -> str:
    """Return the IPv4 gateway IP of a Docker bridge network (reachable from containers)."""
    proc = subprocess.run(
        [docker, "network", "inspect", network_name,
         "--format", "{{(index .IPAM.Config 0).Gateway}}"],
        capture_output=True, text=True, check=False, timeout=10,
    )
    gw = (proc.stdout or "").strip()
    if proc.returncode != 0 or not gw or gw == "<no value>":
        raise RuntimeError(
            f"failed to resolve gateway for Docker network {network_name!r}: "
            f"{(proc.stderr or proc.stdout).strip()}"
        )
    return gw


def _extract_task_archive(archive: bytes, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as bundle:
        members = bundle.getmembers()
        if any(not (entry.isreg() or entry.isdir()) for entry in members):
            raise ValueError("task archives must contain only regular files and directories")
        bundle.extractall(dest, members=members, filter="data")


class DockerTaskService:
    """Host-side aiohttp server serving ``/tools/validate`` and ``/tools/solve`` over Docker."""

    def __init__(
        self,
        root: Path,
        settings: Settings,
        *,
        solver: SolverEndpoint | None = None,
        max_solve_calls: int | None = None,
        max_solve_n: int = 8,
        bind_host: str = "127.0.0.1",
        advertise_host: str | None = None,
        port: int = 0,
        runner_factory=None,
        offline_pi: bool = False,
        trial_slots: asyncio.Semaphore | None = None,
    ):
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._settings = settings
        self._solver = solver
        self._max_solve_calls = max_solve_calls
        self._max_solve_n = max_solve_n
        self._solve_calls = 0
        self._bind_host = bind_host
        self._advertise_host = advertise_host or bind_host
        self._port = port
        self._runner_factory = runner_factory
        self._offline_pi = offline_pi
        self._trial_slots = trial_slots
        self._validations = {}
        self._lock = asyncio.Lock()
        self._app_runner: web.AppRunner | None = None
        self._bound_port: int | None = None

    @property
    def endpoint(self) -> str:
        if self._bound_port is None:
            raise RuntimeError("DockerTaskService has not been started")
        return f"http://{self._advertise_host}:{self._bound_port}"

    def _make_runner(self, jobs_dir: Path) -> TrialRunner:
        if self._runner_factory is not None:
            return self._runner_factory(jobs_dir)
        base: TrialRunner = DockerPublicNetworkRunner(
            HarborRunner(jobs_dir, env_type="docker", max_concurrent=self._max_solve_n,
                         environment_import_path=DOCKER_ENVIRONMENT, trial_slots=self._trial_slots)
        )
        if self._offline_pi:
            return RewindRunner(base, offline=True)
        return base

    async def handle_validate(self, request: web.Request) -> web.Response:
        only = request.query.get("only")
        if only not in (None, "reference", "empty"):
            raise web.HTTPBadRequest(text="only must be reference or empty")
        if self._lock.locked():
            raise web.HTTPTooManyRequests(text="a child trial is already running")
        body = await request.read()
        async with self._lock:
            report = await self.run_validate(body, only=only)
        return web.json_response(report)

    async def handle_solve(self, request: web.Request) -> web.Response:
        if self._solver is None:
            return web.json_response({"error": "solver_model is disabled"}, status=403)
        try:
            attempts = int(request.query.get("n", "1"))
        except ValueError as exc:
            raise web.HTTPBadRequest(text="n must be an integer") from exc
        if not 1 <= attempts <= self._max_solve_n:
            raise web.HTTPBadRequest(text=f"n must be between 1 and {self._max_solve_n}")
        if self._max_solve_calls is not None and self._solve_calls >= self._max_solve_calls:
            return web.json_response(
                {"error": f"solver_model call limit reached ({self._solve_calls}/{self._max_solve_calls})"},
                status=429,
            )
        if self._lock.locked():
            raise web.HTTPTooManyRequests(text="a child trial is already running")
        body = await request.read()
        async with self._lock:
            self._solve_calls += 1
            report = await self.run_solve(body, n=attempts, hints=request.query.get("hints"))
        return web.json_response(report)

    async def run_validate(self, archive: bytes, *, only: str | None = None) -> dict:
        work = Path(tempfile.mkdtemp(prefix="validate-", dir=self._root))
        task_dir = work / "task"
        try:
            _extract_task_archive(archive, task_dir)
        except (tarfile.TarError, ValueError, OSError) as exc:
            return {"passed": False, "error": f"invalid task archive: {exc}", "checks": []}
        try:
            digest = docker_build_context_hash(context=task_dir)
            report = self._validations.get(digest)
            if report is None:
                report = await validate(
                    HarborTask(task_dir), self._settings, checks=EXECUTION_CHECKS,
                    runner=self._make_runner(work / "jobs"),
                )
                if not has_infra_error(report):
                    self._validations[digest] = report
            payload = report.to_dict()
            if only in ("reference", "empty"):
                wanted = "reference_solution" if only == "reference" else "empty_solution"
                filtered = [c for c in payload.get("checks", []) if c["name"] == wanted]
                if filtered:
                    payload["checks"] = filtered
                    payload["passed"] = all(c["passed"] for c in filtered)
            return payload
        except Exception as exc:
            logger.exception("DockerTaskService validate failed")
            return {"passed": False, "error": f"{type(exc).__name__}: {exc}", "checks": []}

    async def run_solve(self, archive: bytes, *, n: int = 1, hints: str | None = None) -> dict:
        if self._solver is None:
            return {"error": "solver_model is disabled or no solver endpoint is configured"}
        work = Path(tempfile.mkdtemp(prefix="solve-", dir=self._root))
        task_dir = work / "task"
        try:
            _extract_task_archive(archive, task_dir)
        except (tarfile.TarError, ValueError, OSError) as exc:
            return {"error": f"invalid task archive: {exc}"}
        task = HarborTask(task_dir)
        started = time.monotonic()
        try:
            trajectories = await run_solver(
                task,
                self._solver,
                n=n,
                harbor_env="docker",
                hints=hints,
                runner=self._make_runner(work / "jobs"),
            )
            return build_report(task, list(trajectories), self._settings, time.monotonic() - started)
        except Exception as exc:
            logger.exception("DockerTaskService solve failed")
            return {"error": f"{type(exc).__name__}: {exc}"}

    async def start(self) -> str:
        app = web.Application(client_max_size=256 * 1024 * 1024)
        app.router.add_post("/tools/validate", self.handle_validate)
        app.router.add_post("/tools/solve", self.handle_solve)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host=self._bind_host, port=self._port)
        await site.start()
        assert site._server is not None and site._server.sockets
        self._bound_port = int(site._server.sockets[0].getsockname()[1])
        self._app_runner = runner
        logger.info("DockerTaskService listening on %s (bind=%s)", self.endpoint, self._bind_host)
        return self.endpoint

    async def close(self) -> None:
        if self._app_runner is not None:
            await self._app_runner.cleanup()
            self._app_runner = None
            self._bound_port = None

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.close()


def resolve_service_hosts(env: dict[str, str] | None = None) -> tuple[str, str]:
    """Return ``(bind_host, advertise_host)`` reachable from Docker proposer containers."""
    cfg = os.environ if env is None else env
    network = (cfg.get(ENV_DOCKER_NETWORK) or "").strip()
    if network:
        gw = docker_network_gateway(network)
        return gw, gw
    return "0.0.0.0", "host.docker.internal"
