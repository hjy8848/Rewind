"""Persistent Apptainer sandboxes backed by local, trusted SIF images."""

from __future__ import annotations

import io
import math
import os
import re
import shutil
import tarfile
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path, PurePosixPath

from autoenvscaling.sandbox.base import ExecResult, SandboxSpec
from autoenvscaling.sandbox.docker_backend import (
    TIMEOUT_RETURNCODE,
    CompletedCommand,
    _tar_dir,
    _tar_single_file,
    run_command,
)


def _check(result: CompletedCommand, operation: str) -> None:
    if result.returncode:
        raise RuntimeError(f"{operation} failed (rc={result.returncode}): "
                           f"{result.stderr.decode(errors='replace').strip()[-2000:]}")


def _path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"expected an absolute sandbox path: {value}")
    return path


class ApptainerSandbox:
    def __init__(self, *, binary: str, spec: SandboxSpec, directory: Path,
                 name: str, client_env: dict[str, str]):
        self._binary = binary
        self._directory = directory
        self._name = name
        self._slice = f"{name}.slice"
        self._spec = spec
        self._client_env = client_env
        self._deadline = time.monotonic() + spec.timeout_s
        self._closed = False

    @property
    def _scope(self) -> list[str]:
        remaining = max(1, math.ceil(self._deadline - time.monotonic()))
        return ["systemd-run", "--user", "--scope", "--quiet", f"--slice={self._slice}",
                f"--property=RuntimeMaxSec={remaining}"]

    async def _control(self, *args: str, timeout: float = 120) -> CompletedCommand:
        return await run_command(args, env=self._client_env, timeout=timeout, inherit_env=False)

    async def _start(self, image: Path) -> None:
        _check(await self._control(
            "systemctl", "--user", "set-property", "--runtime", self._slice,
            f"CPUQuota={100 * self._spec.cpu}%", f"MemoryMax={self._spec.memory_gib}G",
            "TasksMax=1024"),
            "sandbox resource limits")
        _check(await self._control(
            *self._scope, self._binary, "instance", "start", "--fakeroot", "--cleanenv",
            "--containall", "--no-mount", "home,tmp,bind-paths,cwd,hostfs",
            "--net", "--network", "none", "--writable-tmpfs",
            "--bind", f"{self._directory / 'workspace'}:{self._spec.workdir}",
            "--bind", f"{self._directory / 'control'}:/run/aes-control:ro",
            str(image), self._name), "Apptainer instance start")

    async def model_endpoint(self, upstream: str, key: str | None, *, trials_dir: Path,
                             model: str | None = None, solver_env: dict[str, str] | None = None) -> str:
        """Expose a fixed model endpoint through this instance's private socket."""
        from autoenvscaling.sandbox.model_proxy import LOOPBACK_RELAY, ModelProxy
        from autoenvscaling.sandbox.task_service import TaskService
        bases = os.environ.get("AES_APPTAINER_TASK_BASES")
        solver_env = solver_env or {}
        solver_model = solver_env.get("AES_SOLVER_MODEL")
        solver_url = solver_env.get("AES_SOLVER_BASE_URL")
        socket = self._directory / "control" / "model.sock"
        worker_env = {**self._client_env,
                      **{k: os.environ[k] for k in ("PYTHONPATH", "AES_APPTAINER_BIN")
                         if k in os.environ},
                      **{k: v for k, v in solver_env.items()
                         if k.startswith(("AES_VALIDATION_", "AES_CALIBRATION_"))},
                      "NO_PROXY": "localhost,127.0.0.1,::1"}
        task_service = (TaskService(trials_dir, self._scope,
                                    {**worker_env, "AES_APPTAINER_TASK_BASES": bases,
                                     "AES_APPTAINER_MODEL_SOCKET": str(socket),
                                     "AES_SOLVER_MODEL": solver_model or "",
                                     "AES_SOLVER_REASONING": solver_env.get("AES_SOLVER_REASONING", "")})
                        if bases else None)
        solver = (solver_url, solver_env.get("AES_SOLVER_API_KEY")) if solver_url and solver_model else None
        self._proxy = ModelProxy(upstream, key, task_service=task_service, solver=solver,
                                 model=model, solver_model=solver_model)
        await self._proxy.start(socket)
        await self.write_file("/tmp/aes-model-relay.py", LOOPBACK_RELAY.encode())
        result = await self.exec("sh", "-c",
                                 "python3 /tmp/aes-model-relay.py /run/aes-control/model.sock "
                                 ">/tmp/aes-model-port 2>/tmp/aes-model-error &")
        if not result.ok:
            raise RuntimeError("could not start the in-sandbox model relay")
        result = await self.exec("sh", "-c",
                                 'while [ ! -s /tmp/aes-model-port ]; do sleep 0.1; done; cat /tmp/aes-model-port',
                                 timeout_s=10)
        if not result.ok or not result.stdout.strip().isdigit():
            raise RuntimeError("the in-sandbox model relay did not start")
        return f"http://127.0.0.1:{result.stdout.strip()}"

    async def _exec(self, cmd: list[str], *, workdir: str | None = None,
                    env: dict[str, str] | None = None, stdin: bytes | None = None,
                    timeout_s: float = 120) -> CompletedCommand:
        if self._closed:
            raise RuntimeError("Apptainer sandbox is closed")
        timeout = min(timeout_s, self._deadline - time.monotonic())
        if timeout <= 0:
            return CompletedCommand(TIMEOUT_RETURNCODE, b"", b"sandbox lifetime expired", True)
        command_env = dict(self._client_env)
        for key, value in {**self._spec.env, **(env or {})}.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key):
                raise ValueError(f"invalid sandbox environment variable: {key!r}")
            command_env[f"APPTAINERENV_{key}"] = value
        return await run_command(
            [*self._scope, self._binary, "exec", "--cleanenv",
             "--pwd", str(_path(workdir or self._spec.workdir)), f"instance://{self._name}",
             "/usr/bin/timeout", "-k", "5", str(timeout), *cmd],
            stdin=stdin, env=command_env, timeout=timeout + 15, inherit_env=False)

    async def exec(self, *cmd: str, timeout_s: int | None = None, workdir: str | None = None,
                   env: dict[str, str] | None = None) -> ExecResult:
        if not cmd:
            raise ValueError("exec needs a command")
        result = await self._exec(list(cmd), workdir=workdir, env=env,
                                  timeout_s=timeout_s if timeout_s is not None else self._spec.timeout_s)
        return ExecResult(result.returncode, result.stdout.decode(errors="replace"),
                          result.stderr.decode(errors="replace"),
                          result.timed_out or result.returncode in (124, 137))

    async def _upload(self, directory: PurePosixPath, contents: bytes) -> None:
        _check(await self._exec(["mkdir", "-p", "--", str(directory)]), "sandbox mkdir")
        _check(await self._exec(["tar", "-xf", "-", "-C", str(directory), "--no-same-owner"],
                                stdin=contents, timeout_s=1800), "sandbox upload")

    async def write_file(self, remote_path: str, data: bytes) -> None:
        path = _path(remote_path)
        await self._upload(path.parent, _tar_single_file(path.name, data))

    async def read_file(self, remote_path: str) -> bytes:
        path = str(_path(remote_path))
        result = await self._exec(["cat", "--", path], timeout_s=600)
        if result.returncode != 0:
            raise FileNotFoundError(f"{path}: {result.stderr.decode(errors='replace').strip()}")
        return result.stdout

    async def upload_dir(self, local_dir: Path, remote_dir: str) -> None:
        await self._upload(_path(remote_dir), _tar_dir(Path(local_dir)))

    async def download_dir(self, remote_dir: str, local_dir: Path) -> None:
        path = str(_path(remote_dir))
        result = await self._exec(["tar", "-cf", "-", "-C", path, "."], timeout_s=1800)
        _check(result, "sandbox download")
        local_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(result.stdout)) as tar:
            tar.extractall(local_dir, filter="data")

    async def terminate(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            proxy = getattr(self, "_proxy", None)
            if proxy is not None:
                await proxy.close()
        finally:
            await self._stop_instance()

    async def _stop_instance(self) -> None:
        try:
            await self._control(self._binary, "instance", "stop", self._name, timeout=12)
        finally:
            try:
                _check(await self._control("systemctl", "--user", "stop", self._slice),
                       "sandbox slice stop")
            finally:
                shutil.rmtree(self._directory)


class ApptainerBackend:
    """Run each episode in a networkless Apptainer instance with its own cgroup."""

    name = "apptainer"

    async def create(self, spec: SandboxSpec) -> ApptainerSandbox:
        image = Path(spec.image).resolve(strict=True)
        if not image.is_file() or image.suffix != ".sif":
            raise ValueError("the Apptainer sandbox requires a local .sif image")
        if min(spec.cpu, spec.memory_gib, spec.timeout_s) <= 0:
            raise ValueError("sandbox CPU, memory, and lifetime must be positive")
        _path(spec.workdir)
        if ":" in spec.workdir or "," in spec.workdir or spec.workdir == "/":
            raise ValueError(f"invalid workspace mount point: {spec.workdir}")
        binary = (os.environ.get("AES_APPTAINER_BIN") or shutil.which("apptainer")
                  or shutil.which("singularity"))
        if not binary:
            raise RuntimeError("apptainer or singularity must be on PATH")
        client_env = {k: v for k, v in os.environ.items()
                      if k in ("PATH", "HOME", "USER", "LOGNAME", "XDG_RUNTIME_DIR",
                               "DBUS_SESSION_BUS_ADDRESS", "TMPDIR", "APPTAINER_TMPDIR",
                               "APPTAINER_CACHEDIR", "LD_LIBRARY_PATH")}
        client_env["APPTAINER_IGNORE_FAKEROOT_COMMAND"] = "1"
        for key in spec.secrets:
            if key not in os.environ:
                raise KeyError(f"sandbox secret not set: {key}")
        spec_env = {**spec.env, **{key: os.environ[key] for key in spec.secrets}}
        spec = replace(spec, env=spec_env)
        runtime_dir = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
        directory = Path(tempfile.mkdtemp(prefix="aes-apptainer-", dir=runtime_dir)).resolve()
        (directory / "workspace").mkdir()
        (directory / "control").mkdir()
        sandbox = ApptainerSandbox(binary=binary, spec=spec, directory=directory,
                                   name=f"aes{uuid.uuid4().hex}", client_env=client_env)
        try:
            await sandbox._start(image)
        except BaseException:
            await sandbox.terminate()
            raise
        return sandbox
