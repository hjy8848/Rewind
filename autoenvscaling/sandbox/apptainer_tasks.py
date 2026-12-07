"""Build and run Harbor tasks against a configured, offline Apptainer base set."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import shutil
import sys
import time
import tomllib
from pathlib import Path, PurePosixPath

import tomli_w

from autoenvscaling.sandbox.docker_backend import run_command

_PATH = re.compile(r"[A-Za-z0-9_./-]+")


def _safe_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not _PATH.fullmatch(value) or ".." in path.parts:
        raise ValueError(f"unsupported Dockerfile path: {value}")
    return path


def _recipe(context: Path, bases: dict[str, str]) -> tuple[str, str, str, str]:
    """Translate the offline subset used by simple single-stage Python tasks."""
    dockerfile = context / "Dockerfile"
    lines = dockerfile.read_text().replace("\\\n", " ").splitlines()
    base = None
    post = ["set -e"]
    files = []
    workdir = PurePosixPath("/")
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        action, _, args = line.partition(" ")
        args = args.strip()
        action = action.upper()
        if action == "FROM" and base is None:
            if args not in bases:
                raise ValueError(f"Dockerfile FROM must name a configured offline base: {args!r}")
            base = Path(bases[args]).resolve(strict=True)
            if not base.is_file() or base.suffix != ".sif" or not _PATH.fullmatch(str(base)):
                raise ValueError("an offline base must be a local SIF with a simple absolute path")
        elif base is None:
            raise ValueError("Dockerfile must begin with FROM")
        elif action == "WORKDIR":
            path = _safe_path(args)
            if path.root != "/" or path == PurePosixPath("/"):
                raise ValueError("WORKDIR must be an absolute directory")
            workdir = path
            post += [f"mkdir -p {path}", f"cd {path}"]
        elif action == "COPY":
            operands = json.loads(args) if args.startswith("[") else shlex.split(args)
            if len(operands) != 2 or not all(isinstance(x, str) for x in operands):
                raise ValueError("COPY requires one source and one destination")
            source, target = map(_safe_path, operands)
            host = context / source
            if source.is_absolute() or not host.exists() or not host.resolve().is_relative_to(context):
                raise ValueError(f"COPY source must be in the task environment directory: {source}")
            if any(p.is_symlink() for p in [host, *host.rglob("*")]):
                raise ValueError("COPY sources must contain no symbolic links")
            if str(target) == "/":
                raise ValueError("COPY to the container root is unsupported")
            mount = f"/opt/aes-build-copy-{len(files)}"
            files.append(f"    {host} {mount}")
            destination = shlex.quote(str(workdir / target))
            if operands[1].endswith("/") or host.is_dir():
                post += [f"mkdir -p {destination}"]
                if host.is_file():
                    destination += "/"
            contents = f"{mount}/." if host.is_dir() else mount
            post += [f"cp -R {contents} {destination}", f"rm -rf {mount}"]
        elif action == "RUN" and args and not args.startswith(("[", "--")):
            post.append(args)
        else:
            raise ValueError(f"unsupported offline Dockerfile instruction: {action}")
    if base is None:
        raise ValueError("Dockerfile has no FROM instruction")
    return (f"Bootstrap: localimage\nFrom: {base}\n", "\n".join(files),
            "\n".join(post) + "\n", str(workdir))


async def _build_image(context: Path, work: Path, bases: dict[str, str]) -> tuple[Path, str]:
    work.mkdir()
    header, files, commands, container_dir = _recipe(context, bases)
    script = work / "build-task.sh"
    script.write_text(commands)
    recipe = work / "task.def"
    recipe.write_text(f"{header}\n%files\n{files}\n    {script} /opt/aes-build-task.sh\n"
                      "\n%post\n    /bin/sh /opt/aes-build-task.sh\n    rm /opt/aes-build-task.sh\n")
    image = work / "task.sif"
    binary = os.environ.get("AES_APPTAINER_BIN") or shutil.which("singularity") or shutil.which("apptainer")
    if not binary:
        raise RuntimeError("Apptainer must be installed for offline task builds")
    result = await run_command([binary, "build", str(image), str(recipe)], timeout=300)
    (work / "build.log").write_bytes(result.stdout + b"\n" + result.stderr)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-2500:])
    return image, container_dir


def _configure_image(environment: dict, image: Path, container_dir: str) -> None:
    environment["docker_image"] = str(image)
    if container_dir != "/":
        environment.setdefault("workdir", container_dir)
    environment["network_mode"] = "no-network"
    environment.pop("allow_internet", None)
    environment.pop("allowed_hosts", None)


async def prepare_task(task: Path, work: Path, bases: dict[str, str]) -> None:
    """Prepare a private copy for Harbor; the submitted task is kept intact."""
    task = task.resolve()
    config = task / "task.toml"
    data = tomllib.loads(config.read_text())
    environment = data.setdefault("environment", {})
    verifier = data.setdefault("verifier", {})
    disabled = {"services", "mounts", "volumes", "privileged", "mcp_servers", "env"}
    if (disabled & environment.keys() or disabled & verifier.get("environment", {}).keys()
            or data.get("steps") or {"env", "collect"} & verifier.keys()
            or "env" in data.get("agent", {}) or "env" in data.get("solution", {})):
        raise ValueError("the offline runner requires a self-contained single-step task")
    for artifact in data.get("artifacts", []):
        if not isinstance(artifact, str) or not _safe_path(artifact).is_relative_to("/app"):
            raise ValueError("offline tasks support file artifacts with simple paths under /app")
    image, container_dir = await _build_image(task / "environment", work / "agent-image", bases)
    _configure_image(environment, image, container_dir)
    verifier_context = task / "tests"
    separate_build = (verifier_context / "Dockerfile").is_file()
    if separate_build or verifier.get("environment_mode") == "separate" or "environment" in verifier:
        if separate_build:
            image, container_dir = await _build_image(verifier_context, work / "verifier-image", bases)
        verifier["environment_mode"] = "separate"
        _configure_image(verifier.setdefault("environment", {}), image, container_dir)
    config.write_text(tomli_w.dumps(data))
    for name in ("tests/test.sh", "solution/solve.sh"):
        file = task / name
        file.chmod(file.stat().st_mode | 0o111)


async def _validate(task: Path, work: Path) -> dict:
    from autoenvscaling.config import Settings
    from autoenvscaling.tasks import HarborTask
    from autoenvscaling.validation.admission import EXECUTION_CHECKS, validate
    from autoenvscaling.validation.harbor_runner import AgentSpec, HarborRunner

    if os.geteuid() != 0 or Path("/proc/self/uid_map").read_text().split()[:2] in ([], ["0", "0"]):
        raise RuntimeError("the offline worker requires an isolated root-mapped user namespace")
    runtime = os.environ.get("AES_APPTAINER_BIN") or shutil.which("singularity") or shutil.which("apptainer")
    if not runtime:
        raise RuntimeError("Apptainer must be installed for offline task trials")
    os.environ["AES_APPTAINER_BIN"] = runtime
    # Harbor's backend requests fakeroot. This worker is already mapped to an
    # unprivileged host UID, so requesting a second mapping would need newuidmap.
    wrapper = work / "singularity"
    wrapper.write_text("""#!/bin/bash
args=()
for arg in "$@"; do
    if [[ "$arg" != --fakeroot ]]; then args+=("$arg"); fi
done
exec "$AES_APPTAINER_BIN" "${args[@]}"
""")
    wrapper.chmod(0o700)
    os.environ["PATH"] = f"{work}{os.pathsep}{os.environ['PATH']}"
    settings = Settings.load()
    settings.work_dir = work
    settings.sandbox.harbor_env = "singularity"
    await prepare_task(task, work, json.loads(os.environ["AES_APPTAINER_TASK_BASES"]))
    runner = HarborRunner(work / "jobs", env_type="singularity", max_retries=0,
                          environment_import_path="autoenvscaling.sandbox.offline_singularity:OfflineSingularity",
                          environment_kwargs={"singularity_no_mount": "home,tmp,bind-paths,cwd,hostfs"})
    request_path = work / "request.json"
    request = json.loads(request_path.read_text()) if request_path.exists() else {"kind": "validate"}
    if request["kind"] == "solve":
        return await _solve(HarborTask(task), settings, runner, request)
    if only := request.get("only"):
        name = f"{only}_solution"
        result = await runner.run(task, AgentSpec.reference() if only == "reference" else
                                  AgentSpec.empty(), label=only)
        reward = result.outcomes[0].reward if result.outcomes else None
        passed = reward is not None and (reward >= settings.validation.reference_min_reward
                                         if only == "reference" else
                                         reward < settings.validation.empty_max_reward)
        return {"task_id": task.name, "passed": passed,
                "checks": [{"name": name, "passed": passed,
                            "detail": f"{only} reward: {reward}", "data": {"reward": reward}}]}
    report = await validate(HarborTask(task), settings, checks=EXECUTION_CHECKS, runner=runner)
    return report.to_dict()


async def _solve(task, settings, runner, request: dict) -> dict:
    from dataclasses import replace

    from autoenvscaling.calibration.solver import SolverEndpoint, run_solver
    from autoenvscaling.proposer.solver_tool import build_report
    from autoenvscaling.sandbox.model_proxy import LOOPBACK_RELAY

    class OfflineRunner:
        async def run(self, task_dir, agent, **kwargs):
            return await runner.run(task_dir, replace(
                agent, import_path="autoenvscaling.sandbox.offline_pi:OfflinePi"), **kwargs)

    started = time.monotonic()
    port_cmd = await asyncio.create_subprocess_exec(
        sys.executable, "-c", LOOPBACK_RELAY, os.environ["AES_APPTAINER_MODEL_SOCKET"],
        stdout=asyncio.subprocess.PIPE)
    try:
        port = (await asyncio.wait_for(port_cmd.stdout.readline(), 8)).decode().strip()
        if not port.isdigit():
            raise RuntimeError("the solver model relay did not start")
        endpoint = SolverEndpoint(base_url=f"http://127.0.0.1:{port}/solver/v1",
                                  model=os.environ["AES_SOLVER_MODEL"], install_hosts=())
        trajectories = await run_solver(task, endpoint, n=request["n"], harbor_env="singularity",
                                        hints=request.get("hints"), runner=OfflineRunner())
        if not any(attempt.reward is not None for attempt in trajectories):
            return {"error": "the offline solver produced no scored trials",
                    "attempts": [attempt.verifier_output for attempt in trajectories]}
        return build_report(task, trajectories, settings, time.monotonic() - started)
    finally:
        if port_cmd.returncode is None:
            port_cmd.terminate()
        await port_cmd.wait()


if __name__ == "__main__":
    task_dir, run_dir = map(Path, sys.argv[1:])
    try:
        report = asyncio.run(_validate(task_dir, run_dir))
    except Exception as exc:
        report = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))
