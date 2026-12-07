"""Launch the fork's loopback-only namespace with host-side model proxies."""

import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from autoenvscaling.calibration.solver import PI_VERSION
from autoenvscaling.rewind.calibration.full_sweep import (
    NEUTRAL_PROMPT,
    config_path,
    digest,
    estimated_rollouts,
    task_roots,
)
from autoenvscaling.rewind.oracle.step_refactor import CLASSIFY_PROMPT, REFRACTOR_PROMPT
from autoenvscaling.sandbox.docker_backend import run_command
from autoenvscaling.sandbox.model_proxy import ModelProxy


@dataclass(frozen=True)
class PromptRecord:
    model: str
    system_prompt_sha256: str


class SolverProxy(ModelProxy):
    def __init__(self, *args, records: Path, **kwargs):
        self.records = records
        super().__init__(*args, **kwargs)

    async def _chat(self, request):
        payload = await request.json()
        if isinstance(payload, dict):
            system = [message for message in payload.get("messages", [])
                      if isinstance(message, dict) and message.get("role") == "system"]
            record = PromptRecord(payload.get("model", ""), digest(json.dumps(system)))
            with self.records.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(asdict(record)) + "\n")
        return await super()._chat(request)


def _configuration(args):
    missing = []
    if not args.tasks:
        missing.append("REWIND_HARBOR_TASKS or --tasks")
    names = ("AES_APPTAINER_TASK_BASES", "AES_PROPOSER_BASE_URL", "AES_SOLVER_BASE_URL")
    missing.extend(name for name in names if not os.environ.get(name))
    for role in ("proposer", "solver"):
        if not getattr(args, f"{role}_model"):
            missing.append(f"AES_{role.upper()}_MODEL")
    if missing:
        raise ValueError("missing week1 configuration: " + ", ".join(missing))
    bases = json.loads(os.environ["AES_APPTAINER_TASK_BASES"])
    if not isinstance(bases, dict) or not bases or not all(
        isinstance(path, str) and Path(path).is_absolute() and Path(path).is_file()
        and Path(path).suffix == ".sif" for path in bases.values()
    ):
        raise ValueError("AES_APPTAINER_TASK_BASES must map base names to existing absolute SIF paths")
    return bases


def _api_key(role):
    default = f"AES_{role}_API_KEY"
    name = os.environ.get(f"REWIND_{role}_API_KEY_ENV", default)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
        raise ValueError(f"expected an environment variable name for the {role} key")
    if name != default and not os.environ.get(name):
        raise ValueError(f"{name} is unset")
    return os.environ.get(name)


async def launch(args):
    if args.models:
        from copy import copy

        status = 0
        for model in dict.fromkeys(args.models):
            child = copy(args)
            child.models = None
            child.k0_only = True
            child.solver_model = model
            child.out = args.out / f"size-{digest(model)[:12]}"
            status |= await launch(child)
        return status
    bases = _configuration(args)
    roots = task_roots(args.tasks, args.max_tasks)
    if not roots:
        raise ValueError("no Harbor task directories found")
    k0, sweep, neutral = estimated_rollouts(args, len(roots))
    print(f"Estimated solver rollouts (upper bound, before retries): {k0 + sweep + neutral} "
          f"(k=0 {k0} + positive-k sweep {sweep} + A/B extra {neutral}; "
          f"concurrency {args.concurrency})", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    commit = await run_command(["git", "rev-parse", "HEAD"], timeout=10)
    if commit.returncode:
        raise RuntimeError("could not identify the REWIND checkout commit")
    settings = {key: value for key, value in vars(args).items() if key != "sockets"}
    settings.update({"task_bases": bases, "week1_toml": config_path().read_text(encoding="utf-8"),
                     "git_commit": commit.stdout.decode().strip(),
                     "proposer_prompt_sha256": digest(REFRACTOR_PROMPT + "\n" + CLASSIFY_PROMPT),
                     "pi_version": PI_VERSION,
                     "solver_prompt_addendum_sha256": digest(NEUTRAL_PROMPT)})
    metadata = args.out / "run_meta.json"
    snapshot = json.loads(json.dumps(settings, default=str))
    if metadata.exists():
        previous = json.loads(metadata.read_text(encoding="utf-8"))
        expandable = (previous.get("max_tasks") == 100 and args.max_tasks == 200
                      and {**previous, "max_tasks": 200} == snapshot)
        if previous != snapshot and not expandable:
            raise ValueError("run configuration changed; select a new --out directory")
    metadata.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    binary = os.environ.get("AES_APPTAINER_BIN") or shutil.which("apptainer")
    if not binary:
        raise ValueError("Apptainer is required for the week1 run")
    unit = f"rewind-week1-{uuid.uuid4().hex[:12]}"
    slice_name = f"{unit}.slice"
    max_runtime = 48 * 3600
    preexisting = await run_command([binary, "instance", "list", "--json"], timeout=15)
    if preexisting.returncode:
        raise RuntimeError("could not inspect Apptainer instances before week1")
    proxies = []
    socket_home = Path(os.environ.get("XDG_RUNTIME_DIR", Path.home()))
    with tempfile.TemporaryDirectory(prefix="rewind-", dir=socket_home) as tmp:
        try:
            socket_paths = []
            for role in ("SOLVER", "PROPOSER"):
                path = Path(tmp) / f"{role.lower()}.sock"
                model = getattr(args, f"{role.lower()}_model")
                options = {"model": model.removeprefix("openai/")}
                proxy_type = ModelProxy
                if role == "SOLVER":
                    proxy_type = SolverProxy
                    options["records"] = args.out / "solver_prompt_hashes.jsonl"
                proxy = proxy_type(os.environ[f"AES_{role}_BASE_URL"], _api_key(role), **options)
                proxies.append(proxy)
                await proxy.start(path)
                socket_paths.append(str(path))
            runtime = Path(tmp) / "runtime"
            runtime.mkdir()
            env = {key: os.environ[key] for key in (
                "PATH", "HOME", "PYTHONPATH", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS",
                "AES_APPTAINER_TASK_BASES", "AES_APPTAINER_BIN", "AES_SOLVER_REASONING",
            ) if key in os.environ}
            env.update({"APPTAINER_TMPDIR": "/tmp", "TMPDIR": "/tmp", "NO_PROXY": "127.0.0.1",
                        "REWIND_LOOPBACK_KEY": "loopback"})
            limited = await run_command([
                "systemctl", "--user", "set-property", "--runtime", slice_name,
                f"CPUQuota={400 * args.concurrency}%", f"MemoryMax={8 * args.concurrency}G",
                "TasksMax=1024",
            ], timeout=15)
            if limited.returncode:
                raise RuntimeError("could not apply limits to the week1 systemd slice")
            command = ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}",
                       f"--slice={slice_name}", f"--property=RuntimeMaxSec={max_runtime}",
                       "unshare", "-Urnm", "sh", "-ec",
                       ('mount --bind "$1" /tmp; mount --bind /tmp /var/tmp; '
                        'ip link set lo up; shift; exec "$@"'),
                       "sh", str(runtime), sys.executable, "-m",
                       "autoenvscaling.rewind.calibration.full_sweep", "--out", str(args.out),
                       "--max-tasks", str(args.max_tasks), "--sample-size", str(args.sample_size),
                       "--concurrency", str(args.concurrency), "--seed", str(args.seed),
                       "--solver-timeout", str(args.solver_timeout), "--gpu-hours-total",
                       str(args.gpu_hours_total), "--gpus", str(args.gpus),
                       "--neutral-ab" if args.neutral_ab else "--no-neutral-ab",
                       "--proposer-model", args.proposer_model,
                       "--solver-model", args.solver_model, "--sockets",
                       *socket_paths]
            # Argument defaults can come from host env; pass task paths to the isolated worker.
            command += ["--tasks", *(str(path.resolve()) for path in args.tasks)]
            if args.k0_only:
                command.append("--k0-only")
            result = await run_command(command, env=env, inherit_env=False, timeout=max_runtime + 30)
            (args.out / "worker.log").write_bytes(result.stdout + b"\n" + result.stderr)
            print(result.stdout.decode(errors="replace"), end="")
            if result.returncode:
                print(f"week1 worker exited with {result.returncode}; see {args.out / 'worker.log'}",
                      file=sys.stderr)
        finally:
            stopped = await run_command(["systemctl", "--user", "stop", slice_name], timeout=20)
            status = await run_command(["systemctl", "--user", "is-active", slice_name], timeout=10)
            for proxy in reversed(proxies):
                await proxy.close()
    remaining = await run_command([binary, "instance", "list", "--json"], timeout=15)
    cleanup = {"slice": slice_name, "slice_status": status.stdout.decode().strip(),
               "slice_stop_rc": stopped.returncode,
               "instances_match_before": remaining.returncode == 0
               and json.loads(preexisting.stdout) == json.loads(remaining.stdout)}
    (args.out / "cleanup.json").write_text(json.dumps(cleanup, indent=2), encoding="utf-8")
    clean = cleanup["slice_status"] in ("inactive", "unknown") and cleanup["instances_match_before"]
    return result.returncode or int(not clean)
