"""Restartable week-one sweep in the offline Harbor worker namespace."""

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import sys
import tomllib
from copy import copy
from dataclasses import asdict, replace
from pathlib import Path
from random import Random
from statistics import fmean, pstdev

from autoenvscaling.calibration import band
from autoenvscaling.calibration.solver import PI_VERSION, SolverEndpoint, run_solver
from autoenvscaling.config import Settings
from autoenvscaling.rewind.calibration.calibrator import AccountedRunner, draw_scored
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.oracle.step_parser import parse_task
from autoenvscaling.rewind.oracle.step_refactor import (
    CLASSIFY_PROMPT,
    REFRACTOR_PROMPT,
    TaskAnnotationClient,
)
from autoenvscaling.rewind.oracle.validator import validate_task
from autoenvscaling.rewind.reporting.stopgo_report import write_reports
from autoenvscaling.rewind.runner import (
    DOCKER_ENVIRONMENT,
    BoundedRunner,
    RewindRunner,
    offline_harbor,
    split_scripts,
)
from autoenvscaling.rewind.runtime import (
    append_jsonl,
    load_jsonl_rows,
    prepare_singularity_task,
    require_loopback_network,
)
from autoenvscaling.rewind.schemas import ParsedTask
from autoenvscaling.rewind.training.prompt_builder import NEUTRAL_PROMPT
from autoenvscaling.sandbox.docker_backend import run_command
from autoenvscaling.sandbox.model_proxy import LOOPBACK_RELAY
from autoenvscaling.tasks import HarborTask
from autoenvscaling.trajectories.export import write_jsonl_atomic
from autoenvscaling.validation.harbor_runner import HarborRunner

NEUTRAL_SAMPLE_SIZE = 15
MAX_POSITIVE_STARTS = 9  # The parser permits at most ten steps and leaves a nonempty suffix.


def task_roots(paths: list[Path], limit: int) -> list[Path]:
    return sorted({item.parent.resolve() for path in paths for item in (
        [path / "task.toml"] if (path / "task.toml").is_file() else path.glob("*/task.toml")
    )})[:limit]


def estimated_rollouts(args, task_count: int) -> tuple[int, int, int]:
    scan_tasks = 0 if args.k0_only else min(task_count, args.sample_size)
    ab_tasks = min(scan_tasks, NEUTRAL_SAMPLE_SIZE) if args.neutral_ab else 0
    return (task_count * args.k0_rollouts,
            scan_tasks * MAX_POSITIVE_STARTS * args.positive_k_rollouts,
            ab_tasks * args.positive_k_rollouts)


def select_neutral_pairs(scanned, *, seed: int, band_low: float):
    eligible = []
    for item in scanned:
        baseline = next((p for p in item[3]["positive"] if p["mean"] >= band_low), None)
        if baseline is not None:
            eligible.append((item, baseline))
    return Random(seed).sample(eligible, min(NEUTRAL_SAMPLE_SIZE, len(eligible)))


class SweepJournal:
    def __init__(self, path: Path):
        self.path = path
        self.rows = {}
        self._write_lock = asyncio.Lock()
        for row in load_jsonl_rows(path, allow_truncated_tail=True):
            self.rows[row["id"]] = row["value"]

    def write(self, key, value):
        append_jsonl(self.path, {"id": key, "value": value}, fsync=True)
        self.rows[key] = value

    async def write_task(self, task_key, key, value):
        del task_key
        async with self._write_lock:
            self.write(key, value)


def _prepare_worker_environment(out: Path) -> dict[str, str]:
    bases = json.loads(os.environ["AES_APPTAINER_TASK_BASES"])
    runtime = os.environ.get("AES_APPTAINER_BIN") or shutil.which("apptainer")
    if not runtime or os.geteuid() != 0 or Path("/proc/self/uid_map").read_text().split()[:2] in (
        [], ["0", "0"],
    ):
        raise RuntimeError("week1 requires an isolated Apptainer worker")
    try:
        require_loopback_network("week1 worker must have a loopback-only network")
    except ValueError as error:
        raise RuntimeError(str(error)) from None
    os.environ["AES_APPTAINER_BIN"] = runtime
    tool_dir = out / "bin"
    tool_dir.mkdir(exist_ok=True)
    wrapper = tool_dir / "singularity"
    wrapper.write_text('''#!/bin/bash
args=()
for arg in "$@"; do
    if [[ "$arg" != --fakeroot ]]; then args+=("$arg"); fi
done
exec "$AES_APPTAINER_BIN" "${args[@]}"
''', encoding="utf-8")
    wrapper.chmod(0o700)
    os.environ["PATH"] = f"{tool_dir}{os.pathsep}{os.environ['PATH']}"
    return bases


def _api_key_env(role: str) -> str:
    default = f"AES_{role}_API_KEY"
    name = os.environ.get(f"REWIND_{role}_API_KEY_ENV", default)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
        raise ValueError(f"expected an environment variable name for the {role} key")
    if name != default and not os.environ.get(name):
        raise ValueError(f"{name} is unset")
    return name


def _validate_docker_configuration(args) -> None:
    missing = []
    if not args.tasks:
        missing.append("REWIND_HARBOR_TASKS or --tasks")
    for name in ("AES_PROPOSER_BASE_URL", "AES_SOLVER_BASE_URL"):
        if not os.environ.get(name):
            missing.append(name)
    for role in ("proposer", "solver"):
        if not getattr(args, f"{role}_model"):
            missing.append(f"AES_{role.upper()}_MODEL")
    if missing:
        raise ValueError("missing week1 configuration: " + ", ".join(missing))


async def _write_docker_metadata(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    commit = await run_command(["git", "rev-parse", "HEAD"], timeout=10)
    if commit.returncode:
        raise RuntimeError("could not identify the REWIND checkout commit")
    settings = {key: value for key, value in vars(args).items() if key != "sockets"}
    settings.update({
        "backend": "docker",
        "week1_toml": config_path().read_text(encoding="utf-8"),
        "git_commit": commit.stdout.decode().strip(),
        "proposer_prompt_sha256": digest(REFRACTOR_PROMPT + "\n" + CLASSIFY_PROMPT),
        "pi_version": PI_VERSION,
        "solver_prompt_addendum_sha256": digest(NEUTRAL_PROMPT),
    })
    metadata = args.out / "run_meta.json"
    snapshot = json.loads(json.dumps(settings, default=str))
    if metadata.exists():
        previous = json.loads(metadata.read_text(encoding="utf-8"))
        expandable = (previous.get("max_tasks") == 100 and args.max_tasks == 200
                      and {**previous, "max_tasks": 200} == snapshot)
        if previous != snapshot and not expandable:
            raise ValueError("run configuration changed; select a new --out directory")
    metadata.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")


async def run_docker(args) -> int:
    if args.models:
        status = 0
        for model in dict.fromkeys(args.models):
            child = copy(args)
            child.models = None
            child.k0_only = True
            child.solver_model = model
            child.out = args.out / f"size-{digest(model)[:12]}"
            status |= await run_docker(child)
        return status
    _validate_docker_configuration(args)
    roots = task_roots(args.tasks, args.max_tasks)
    if not roots:
        raise ValueError("no Harbor task directories found")
    k0, positive, neutral = estimated_rollouts(args, len(roots))
    print(f"Estimated solver rollouts (upper bound, before retries): {k0 + positive + neutral} "
          f"(k=0 {k0} + positive-k sweep {positive} + A/B extra {neutral}; "
          f"concurrency {args.concurrency}, backend docker)", flush=True)
    await _write_docker_metadata(args)
    return await sweep(args, backend="docker")


async def sweep(args, solver_port: int | None = None, proposer_port: int | None = None, *,
                backend: str = "apptainer") -> int:
    offline = backend != "docker"
    harbor_env = "singularity" if offline else "docker"
    settings = Settings(work_dir=args.out)
    settings.sandbox.backend = backend
    settings.sandbox.harbor_env = harbor_env
    bases = _prepare_worker_environment(args.out) if offline else None
    journal = SweepJournal(args.out / "sweep.jsonl")
    errors = SweepJournal(args.out / "errors.jsonl")
    ledger = BudgetLedger(args.out / "budget_ledger.jsonl", args.out.name,
                          gpu_hours_total=args.gpu_hours_total, gpus=args.gpus)
    if offline:
        if solver_port is None or proposer_port is None:
            raise RuntimeError("apptainer sweep requires loopback model proxy ports")
        base_runner = offline_harbor(args.out / "jobs", args.concurrency)
        solver = SolverEndpoint(base_url=f"http://127.0.0.1:{solver_port}/v1",
                                api_key_env="REWIND_LOOPBACK_KEY", model=args.solver_model,
                                install_hosts=(), timeout_sec=args.solver_timeout)
        annotator = TaskAnnotationClient(f"http://127.0.0.1:{proposer_port}/v1",
                                         args.proposer_model.removeprefix("openai/"), None, ledger)
    else:
        base_runner = HarborRunner(args.out / "jobs", env_type="docker",
                                   max_concurrent=args.concurrency,
                                   environment_import_path=DOCKER_ENVIRONMENT)
        solver_key_env = _api_key_env("SOLVER")
        proposer_key = os.environ.get(_api_key_env("PROPOSER"))
        solver = SolverEndpoint(
            base_url=os.environ["AES_SOLVER_BASE_URL"],
            api_key_env=solver_key_env,
            model=args.solver_model,
            timeout_sec=args.solver_timeout,
            public_network=os.environ.get("AES_SOLVER_NETWORK") == "public",
        )
        annotator = TaskAnnotationClient(
            os.environ["AES_PROPOSER_BASE_URL"],
            args.proposer_model.removeprefix("openai/"),
            proposer_key,
            ledger,
        )
    runner = BoundedRunner(base_runner, args.concurrency)
    roots = task_roots(args.tasks, args.max_tasks)
    if not roots:
        raise ValueError("no Harbor task directories found")
    output_rows, valid = [], []
    task_gate = asyncio.Semaphore(args.concurrency)

    async def bounded(operation, *items):
        async with task_gate:
            return await operation(*items)

    async def point(key, task, parsed, k, n, neutral=False):
        if key not in journal.rows:
            prefix = split_scripts(parsed, k)[0] if k else ""
            endpoint = solver
            if neutral:
                endpoint = replace(solver, agent_kwargs={**solver.agent_kwargs,
                                                         "neutral_prompt": NEUTRAL_PROMPT})
            wrapped = RewindRunner(AccountedRunner(runner, ledger), offline=offline,
                                   prefix_b64=prefix, strict=True)

            async def draw(count):
                return await run_solver(task, endpoint, n=count, harbor_env=harbor_env,
                                        runner=wrapped)

            trajectories = await draw_scored(draw, n)
            rewards = [trial.reward for trial in trajectories if trial.reward is not None]
            if len(rewards) != n:
                raise band.SolverUnavailableError(f"{key}: received {len(rewards)} of {n} scores")
            await journal.write_task(key.split("/", 1)[0], key, {
                "k": k, "mean": fmean(rewards), "std": pstdev(rewards), "task_id": parsed.task_id,
                "rewards": rewards, "trials": [asdict(t) for t in trajectories],
            })
        return journal.rows[key]

    async def assess(root):
        source = HarborTask(root)
        key = f"{root.name}-{source.digest()[:16]}"
        work = args.out / "tasks" / key
        try:
            if any(p.is_symlink() for p in root.rglob("*")):
                raise ValueError("Harbor seed directories must contain no symbolic links")
            if offline:
                task = await prepare_singularity_task(root, work, root.name, bases, ledger)
            else:
                staged_path = work / root.name
                if not (work / "prepared").is_file():
                    work.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(root, staged_path, dirs_exist_ok=True)
                    (work / "prepared").touch()
                task = HarborTask(staged_path)
            task_path = task.path
            marker = f"{key}/validated"
            script = root.joinpath("solution/solve.sh").read_text(encoding="utf-8")
            if marker not in journal.rows:
                solve = task_path / "solution" / "solve.sh"
                if not parse_task(source).steps:
                    annotation_key = f"{key}/annotation"
                    if annotation_key not in journal.rows:
                        await journal.write_task(key, annotation_key, await annotator.annotate(script))
                    annotated = journal.rows[annotation_key]
                    if annotated:
                        solve.write_text(annotated, encoding="utf-8")
                parsed = await validate_task(task, settings, runner, ledger=ledger,
                                             records=work / "validation.jsonl", concurrency=args.concurrency,
                                             lazy_splits=False)
                if journal.rows.get(f"{key}/annotation") and (not parsed or not parsed.sliceable):
                    solve.write_text(script, encoding="utf-8")
                    parsed = await validate_task(task, settings, runner, ledger=ledger,
                                                 records=work / "original-validation.jsonl",
                                                 concurrency=args.concurrency, lazy_splits=False)
                await journal.write_task(key, marker, parsed.model_dump() if parsed else None)
            if journal.rows[marker] is None:
                return {"task_id": root.name, "status": "rejected"}, None
            parsed = ParsedTask.model_validate(journal.rows[marker])
            classification = f"{key}/category"
            if classification not in journal.rows:
                await journal.write_task(key, classification, await annotator.classify(task.instruction, script))
            base = await point(f"{key}/{args.solver_model}/0", task, parsed, 0, args.k0_rollouts)
            row = {"task_id": root.name, "n_steps": parsed.n_steps, "startable_k": parsed.startable_k,
                   "task_category": journal.rows[classification], "p0": base["mean"],
                   "positive": [], "neutral": []}
            print(f"{root.name}: startable_k={parsed.startable_k} p0={base['mean']:.3f}", flush=True)
            return row, (key, task, parsed, row) if parsed.sliceable else None
        except Exception as exc:  # noqa: BLE001 - one failed task must not stop the sweep
            await errors.write_task(key, key, {"error": f"{type(exc).__name__}: {exc}"})
            return None, None

    for row, candidate in await asyncio.gather(*(bounded(assess, root) for root in roots)):
        if row is not None:
            output_rows.append(row)
        if candidate is not None:
            valid.append(candidate)

    rules = settings.calibration
    # Persist the first gate before making any positive-k solver calls.
    write_reports(args.out, output_rows, seed=args.seed, rules=rules)
    candidates = [] if args.k0_only else [item for item in valid if item[3]["p0"] < rules.band_low]
    scanned = Random(args.seed).sample(candidates, min(args.sample_size, len(candidates)))
    async def scan(key, task, parsed, row):
        try:
            for k in parsed.startable_k[1:]:
                row["positive"].append(await point(f"{key}/{args.solver_model}/{k}", task, parsed, k,
                                                   args.positive_k_rollouts))
        except Exception as exc:  # noqa: BLE001 - preserve the rest of the sampled cohort
            await errors.write_task(key, f"{key}/positive", {"error": f"{type(exc).__name__}: {exc}"})
            row["positive"] = []
            return False
        return True

    scan_failed = not all(await asyncio.gather(*(bounded(scan, *item) for item in scanned)))
    if args.neutral_ab:
        pairs = select_neutral_pairs(scanned, seed=args.seed, band_low=rules.band_low)

        async def compare(item, baseline):
            key, task, parsed, row = item
            k = baseline["k"]
            try:
                row["neutral"] = [await point(f"{key}/{args.solver_model}/{k}/neutral", task,
                                             parsed, k, args.positive_k_rollouts, neutral=True)]
            except Exception as exc:  # noqa: BLE001 - retain the other A/B observations
                await errors.write_task(key, f"{key}/neutral", {"error": f"{type(exc).__name__}: {exc}"})
                return False
            return True

        scan_failed |= not all(await asyncio.gather(*(bounded(compare, *pair) for pair in pairs)))
    write_reports(args.out, output_rows, seed=args.seed, rules=rules)
    write_jsonl_atomic(args.out / "figure_inputs.jsonl", (
        {"model": args.solver_model, "task_id": row["task_id"], "p0": row["p0"],
         "task_category": row["task_category"], "positive": [
             {"k": point["k"], "mean": point["mean"]} for point in row["positive"]
         ]} for row in output_rows if "p0" in row
    ))
    return int(scan_failed or sum("p0" in row for row in output_rows) != len(roots))


async def worker(args):
    relays = []
    try:
        ports = []
        for socket in args.sockets:
            relay = await asyncio.create_subprocess_exec(sys.executable, "-c", LOOPBACK_RELAY,
                                                         socket, stdout=asyncio.subprocess.PIPE)
            relays.append(relay)
            ports.append(int(await asyncio.wait_for(relay.stdout.readline(), 8)))
        return await sweep(args, *ports)
    finally:
        for relay in relays:
            if relay.returncode is None:
                relay.terminate()
            await relay.wait()


def config_path():
    return Path(__file__).resolve().parents[3] / "cmd" / "rewind" / "week1_stopgo.toml"


def parse_args():
    configs = tomllib.loads(config_path().read_text(encoding="utf-8"))["full_sweep"]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=config_path().with_name("base.toml"))
    cli.add_argument("--gpus", type=int, help=argparse.SUPPRESS)
    cli.add_argument("--tasks", type=Path, nargs="+",
                     default=[Path(p) for p in os.environ.get("REWIND_HARBOR_TASKS", "").split(
                         os.pathsep) if p])
    cli.add_argument("--out", type=Path, default=Path("runs/rewind-week1"))
    cli.add_argument("--max-tasks", type=int, default=configs["max_tasks"])
    cli.add_argument("--k0-rollouts", type=int, default=configs["k0_rollouts"], choices=[8])
    cli.add_argument("--positive-k-rollouts", type=int, default=configs["positive_k_rollouts"],
                     choices=[8])
    cli.add_argument("--sample-size", type=int, choices=range(30, 51), default=40)
    cli.add_argument("--concurrency", type=int, default=configs["concurrency"])
    cli.add_argument("--solver-timeout", type=int, default=1800)
    cli.add_argument("--gpu-hours-total", type=float, default=0)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--neutral-ab", action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument("--backend", choices=["apptainer", "docker"], default="apptainer",
                     help="sandbox backend for week1 sweep (default: apptainer)")
    cli.add_argument("--proposer-model", default=os.environ.get("AES_PROPOSER_MODEL"))
    cli.add_argument("--solver-model", default=os.environ.get("AES_SOLVER_MODEL"))
    cli.add_argument("--models", nargs="+", help="run the same cohort at k=0 for each model ID")
    cli.add_argument("--k0-only", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--sockets", nargs=2, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.gpus is None:
        args.gpus = tomllib.loads(args.base.read_text(encoding="utf-8"))["gpus"]
    args.out = args.out.resolve()
    if args.max_tasks < 1 or args.concurrency < 1 or args.solver_timeout < 1 or args.gpus < 0:
        cli.error("max-tasks, concurrency and solver-timeout must be positive")
    return args


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


if __name__ == "__main__":
    args = parse_args()
    if args.sockets:
        raise SystemExit(asyncio.run(worker(args)))
    if args.backend == "docker":
        try:
            raise SystemExit(asyncio.run(run_docker(args)))
        except ValueError as error:
            raise SystemExit(str(error)) from None
    from autoenvscaling.rewind.calibration.week1_launcher import launch
    try:
        raise SystemExit(asyncio.run(launch(args)))
    except ValueError as error:
        raise SystemExit(str(error)) from None
