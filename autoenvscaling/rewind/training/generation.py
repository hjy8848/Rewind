"""Use the same proposer and shared admission pipeline for all REWIND conditions."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import shutil
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

from autoenvscaling.pipeline import (
    GenerationPipeline,
    build_workspace,
    proposer_reward,
    revision_feedback,
    should_revise,
)
from autoenvscaling.proposer import workspace as ws
from autoenvscaling.proposer.episode import EpisodeRunner, seal_script
from autoenvscaling.results import (
    CONTAMINATION,
    CalibrationReport,
    CheckResult,
    ValidationReport,
)
from autoenvscaling.rewards import PROPOSER_ADMITTED
from autoenvscaling.rewind.agents.prefix_pi import encode_script
from autoenvscaling.rewind.calibration.calibrator import AccountedRunner, calibrate
from autoenvscaling.rewind.oracle.step_parser import parse_steps
from autoenvscaling.rewind.oracle.validator import split_records_path, validate_task
from autoenvscaling.rewind.runner import BoundedRunner, split_scripts
from autoenvscaling.rewind.runtime import (
    append_jsonl,
    load_jsonl_rows,
    prepare_singularity_task,
)
from autoenvscaling.rewind.schemas import BudgetEvent, progress_score
from autoenvscaling.rewind.training import solver_tool_guard
from autoenvscaling.rewind.training.docker_task_service import (
    ENV_DOCKER_NETWORK,
    DockerTaskService,
    resolve_service_hosts,
)
from autoenvscaling.rewind.training.prompt_builder import (
    configure_solver,
    prompt_hash,
    shared_proposer_prompt,
)
from autoenvscaling.rewind.training.solver_tool_guard import (
    ENV_LOG_PATH,
    ENV_MAX_CALLS,
    ENV_MAX_N,
    USAGE_LOG,
    record_solver_tool_budget,
)
from autoenvscaling.sandbox.docker_backend import DockerBackend
from autoenvscaling.trajectories.export import write_jsonl_atomic
from autoenvscaling.trajectories.schema import ProposerTrajectory, SolverTrajectory
from autoenvscaling.validation.admission import validate
from autoenvscaling.validation.harbor_runner import AgentSpec

_SOLVER_TOOL_ENV = (
    "AES_SOLVER_BASE_URL",
    "AES_SOLVER_MODEL",
    "AES_SOLVER_API_KEY",
    "AES_SOLVER_REASONING",
)
_WEB_TOOL_ENV = ("SERPER_API_KEY",)


@dataclass(frozen=True)
class ProposerStreamlineConfig:
    """Shared proposer speed/cost controls applied identically to B1 and REWIND."""

    timeout_s: int = 2700
    max_revisions: int = 1
    max_turns: int | None = 40
    persist_state: bool = False
    disable_solver_tool: bool = True
    solver_tool_max_calls: int = 2
    solver_tool_max_n: int = 4
    disable_web_tools: bool = True
    summarize_rollouts: bool = True
    summary_tail_turns: int = 4
    summary_max_chars: int = 600
    allowed_base_images: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, object] | None) -> ProposerStreamlineConfig:
        if not data:
            return cls()
        images = data.get("allowed_base_images") or ()
        if isinstance(images, str):
            images = (images,)
        timeout_s = int(data.get("timeout_s", cls.timeout_s))
        max_revisions = int(data.get("max_revisions", cls.max_revisions))
        raw_turns = data.get("max_turns", cls.max_turns)
        max_turns = None if raw_turns is None else int(raw_turns)
        solver_tool_max_calls = int(data.get("solver_tool_max_calls", cls.solver_tool_max_calls))
        solver_tool_max_n = int(data.get("solver_tool_max_n", cls.solver_tool_max_n))
        tail_turns = int(data.get("summary_tail_turns", cls.summary_tail_turns))
        max_chars = int(data.get("summary_max_chars", cls.summary_max_chars))
        if timeout_s < 60:
            raise ValueError("proposer.timeout_s must be at least 60 seconds")
        if max_revisions < 0:
            raise ValueError("proposer.max_revisions must be nonnegative")
        if max_turns is not None and max_turns < 1:
            raise ValueError("proposer.max_turns must be positive or null")
        if solver_tool_max_calls < 1:
            raise ValueError("proposer.solver_tool_max_calls must be positive")
        if solver_tool_max_n < 1:
            raise ValueError("proposer.solver_tool_max_n must be positive")
        return cls(
            timeout_s=timeout_s,
            max_revisions=max_revisions,
            max_turns=max_turns,
            persist_state=bool(data.get("persist_state", cls.persist_state)),
            disable_solver_tool=bool(data.get("disable_solver_tool", cls.disable_solver_tool)),
            solver_tool_max_calls=solver_tool_max_calls,
            solver_tool_max_n=solver_tool_max_n,
            disable_web_tools=bool(data.get("disable_web_tools", cls.disable_web_tools)),
            summarize_rollouts=bool(data.get("summarize_rollouts", cls.summarize_rollouts)),
            summary_tail_turns=max(1, tail_turns),
            summary_max_chars=max(100, max_chars),
            allowed_base_images=tuple(str(item) for item in images),
        )


def filtered_proposer_env(
    host_env: Mapping[str, str] | None,
    cfg: ProposerStreamlineConfig,
) -> dict[str, str]:
    """Strip disabled in-sandbox tool credentials and configure guarded solver_model caps."""
    env = dict(os.environ if host_env is None else host_env)
    for name in (ENV_MAX_CALLS, ENV_MAX_N, ENV_LOG_PATH):
        env.pop(name, None)
    if cfg.disable_solver_tool:
        for name in _SOLVER_TOOL_ENV:
            env.pop(name, None)
    if cfg.disable_web_tools:
        for name in _WEB_TOOL_ENV:
            env.pop(name, None)
    return env


def _compact_turn(turn: Mapping[str, object], max_chars: int) -> dict[str, object]:
    content = str(turn.get("content") or "")
    if len(content) > max_chars:
        content = content[:max_chars] + "... [truncated]"
    compact: dict[str, object] = {"role": turn.get("role", "assistant"), "content": content}
    if turn.get("name"):
        compact["name"] = turn["name"]
    tool_calls = turn.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        compact["tool_calls"] = [
            {"name": call.get("name") or (call.get("function") or {}).get("name", "tool")}
            for call in tool_calls
            if isinstance(call, dict)
        ]
    return compact


def _rollout_summary(record, tail_turns, max_chars, max_verifier_chars=2000):
    turns = record.get("turns") or []
    verifier = str(record.get("verifier_output") or "")
    if len(verifier) > max_verifier_chars:
        verifier = "... [truncated]\n" + verifier[-max_verifier_chars:]
    return {
        **{key: record.get(key) for key in (
            "task_id", "trajectory_id", "model", "outcome", "reward", "tests_passed", "tests_total",
        )},
        "verifier_output": verifier,
        "total_turns": len(turns),
        "summarized": True,
        "last_turns": [_compact_turn(turn, max_chars) for turn in turns[-tail_turns:]],
    }


def summarize_workspace_rollouts(
    workspace_dir: Path,
    *,
    tail_turns: int = 4,
    max_chars: int = 600,
    max_verifier_chars: int = 2000,
) -> int:
    """Replace verbose solver trajectories in past_rollouts/ with compact failure summaries."""
    rollouts_root = Path(workspace_dir) / ws.PAST_ROLLOUTS
    count = 0
    for outcome_dir in (ws.FAILED, ws.SUCCESSFUL):
        folder = rollouts_root / outcome_dir
        if not folder.is_dir():
            continue
        for file_path in sorted(folder.rglob("*.json")):
            try:
                record = json.loads(file_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            summary = _rollout_summary(record, tail_turns, max_chars, max_verifier_chars)
            file_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            count += 1
    return count


def _segment_script(parent, assignment):
    k_b, k_star = assignment.extra["k_b"], assignment.extra["k_star"]
    return encode_script(parent.preamble, "".join(step.script for step in parent.steps[k_b:k_star]))


async def _check_not_copy(task, parent, assignment, runner, ledger):
    spec = AgentSpec(
        name="rewind-oracle-split",
        import_path="autoenvscaling.rewind.agents.oracle_split:OracleSplitAgent",
        kwargs={"mode": "prefix", "k": assignment.extra["k_b"] + 1,
                "prefix_b64": _segment_script(parent, assignment),
                "strict_anti_cheat_check": True, "allow_prefix_failure": True},
        timeout_sec=130,
    )
    counted = AccountedRunner(runner, ledger, phase="validate")
    result = await counted.run(task.path, spec, label="rewind-bottleneck-not-copy")
    name = "rewind_bottleneck_not_copy"
    outcome = result.outcomes[0] if result.outcomes else None
    if outcome is None or not outcome.scored or outcome.trial_dir is None or outcome.exception_type:
        return CheckResult(name, False, "Parent segment trial could not be scored", {
            "infra_error": True, "trial": outcome.to_dict() if outcome else None,
        })
    diagnostics = outcome.trial_dir / "rewind"
    if not any((diagnostics / marker).is_file() for marker in (
        "rewind-prefix-ok", "rewind-prefix-failed-cleanly",
    )):
        return CheckResult(name, False, "The parent segment failed the trial integrity checks",
                           {"trial": outcome.to_dict()})
    passed = outcome.reward < 1.0
    return CheckResult(name, passed, "Parent segment leaves work to do" if passed else
                       "Running the parent segment alone solves this task. Change the instance.",
                       {"reward": outcome.reward, "trial": outcome.to_dict()})


class NetworkedDockerBackend(DockerBackend):
    """DockerBackend subclass that attaches containers to an explicit bridge network."""

    def __init__(self, *, network: str, **kwargs):
        self.network = network
        super().__init__(**kwargs)

    def run_argv(self, spec, name):
        argv, client_env = super().run_argv(spec, name)
        return [argv[0], argv[1], "--network", self.network, *argv[2:]], client_env


class SharedEpisodeRunner(EpisodeRunner):
    def __init__(
        self,
        settings,
        *,
        proposer_cfg: ProposerStreamlineConfig | None = None,
        rewind_admission: bool = False,
        solver_endpoint=None,
        enable_docker_task_service: bool | None = None,
        bottleneck_materials=None,
        trial_slots: asyncio.Semaphore | None = None,
        **kwargs,
    ):
        self.proposer_cfg = proposer_cfg or ProposerStreamlineConfig()
        self.rewind_admission = rewind_admission
        self.solver_endpoint = solver_endpoint
        self.bottleneck_materials = bottleneck_materials
        self.trial_slots = trial_slots
        self._docker_task_service_url: str | None = None
        host_env = filtered_proposer_env(kwargs.get("host_env"), self.proposer_cfg)
        kwargs["host_env"] = host_env
        if kwargs.get("backend") is None and settings.sandbox.backend == "docker":
            network = (host_env.get(ENV_DOCKER_NETWORK) or "").strip()
            if network:
                kwargs["backend"] = NetworkedDockerBackend(network=network, host_env=host_env)
        self._enable_docker_task_service = (
            settings.sandbox.backend == "docker"
            if enable_docker_task_service is None
            else enable_docker_task_service
        )
        super().__init__(settings, **kwargs)

    def tool_env(self):
        env = super().tool_env()
        if self._docker_task_service_url:
            env["AES_APPTAINER_TASK_SERVICE"] = self._docker_task_service_url
        if not self.proposer_cfg.disable_solver_tool:
            env.update({
                ENV_MAX_CALLS: str(self.proposer_cfg.solver_tool_max_calls),
                ENV_MAX_N: str(self.proposer_cfg.solver_tool_max_n),
                ENV_LOG_PATH: self.layout.ws(ws.LOGS, "solver_model", USAGE_LOG),
            })
        return env

    async def run(self, assignment, **kwargs):
        if (
            self._enable_docker_task_service
            and not self.host_env.get("AES_APPTAINER_TASK_SERVICE")
            and kwargs.get("out_dir") is not None
        ):
            bind_host, advertise_host = resolve_service_hosts(self.host_env)
            solver = None
            if not self.proposer_cfg.disable_solver_tool and self.solver_endpoint is not None:
                solver = replace(self.solver_endpoint, public_network=True)
            service = DockerTaskService(
                Path(kwargs["out_dir"]) / "docker_task_service",
                self.settings,
                solver=solver,
                max_solve_calls=self.proposer_cfg.solver_tool_max_calls,
                max_solve_n=self.proposer_cfg.solver_tool_max_n,
                bind_host=bind_host,
                advertise_host=advertise_host,
                trial_slots=self.trial_slots,
            )
            async with service:
                self._docker_task_service_url = service.endpoint
                try:
                    return await super().run(assignment, **kwargs)
                finally:
                    self._docker_task_service_url = None
        return await super().run(assignment, **kwargs)

    async def _stage(self, sandbox, assignment, workspace_dir, feedback, previous_task_dir=None):
        await super()._stage(sandbox, assignment, workspace_dir, feedback, previous_task_dir)
        if assignment.direction == "bottleneck":
            await self._stage_bottleneck(sandbox, assignment)
        if not self.proposer_cfg.disable_solver_tool:
            # Use the current guard even when the proposer image predates REWIND.
            executable = self.layout.ws(ws.TOOLS, "solver_model")
            source = Path(solver_tool_guard.__file__).read_text(encoding="utf-8")
            await sandbox.write_file(executable, source.encode())
            await sandbox.write_file(self.tool_env()[ENV_LOG_PATH], b"")
            await self._control(sandbox, f"chmod a+x {shlex.quote(executable)}", "guard solver_model")

    async def _stage_bottleneck(self, sandbox, assignment):
        parent, groups = self.bottleneck_materials(assignment)
        stats = {key: value for key, value in assignment.extra.items() if key != "rendered_markdown"}
        k_b, k_star = stats["k_b"], stats["k_star"]
        stats.update(e_k_b=parent.baseline_score(k_b), e_k_star=parent.baseline_score(k_star))
        prefix = split_scripts(parent, k_b)[0] if k_b else encode_script(parent.preamble, "")
        fixed = self.layout.ws(ws.ASSIGNMENT)
        root = self.layout.ws(ws.ASSIGNMENT, "bottleneck")
        with TemporaryDirectory() as directory:
            materials = Path(directory)
            rollouts = materials / "rollouts"
            rollouts.mkdir()
            for name, encoded in (("prefix.sh", prefix), ("segment.sh", _segment_script(parent, assignment))):
                script = materials / name
                script.write_bytes(b"#!/usr/bin/env bash\n" + base64.b64decode(encoded))
                script.chmod(0o755)
            (materials / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
            for group_index, group in enumerate(groups):
                for attempt_index, attempt in enumerate(group):
                    summary = _rollout_summary(attempt, self.proposer_cfg.summary_tail_turns,
                                               self.proposer_cfg.summary_max_chars)
                    path = rollouts / f"g{group_index:02d}-r{attempt_index:02d}.json"
                    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            await self._control(sandbox, f"chmod u+w {shlex.quote(fixed)}", "unseal assignment directory")
            await sandbox.upload_dir(materials, root)
        await self._control(sandbox, seal_script(self.layout), "seal bottleneck materials")

    def prompt_options(self):
        return {"rewind_admission": self.rewind_admission, "rubric_review": False}

    async def _read_skills(self, sandbox):
        skills = dict(await super()._read_skills(sandbox))
        skills["create-task"] = shared_proposer_prompt(
            skills.get("create-task", ""),
            max_turns=self.proposer_cfg.max_turns,
            allowed_base_images=self.proposer_cfg.allowed_base_images,
        )
        if "auto_env_scaling" in skills:
            # The prebuilt proposer image can still contain the original host-review instructions.
            skills["auto_env_scaling"] = skills["auto_env_scaling"].replace(
                "- **Consistent**: the host reviews the task against the Terminal-Bench rubric (`harbor check`),\n"
                "  for example whether the tests match the instruction and whether they can be passed without\n"
                "  solving the task. Do not leak the answer in the instruction or the image.",
                "- **Consistent**: the tests match the instruction and require solving the task. Do not\n"
                "  leak the answer in the instruction or the image.",
            ).replace("checks reference/empty execution, not the full rubric.",
                      "checks reference/empty execution.")
        return list(skills.items())


class RewindGenerationPipeline(GenerationPipeline):
    """GenerationPipeline subclass that honors ``persist_state=False`` without touching upstream."""

    def __init__(self, *args, persist_state: bool = False, record_generated=None,
                 task_assignments=None, bottleneck=None, restore_exercises=None,
                 completed_step=None, online_calibration=False, **kwargs):
        self.persist_state = persist_state
        self.record_generated = record_generated
        self.task_assignments = {} if task_assignments is None else task_assignments
        self.bottleneck, self.restore_exercises = bottleneck, restore_exercises
        self.completed_step = completed_step
        self.online_calibration = online_calibration
        self.exercise_chains = {}
        super().__init__(*args, **kwargs)

    async def score(self, traj):
        validation = None
        path = Path(traj.task_dir) if traj.task_dir else None
        tracked = path is not None and self.bottleneck is not None
        if tracked:
            self.task_assignments[path] = traj.assignment
        try:
            validation, calibration = await super().score(traj)
            return validation, calibration
        finally:
            if tracked:
                self.task_assignments.pop(path)
            if self.record_generated is not None and path is not None:
                self.record_generated(traj, validation)

    async def run_round(self, assignments, **kwargs):
        result = await super().run_round(assignments, **kwargs)
        if self.online_calibration or self.exercise_chains:
            self.restore_exercises()
        if self.exercise_chains:
            # Upstream admission and pool.save() have committed the chosen digest owners.
            for (bottleneck_id, sample), chain in sorted(self.exercise_chains.items()):
                final = chain[-1]
                entry = self.pool.entries.get(final.task_digest)
                admitted = (final.reward == PROPOSER_ADMITTED and entry is not None
                            and entry.trajectory_id == final.trajectory_id)
                cost = sum(float(item.usage.get("cost_usd") or 0)
                           + item.usage.get("bottleneck_check_cost_usd", 0) for item in chain)
                self.bottleneck.on_exercise_result(bottleneck_id, final.task_digest, admitted,
                                                   sample=sample, api_cost_usd=cost,
                                                   step=self.completed_step() if self.completed_step else result.step)
            self.exercise_chains.clear()
        return result

    async def run_chain(self, assignment, *, sample, round_dir, workspace_dir, sink):
        kwargs = {"sample": sample, "round_dir": round_dir, "workspace_dir": workspace_dir, "sink": sink}
        if assignment.direction != "bottleneck":
            return await self._run_fresh_chain(assignment, **kwargs)

        bottleneck_id = assignment.extra["bottleneck_id"]
        checkpoint = self.out_dir / "bottleneck-episodes" / bottleneck_id / f"s{sample:03d}.jsonl"
        if checkpoint.exists():
            chain = [ProposerTrajectory.from_dict(row) for row in load_jsonl_rows(checkpoint)]
            for trajectory in chain:
                sink(trajectory)
        else:
            chain = await self._run_fresh_chain(assignment, **kwargs)
            write_jsonl_atomic(checkpoint, (json.loads(item.to_json()) for item in chain))
        self.exercise_chains[bottleneck_id, sample] = chain
        return chain

    async def _run_fresh_chain(self, assignment, *, sample, round_dir, workspace_dir, sink):
        if self.persist_state and not self.online_calibration:
            return await super().run_chain(
                assignment, sample=sample, round_dir=round_dir,
                workspace_dir=workspace_dir, sink=sink,
            )
        import time as _time

        chain: list[ProposerTrajectory] = []
        chain_dir = round_dir / "episodes" / assignment.assignment_id / f"s{sample:03d}"
        feedback: str | None = None
        previous_task_dir: Path | None = None
        for revision in range(self.max_revisions + 1):
            trajectory_id = f"{assignment.assignment_id}-s{sample:03d}-r{revision}"
            episode_dir = chain_dir / f"r{revision}"
            started = _time.monotonic()
            try:
                traj = await self.episode_fn(
                    assignment, harness=self.proposer.harness, model=self.proposer.model,
                    settings=self.settings, workspace_dir=workspace_dir, out_dir=episode_dir,
                    feedback=feedback, revision=revision, previous_task_dir=previous_task_dir)
            except Exception as exc:  # noqa: BLE001 - one broken episode must not stop the round
                traj = ProposerTrajectory(trajectory_id, assignment, self.proposer.model,
                                          self.proposer.harness, revision=revision,
                                          usage={"error": f"episode: {type(exc).__name__}: {exc}"})
                traj.wall_time_s = _time.monotonic() - started
                chain.append(traj)
                sink(traj)
                break
            traj.trajectory_id = traj.trajectory_id or trajectory_id
            traj.revision = revision
            if self.persist_state:
                ws.save_persistent(episode_dir, self.state_dir)
            try:
                validation, calibration = await self.score(traj)
            except Exception as exc:  # noqa: BLE001 - host checks hit infrastructure errors too
                traj.reward = None
                traj.usage = {**traj.usage, "error": f"admission: {type(exc).__name__}: {exc}"}
                chain.append(traj)
                sink(traj)
                break
            traj.validation = validation.to_dict()
            traj.calibration = calibration.to_dict() if calibration is not None else None
            admitted_pending = self.online_calibration and validation.passed
            traj.reward = None if validation.infra_error else proposer_reward(
                validation, True if admitted_pending else calibration,
            )
            chain.append(traj)
            sink(traj)
            if admitted_pending or not should_revise(validation, calibration, revision, self.settings):
                break
            feedback = revision_feedback(validation, calibration)
            if traj.task_dir and Path(traj.task_dir).is_dir():
                previous_task_dir = Path(traj.task_dir)
        return chain


def generation_factory(
    *,
    settings,
    bridge,
    runner,
    out,
    neutral,
    base_turns,
    held_out,
    concurrency,
    proposer_cfg: ProposerStreamlineConfig | None = None,
    bottleneck=None,
    policy_lock=None,
    background_generation=False,
):
    cfg = proposer_cfg or ProposerStreamlineConfig()
    online = getattr(bridge, "online_calibration", False)

    def factory(proposer, endpoint):
        endpoint = configure_solver(endpoint, neutral=neutral)
        staged = {}
        validation_locks: dict[str, asyncio.Lock] = {}
        trial_slots = runner.trial_slots if isinstance(runner, BoundedRunner) else None
        calibration_results = {}
        task_assignments = {}
        captured_exercises = {}
        generated_path = out / "generated_tasks.jsonl"

        def materials(assignment):
            return bridge.tasks[assignment.parent_task_id], bottleneck.probe_rollouts[
                assignment.parent_task_id, assignment.extra["k_b"]
            ]

        def record_generated(traj, validation):
            path = Path(traj.task_dir)
            _, parsed = staged.pop(path, (None, None))
            result = calibration_results.pop(path, None)
            bottleneck_id = traj.assignment.extra.get("bottleneck_id")
            source = path / "solution" / "solve.sh"
            oracle_steps = parsed.n_steps if parsed is not None else None
            if oracle_steps is None and source.is_file():
                try:
                    _, steps = parse_steps(source.read_text(encoding="utf-8"))
                    oracle_steps = len(steps)
                except (OSError, UnicodeError):
                    pass
            costs = {
                "propose": float(traj.usage.get("cost_usd") or 0),
                "validate": 0.0,
                "calibrate": result.api_cost_usd if result else 0,
            }
            pending = online and parsed is not None and validation is not None and validation.passed
            if pending:
                append_jsonl(generated_path, {
                    "entry_id": traj.task_digest, "task": parsed.model_dump(),
                    "online_pending": True, "trajectory_id": traj.trajectory_id,
                    "depth": int(bottleneck_id is not None), "parent_bottleneck_id": bottleneck_id,
                }, fsync=True)
            if bottleneck_id is not None:
                traj.usage["bottleneck_check_cost_usd"] = costs["calibrate"]
                if result is not None and result.admitted:
                    append_jsonl(generated_path, {
                        "entry_id": traj.task_digest, "task": parsed.model_dump(),
                        "calibration": result.model_dump(), "trajectory_id": traj.trajectory_id,
                        "depth": 1, "parent_bottleneck_id": bottleneck_id,
                        "first_group": [asdict(trial) for trial in captured_exercises.pop(path)],
                    }, fsync=True)
            append_jsonl(out / "generated_task_audit.jsonl", {
                "trajectory_id": traj.trajectory_id, "task_id": path.name,
                "task_digest": traj.task_digest, "task_dir": str(path),
                "condition": bridge.condition,
                "bottleneck_id": bottleneck_id,
                "validation_passed": validation.passed if validation else None,
                "admitted": result.admitted if result else True if pending else None,
                "online_pending": pending,
                "would_b1_admit": result.would_b1_admit if result else None,
                "k_star": result.k_star if result else 0 if pending else None,
                "oracle_steps": oracle_steps, "api_cost_usd": sum(costs.values()),
                "api_cost_breakdown_usd": costs,
            }, fsync=True)

        async def episode(assignment, **kwargs):
            tool_log = Path(kwargs["out_dir"]) / ws.LOGS / "solver_model" / USAGE_LOG
            host_env = dict(os.environ)
            if not cfg.disable_solver_tool:
                host_env.update(AES_SOLVER_BASE_URL=endpoint.base_url, AES_SOLVER_MODEL=endpoint.model)
                host_env["AES_SOLVER_API_KEY"] = os.environ.get(endpoint.api_key_env, "")
            with bridge.ledger.measure("propose"):
                trajectory = await SharedEpisodeRunner(
                    kwargs.pop("settings"), proposer_cfg=cfg, rewind_admission=bridge.mode == "rewind",
                    solver_endpoint=endpoint, host_env=host_env,
                    bottleneck_materials=materials, trial_slots=trial_slots,
                ).run(assignment, **kwargs)
            usage = trajectory.usage
            if trajectory.turns:
                usage["proposer_prompt_sha256"] = prompt_hash(trajectory.turns[0].content)
            bridge.ledger.record(BudgetEvent(
                timestamp=time(), exp_name=bridge.ledger.exp_name, phase="propose", rollouts=1,
                api_prompt_tokens=usage.get("prompt_tokens") or usage.get("input_tokens") or 0,
                api_completion_tokens=usage.get("completion_tokens") or usage.get("output_tokens") or 0,
                api_cost_usd=float(usage.get("cost_usd") or 0),
            ))
            if not cfg.disable_solver_tool:
                metadata = json.loads((Path(kwargs["out_dir"]) / "episode.json").read_text())
                if not tool_log.is_file() or any(
                    e.startswith(f"download {ws.LOGS}:") for e in metadata["collection_errors"]
                ):
                    raise RuntimeError("solver_model usage log was not recovered from the sandbox")
                usage["solver_tool"] = record_solver_tool_budget(
                    tool_log, bridge.ledger, covered_by_episode=True,
                )
            return trajectory

        def workspace_builder(workspace_dir, pool, assignments, include_solver_rollouts, state_dir=None):
            effective_state_dir = state_dir if cfg.persist_state else None
            built = build_workspace(
                workspace_dir, pool, assignments, include_solver_rollouts, effective_state_dir,
            )
            for assignment in assignments:
                if assignment.direction == "bottleneck":
                    key = assignment.parent_task_id
                    parent = pool.task(pool.entries[key])
                    # Include the full build context, even files omitted from the regular examples.
                    destination = built / ws.PAST_ENVIRONMENTS / ws.safe_name(key) / "environment"
                    shutil.copytree(parent.path / "environment", destination,
                                    dirs_exist_ok=True, symlinks=True)
            if cfg.summarize_rollouts and include_solver_rollouts:
                summarize_workspace_rollouts(
                    built,
                    tail_turns=cfg.summary_tail_turns,
                    max_chars=cfg.summary_max_chars,
                )
            return built

        async def shared_validation(original, settings):
            if original.task_id in held_out:
                return ValidationReport(original.task_id, [
                    CheckResult("rewind_heldout", False, "Task ID belongs to the frozen evaluation set")
                ])
            key = original.digest()
            work = out / "generated-validation" / key
            work.mkdir(parents=True, exist_ok=True)
            async with validation_locks.setdefault(key, asyncio.Lock()):
                return await validate_submission(original, settings, key, work)

        async def validate_submission(original, settings, key, work):
            task = original
            if settings.sandbox.harbor_env == "singularity":
                bases = json.loads(os.environ["AES_APPTAINER_TASK_BASES"])
                task = await prepare_singularity_task(
                    original.path, work, original.task_id, bases, bridge.ledger,
                )
            parsed = await validate_task(task, settings, runner, ledger=bridge.ledger,
                                         records=work / "validation.jsonl", concurrency=concurrency,
                                         lazy_splits=not (online and bridge.mode == "rewind"))
            if parsed is None:
                return ValidationReport(original.task_id, [
                    CheckResult("rewind_shared_validation", False, "Oracle admission or stability failed")
                ])
            with bridge.ledger.measure("validate"):
                report = await validate(task, settings, checks=(CONTAMINATION,))
            assignment = task_assignments.get(original.path)
            if report.passed and assignment is not None and assignment.direction == "bottleneck":
                if key == assignment.parent_task_id:
                    report.checks.append(CheckResult("rewind_bottleneck_not_copy", False,
                                                     "The submitted task is identical to its parent"))
                else:
                    report.checks.append(await _check_not_copy(
                        task, bridge.tasks[assignment.parent_task_id], assignment, runner, bridge.ledger,
                    ))
            staged[original.path] = task, parsed
            return report

        async def admission(original, solver, settings):
            if online:
                return None
            key = original.digest()
            task, parsed = staged[original.path]
            captured = []
            async with policy_lock if policy_lock is not None else nullcontext():
                result = await calibrate(
                    task, parsed, endpoint, settings, mode=bridge.mode,
                    runner=runner, ledger=bridge.ledger, strict=True,
                    offline=settings.sandbox.harbor_env == "singularity",
                    base_max_turns=base_turns,
                    split_records=split_records_path(task, settings) if bridge.mode == "rewind" else None,
                    captured_trajectories=captured,
                    policy_version=bridge.policy_version(),
                )
            calibration_results[original.path] = result
            if result.admitted:
                assignment = task_assignments.get(original.path)
                if assignment is not None and assignment.direction == "bottleneck":
                    captured_exercises[original.path] = captured
                else:
                    bridge.add_task(key, parsed, result, execution_path=task.path, initial_group=captured)
                    append_jsonl(generated_path, {
                        "entry_id": key, "task": parsed.model_dump(), "calibration": result.model_dump(),
                        "first_group": [asdict(trial) for trial in captured],
                    }, fsync=True)
            ratings = next((probe.rewards for probe in result.probes if probe.k == result.k_star),
                           result.probes[0].rewards)
            if bridge.mode == "rewind" and result.admitted and result.k_star:
                baseline = parsed.baseline_score(result.k_star)
                ratings = [progress_score(r, baseline) for r in ratings]
            rules = settings.calibration
            if not result.admitted and CalibrationReport(original.task_id, ratings, rules.band_low,
                                                         rules.band_high, rules.min_reward_std).passed:
                raise RuntimeError("admission result does not match calibration rewards")
            return CalibrationReport(original.task_id, ratings, rules.band_low, rules.band_high,
                                     rules.min_reward_std)

        return RewindGenerationPipeline(
            settings, proposer=proposer, solver=endpoint, out_dir=out / "rounds",
            pool=bridge.pool, episode_fn=episode, validate_fn=shared_validation,
            calibrate_fn=admission, workspace_fn=workspace_builder,
            persist_state=cfg.persist_state, record_generated=record_generated,
            task_assignments=task_assignments, bottleneck=bottleneck,
            restore_exercises=lambda: restore_generated(generated_path, bridge, exercises_only=not online),
            completed_step=bridge.policy_version if background_generation else None,
            online_calibration=online,
            max_concurrent_chains=concurrency,
        )

    return factory


def restore_generated(path: Path, bridge, *, exercises_only=False):
    from autoenvscaling.rewind.schemas import CalibrationResult, ParsedTask

    for row in load_jsonl_rows(path, allow_truncated_tail=True):
        parent = row.get("parent_bottleneck_id")
        if exercises_only and parent is None:
            continue
        pending = row.get("online_pending", False)
        if parent is not None or pending:
            entry = bridge.pool.entries.get(row["entry_id"])
            if (entry is None or entry.trajectory_id != row["trajectory_id"]
                    or entry.task_id in bridge.tasks):
                continue
        parsed = ParsedTask.model_validate(row["task"])
        if pending:
            bridge.add_task(row["entry_id"], parsed, execution_path=Path(parsed.task_dir),
                            depth=row.get("depth", 0), parent_bottleneck_id=parent)
            continue
        result = CalibrationResult.model_validate(row["calibration"])
        group = row.get("first_group", []) if result.policy_version == bridge.policy_version() else []
        bridge.add_task(row["entry_id"], parsed,
                        result, execution_path=Path(parsed.task_dir),
                        initial_group=[SolverTrajectory.from_dict(trial) for trial in group],
                        depth=row.get("depth", 0), parent_bottleneck_id=parent)
