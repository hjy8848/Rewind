"""Use the same proposer and shared admission pipeline for all REWIND conditions."""

from __future__ import annotations

import json
import os
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from time import time

from autoenvscaling.pipeline import (
    GenerationPipeline,
    build_workspace,
    proposer_reward,
    reviewer_spec,
    revision_feedback,
    should_revise,
)
from autoenvscaling.proposer import workspace as ws
from autoenvscaling.proposer.episode import EpisodeRunner
from autoenvscaling.results import (
    CONTAMINATION,
    RUBRIC,
    CalibrationReport,
    CheckResult,
    ValidationReport,
)
from autoenvscaling.rewind.calibration.calibrator import calibrate
from autoenvscaling.rewind.oracle.step_parser import parse_steps
from autoenvscaling.rewind.oracle.validator import split_records_path, validate_task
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
from autoenvscaling.trajectories.schema import ProposerTrajectory
from autoenvscaling.validation.admission import validate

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
            turns = record.get("turns") or []
            verifier = str(record.get("verifier_output") or "")
            if len(verifier) > max_verifier_chars:
                verifier = "... [truncated]\n" + verifier[-max_verifier_chars:]
            summary = {
                "task_id": record.get("task_id"),
                "trajectory_id": record.get("trajectory_id"),
                "model": record.get("model"),
                "outcome": record.get("outcome"),
                "reward": record.get("reward"),
                "tests_passed": record.get("tests_passed"),
                "tests_total": record.get("tests_total"),
                "verifier_output": verifier,
                "total_turns": len(turns),
                "summarized": True,
                "last_turns": [_compact_turn(t, max_chars) for t in turns[-tail_turns:]],
            }
            file_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            count += 1
    return count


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
        **kwargs,
    ):
        self.proposer_cfg = proposer_cfg or ProposerStreamlineConfig()
        self.rewind_admission = rewind_admission
        self.solver_endpoint = solver_endpoint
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
            )
            async with service:
                self._docker_task_service_url = service.endpoint
                try:
                    return await super().run(assignment, **kwargs)
                finally:
                    self._docker_task_service_url = None
        return await super().run(assignment, **kwargs)

    async def _stage(self, sandbox, *args, **kwargs):
        await super()._stage(sandbox, *args, **kwargs)
        if not self.proposer_cfg.disable_solver_tool:
            # Use the current guard even when the proposer image predates REWIND.
            executable = self.layout.ws(ws.TOOLS, "solver_model")
            source = Path(solver_tool_guard.__file__).read_text(encoding="utf-8")
            await sandbox.write_file(executable, source.encode())
            await sandbox.write_file(self.tool_env()[ENV_LOG_PATH], b"")
            await self._control(sandbox, f"chmod a+x {shlex.quote(executable)}", "guard solver_model")

    def prompt_options(self):
        return {"rewind_admission": self.rewind_admission}

    async def _read_skills(self, sandbox):
        skills = dict(await super()._read_skills(sandbox))
        skills["create-task"] = shared_proposer_prompt(
            skills.get("create-task", ""),
            max_turns=self.proposer_cfg.max_turns,
            allowed_base_images=self.proposer_cfg.allowed_base_images,
        )
        return list(skills.items())


class RewindGenerationPipeline(GenerationPipeline):
    """GenerationPipeline subclass that honors ``persist_state=False`` without touching upstream."""

    def __init__(self, *args, persist_state: bool = False, record_generated=None, **kwargs):
        self.persist_state = persist_state
        self.record_generated = record_generated
        super().__init__(*args, **kwargs)

    async def score(self, traj):
        validation = None
        try:
            validation, calibration = await super().score(traj)
            return validation, calibration
        finally:
            if self.record_generated is not None and traj.task_dir:
                self.record_generated(traj, validation)

    async def run_chain(self, assignment, *, sample, round_dir, workspace_dir, sink):
        if self.persist_state:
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
            # Deliberately omit save_persistent when persist_state is False.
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
            traj.reward = None if validation.infra_error else proposer_reward(validation, calibration)
            chain.append(traj)
            sink(traj)
            if not should_revise(validation, calibration, revision, self.settings):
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
):
    cfg = proposer_cfg or ProposerStreamlineConfig()

    def factory(proposer, endpoint):
        endpoint = configure_solver(endpoint, neutral=neutral)
        reviewer = reviewer_spec(settings, proposer)
        staged = {}
        calibration_results = {}

        def record_generated(traj, validation):
            path = Path(traj.task_dir)
            _, parsed = staged.pop(path, (None, None))
            result = calibration_results.pop(path, None)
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
                "validate": sum(float(c.data.get("cost_usd") or 0)
                                for c in validation.checks) if validation else 0,
                "calibrate": result.api_cost_usd if result else 0,
            }
            append_jsonl(out / "generated_task_audit.jsonl", {
                "trajectory_id": traj.trajectory_id, "task_id": path.name,
                "task_digest": traj.task_digest, "task_dir": str(path),
                "condition": bridge.condition,
                "validation_passed": validation.passed if validation else None,
                "admitted": result.admitted if result else None,
                "would_b1_admit": result.would_b1_admit if result else None,
                "k_star": result.k_star if result else None,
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
            task = original
            if settings.sandbox.harbor_env == "singularity":
                bases = json.loads(os.environ["AES_APPTAINER_TASK_BASES"])
                task = await prepare_singularity_task(
                    original.path, work, original.task_id, bases, bridge.ledger,
                )
            parsed = await validate_task(task, settings, runner, ledger=bridge.ledger,
                                         records=work / "validation.jsonl", concurrency=concurrency)
            if parsed is None:
                return ValidationReport(original.task_id, [
                    CheckResult("rewind_shared_validation", False, "Oracle admission or stability failed")
                ])
            with bridge.ledger.measure("validate"):
                report = await validate(task, settings, checks=(CONTAMINATION, RUBRIC),
                                        reviewer=reviewer)
            staged[original.path] = task, parsed
            return report

        async def admission(original, solver, settings):
            key = original.digest()
            task, parsed = staged[original.path]
            captured = []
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
                bridge.add_task(key, parsed, result, execution_path=task.path, initial_group=captured)
                append_jsonl(
                    out / "generated_tasks.jsonl",
                    {"entry_id": key, "task": parsed.model_dump(), "calibration": result.model_dump()},
                    fsync=True,
                )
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
            max_concurrent_chains=concurrency,
        )

    return factory


def restore_generated(path: Path, bridge):
    from autoenvscaling.rewind.schemas import CalibrationResult, ParsedTask

    for row in load_jsonl_rows(path, allow_truncated_tail=True):
        parsed = ParsedTask.model_validate(row["task"])
        bridge.add_task(row["entry_id"], parsed,
                        CalibrationResult.model_validate(row["calibration"]),
                        execution_path=Path(parsed.task_dir))
