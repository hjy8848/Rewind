import base64
import json
import logging
import shlex
from types import SimpleNamespace

import pytest

from autoenvscaling.calibration.solver import SolverEndpoint
from autoenvscaling.config import Settings
from autoenvscaling.results import (
    EMPTY,
    REFERENCE,
    CalibrationReport,
    CheckResult,
    ValidationReport,
)
from autoenvscaling.rewind.agents.oracle_split import OracleSplitAgent
from autoenvscaling.rewind.agents.prefix_pi import WorkspaceArtifactError, check_workspace
from autoenvscaling.rewind.calibration import calibrator
from autoenvscaling.rewind.calibration.calibrator import coarse_grid
from autoenvscaling.rewind.calibration.full_sweep import (
    SweepJournal,
    estimated_rollouts,
    select_neutral_pairs,
)
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.oracle import validator
from autoenvscaling.rewind.reporting.stopgo_report import write_reports
from autoenvscaling.rewind.runner import BoundedRunner
from autoenvscaling.tasks import HarborTask
from autoenvscaling.validation.harbor_runner import RunResult, TrialOutcome


async def test_split_uses_two_execs_and_keeps_prefix_output_on_host(tmp_path):
    calls = []

    class Environment:
        async def exec(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(return_code=0, stdout="oracle stdout", stderr="")

    prefix = base64.b64encode(b"mkdir data").decode()
    suffix = base64.b64encode(b"touch data/output").decode()
    logs = tmp_path / "agent"
    logs.mkdir()
    agent = OracleSplitAgent(logs_dir=logs, mode="suffix", k=1,
                             prefix_b64=prefix, suffix_b64=suffix, strict_anti_cheat_check=True)
    await agent.run("visible instruction", Environment(), None)
    assert len(calls) == 3
    assert f"echo {prefix} |" in calls[0]["command"]
    assert "HISTFILE" in calls[0]["command"] and calls[0]["timeout_sec"] == 120
    assert f"echo {suffix} |" in calls[2]["command"]
    assert all(call["user"] is None for call in calls)
    assert not list(logs.iterdir())
    diagnostics = tmp_path / "rewind"
    assert (diagnostics / "rewind-workspace-clean").exists()
    assert (diagnostics / "rewind-prefix-ok").exists()
    assert "oracle stdout" in (diagnostics / "rewind-prefix.log").read_text()
    assert "oracle stdout" in (diagnostics / "rewind-suffix.log").read_text()


async def test_workspace_check_rejects_artifact_outside_current_dir(tmp_path):
    import asyncio

    workspace = tmp_path / "app"
    workspace.mkdir()
    elsewhere = tmp_path / "var" / "tmp"
    elsewhere.mkdir(parents=True)

    class Environment:
        async def exec(self, *, command, timeout_sec, user):
            assert user is None and timeout_sec == 5
            assert "find / " in command
            command = command.replace("find / ", f"find {shlex.quote(str(tmp_path))} ")
            process = await asyncio.create_subprocess_exec("bash", "-c", command, cwd=workspace,
                                                           env={"HOME": str(workspace)})
            return SimpleNamespace(return_code=await process.wait())

    await check_workspace(Environment(), 5)
    (elsewhere / "rewind-prefix.log").touch()
    with pytest.raises(WorkspaceArtifactError):
        await check_workspace(Environment(), 5)


async def test_validator_resumes_and_admits_only_a_full_scoring_suffix(tmp_path, monkeypatch):
    task_dir = tmp_path / "seed"
    (task_dir / "solution").mkdir(parents=True)
    source = task_dir / "solution/solve.sh"
    original = b"set -e\nmkdir data\ncd data\n# STEP 1\ntouch one\n# STEP 2\ntouch two\n# STEP 3\ntouch three"
    source.write_bytes(original)
    calls = []

    async def admission(*args, **kwargs):
        calls.append("admission")
        return ValidationReport("seed", [CheckResult(REFERENCE, True, "", {"reward": 1.0}),
                                          CheckResult(EMPTY, True, "", {"reward": 0.0})])

    class Runner:
        async def run(self, task_dir, agent, *, n_attempts=1, label):
            calls.append((label, n_attempts))
            if label == "rewind-stability":
                assert task_dir != source.parents[1]
                assert agent.name == "oracle"
                assert (task_dir / "solution/solve.sh").read_bytes() == (
                    b"set -e\nmkdir data\ncd data\ntouch one\ntouch two\ntouch three"
                )
                return RunResult([TrialOutcome(str(i), reward=1.0) for i in range(3)])
            trial = tmp_path / label
            assert agent.kwargs["mode"] in ("suffix", "prefix")
            (trial / "rewind").mkdir(parents=True)
            (trial / "rewind" / "rewind-prefix-ok").touch()
            reward = float(label == "rewind-suffix-1") if agent.kwargs["mode"] == "suffix" else 0.1
            return RunResult([TrialOutcome(label, trial_dir=trial, reward=reward)])

    monkeypatch.setattr(validator, "validate", admission)
    ledger = BudgetLedger(tmp_path / "ledger.jsonl", "week1", 1)
    kwargs = {"ledger": ledger, "records": tmp_path / "valid.jsonl"}
    parsed = await validator.validate_task(HarborTask(task_dir), Settings(), Runner(), **kwargs)
    assert source.read_bytes() == original
    assert parsed.validated_3x and parsed.sliceable and parsed.startable_k == [0, 1]
    assert parsed.prefix_empty_scores == {0: 0.0, 1: 0.1}
    assert calls == ["admission", ("rewind-stability", 3),
                     ("rewind-suffix-1", 1), ("rewind-prefix-1", 1), ("rewind-suffix-2", 1)]
    calls.clear()
    assert await validator.validate_task(HarborTask(task_dir), Settings(), Runner(), **kwargs) == parsed
    assert calls == [] and ledger.totals(phase="validate").rollouts == 8


@pytest.mark.parametrize(("infra", "exception"), [(True, None), (False, "SandboxTerminatedError")])
async def test_probe_infrastructure_failure_is_not_cached(tmp_path, infra, exception):
    solution = tmp_path / "solution"
    solution.mkdir()
    (solution / "solve.sh").write_text("# STEP 1\ntouch a\n# STEP 2\ntouch b\n# STEP 3\ntouch c\n")
    records = tmp_path / "validation.jsonl"
    saved = [{"check": "admission", "value": {"passed": True, "checks": [
        {"name": EMPTY, "data": {"reward": 0.0}},
    ]}}, {"check": "reassembled-stability", "value": [1.0, 1.0, 1.0]}]
    initial = "".join(json.dumps(record) + "\n" for record in saved)
    records.write_text(initial)
    trials = []

    class Runner:
        async def run(self, task_dir, agent, *, label):
            trials.append(label)
            trial_dir = tmp_path / f"trial-{len(trials)}"
            (trial_dir / "rewind").mkdir(parents=True)
            (trial_dir / "rewind" / "rewind-prefix-ok").touch()
            reward = 1.0 if agent.kwargs["mode"] == "suffix" else 0.0
            return RunResult([TrialOutcome(label, trial_dir=trial_dir, reward=reward,
                                           infra_error=infra and len(trials) == 1,
                                           exception_type=exception if len(trials) == 1 else None)])

    ledger = BudgetLedger(tmp_path / "ledger.jsonl", "week1", 1)
    with pytest.raises(RuntimeError, match="suffix-1 environment failure"):
        await validator.validate_task(HarborTask(tmp_path), Settings(), Runner(),
                                      ledger=ledger, records=records)
    assert "isolated-suffix-1" not in records.read_text()
    assert "isolated-suffix-2" in records.read_text()
    assert "isolated-prefix-2" in records.read_text()
    result = await validator.validate_task(HarborTask(tmp_path), Settings(), Runner(),
                                           ledger=ledger, records=records)
    assert trials == [
        "rewind-suffix-1", "rewind-suffix-2", "rewind-prefix-2",
        "rewind-suffix-1", "rewind-prefix-1",
    ]
    assert result.startable_k == [0, 1, 2]


async def test_validator_rejects_changed_script_before_creating_trials(tmp_path, monkeypatch):
    solution = tmp_path / "solution"
    solution.mkdir()
    (solution / "solve.sh").write_bytes(b"set -e\n# STEP 1\nmkdir data\n")
    task = HarborTask(tmp_path)
    parsed = validator.parse_task(task)
    parsed.steps[0].script = "mkdir different\n"
    monkeypatch.setattr(validator, "parse_task", lambda _: parsed)
    ledger = BudgetLedger(tmp_path / "ledger.jsonl", "week1", 1)
    with pytest.raises(ValueError, match="changed the reference script bytes"):
        await validator.validate_task(task, Settings(), None, ledger=ledger,
                                      records=tmp_path / "validation.jsonl")
    assert not ledger.path.exists()


def test_coarse_grid_and_sweep_journal_report(tmp_path):
    assert coarse_grid([1, 2, 3], 4) == [1, 2, 3]
    assert coarse_grid(list(range(1, 9)), 9) == [2, 4, 7, 8]
    journal = SweepJournal(tmp_path / "sweep.jsonl")
    point = {"k": 1, "mean": 0.5, "std": 0.5, "trials": [{"trajectory_id": "trial", "turns": []}]}
    journal.write("seed/positive", point)
    assert SweepJournal(journal.path).rows["seed/positive"] == point
    assert json.loads(journal.path.read_text())["id"] == "seed/positive"
    write_reports(tmp_path, [{"n_steps": 3, "startable_k": [0, 1], "p0": 0.125,
                              "positive": [point], "neutral": [point]}, {"p0": 0.25}], seed=0)
    report = (tmp_path / "week1_stopgo_summary.md").read_text()
    assert "Too hard at k=0 (mean < 0.25) | 50.0% | PASS" in report
    assert "Zero score at k=0 | 0.0% | |" in report
    assert "Paired tasks: 1" in report
    assert "## trial" in (tmp_path / "audit_20_traces.md").read_text()


@pytest.mark.parametrize(("hard", "total", "decision"), [
    (45, 100, "Do not expand"), (30, 100, "Expand to 200 tasks"),
    (20, 200, "Expand to 200 tasks"), (30, 200, "Do not expand"),
])
def test_stopgo_expansion_uses_ci_and_minimum_hard_count(tmp_path, hard, total, decision):
    rows = [{"p0": 0.2}] * hard + [{"p0": 0.25}] * (total - hard)
    write_reports(tmp_path, rows, seed=0)
    result = (tmp_path / "week1_stopgo_summary.md").read_text()
    assert f"Batch decision: {decision}." in result
    assert f"({hard}/{total} too hard)" in result
    assert "Wilson 95% CI" in result


async def test_job_limit_is_shared_across_tasks():
    import asyncio

    active = 0
    high = 0

    class Runner:
        async def run(self, task_dir, agent, **kwargs):
            nonlocal active, high
            active += 1
            high = max(high, active)
            await asyncio.sleep(0)
            active -= 1
            return task_dir

    runner = BoundedRunner(Runner(), 2)
    assert await asyncio.gather(*(runner.run(i, None) for i in range(5))) == list(range(5))
    assert high == 2


def test_rollout_estimate_and_one_neutral_point_for_at_most_15_tasks():
    args = SimpleNamespace(k0_only=False, sample_size=40, neutral_ab=True,
                           k0_rollouts=8, positive_k_rollouts=8)
    assert estimated_rollouts(args, 200) == (1600, 2880, 120)
    points = [{"k": 1, "mean": 0.15}, {"k": 3, "mean": 0.25}, {"k": 5, "mean": 0.7}]
    rows = [(str(i), None, None, {"positive": points}) for i in range(17)]
    rows.append(("no-hit", None, None, {"positive": points[:1]}))
    pairs = select_neutral_pairs(rows, seed=13, band_low=0.25)
    assert len({item[0] for item, _ in pairs}) == len(pairs) == 15
    assert all(baseline["k"] == 3 and item[0] != "no-hit" for item, baseline in pairs)


async def test_b3_scales_timeout_and_preserves_pi_options(tmp_path, monkeypatch, caplog):
    solution = tmp_path / "solution"
    solution.mkdir()
    (solution / "solve.sh").write_text("# STEP 1\ntouch a\n# STEP 2\ntouch b\n# STEP 3\ntouch c\n")
    task = HarborTask(tmp_path)
    solver = SolverEndpoint("http://solver.test", "test", timeout_sec=100,
                            agent_kwargs={"thinking": "low"})
    calls = []

    async def at_zero(*args, **kwargs):
        return CalibrationReport(task.task_id, rewards=[0.0] * 4)

    async def solve(task, endpoint, *, n, hints, **kwargs):
        calls.append((endpoint.agent_spec().timeout_sec, n))
        assert endpoint.agent_kwargs == {"thinking": "low"}
        assert hints.startswith("touch a")
        return [SimpleNamespace(reward=r) for r in [0.0, 1.0] * (n // 2)]

    monkeypatch.setattr(calibrator, "calibrate_at_zero", at_zero)
    monkeypatch.setattr(calibrator, "run_solver", solve)
    monkeypatch.setenv(solver.api_key_env, "fixture")
    caplog.set_level(logging.INFO, logger=calibrator.__name__)
    ledger = BudgetLedger(tmp_path / "ledger.jsonl", "week1", 1)
    result = await calibrator.calibrate(task, validator.parse_task(task), solver, Settings(),
                                        mode="text_hint", runner=None, ledger=ledger,
                                        base_max_turns=20)
    assert result.k_star == 1 and calls == [(105.0, 4), (110.0, 4), (105.0, 4)]
    assert "agent_timeout_sec=105.000" in caplog.text


async def test_week1_docker_backend_runs_without_apptainer(tmp_path, monkeypatch):
    from autoenvscaling.rewind.calibration import full_sweep

    seed = tmp_path / "seeds" / "sample-task"
    (seed / "solution").mkdir(parents=True)
    (seed / "task.toml").write_text("[task]\nname = 'sample-task'\n")
    (seed / "instruction.md").write_text("Solve it.")
    (seed / "solution" / "solve.sh").write_text(
        "# STEP 1\ntouch a\n# STEP 2\ntouch b\n# STEP 3\ntouch c\n"
    )

    async def fake_git(argv, *, timeout):
        assert argv == ["git", "rev-parse", "HEAD"]
        return SimpleNamespace(returncode=0, stdout=b"docker-test-commit\n")

    async def fake_validate(task, settings, runner, *, ledger, records, concurrency):
        assert settings.sandbox.harbor_env == "docker"
        return validator.parse_task(task).model_copy(update={
            "validated_3x": True, "sliceable": True, "startable_k": [0, 1],
        })

    seen_envs = []

    async def fake_solve(task, endpoint, *, n, harbor_env, runner):
        from autoenvscaling.trajectories.schema import SolverTrajectory

        seen_envs.append((harbor_env, runner.offline, bool(runner.prefix)))
        reward = 0.0 if not runner.prefix else 0.5
        return [SolverTrajectory(trajectory_id=f"t-{i}", task_id=task.task_id,
                                 model=endpoint.model, reward=reward) for i in range(n)]

    class FakeAnnotator:
        def __init__(self, *args, **kwargs):
            pass

        async def classify(self, instruction, script):
            return "multi_stage_build"

    monkeypatch.setattr(full_sweep, "run_command", fake_git)
    monkeypatch.setattr(full_sweep, "validate_task", fake_validate)
    monkeypatch.setattr(full_sweep, "run_solver", fake_solve)
    monkeypatch.setattr(full_sweep, "TaskAnnotationClient", FakeAnnotator)
    monkeypatch.setenv("AES_SOLVER_BASE_URL", "http://solver.test/v1")
    monkeypatch.setenv("AES_PROPOSER_BASE_URL", "http://proposer.test/v1")

    out = tmp_path / "out"
    args = SimpleNamespace(
        tasks=[tmp_path / "seeds"], out=out, max_tasks=10, k0_rollouts=8,
        positive_k_rollouts=8, sample_size=30, concurrency=2, solver_timeout=60,
        gpu_hours_total=1.0, gpus=0, seed=0, neutral_ab=False,
        backend="docker", proposer_model="proposer-m", solver_model="solver-m",
        models=None, k0_only=False, sockets=None,
    )
    assert await full_sweep.run_docker(args) == 0
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["backend"] == "docker" and meta["git_commit"] == "docker-test-commit"
    assert (out / "week1_stopgo_summary.md").is_file()
    assert (out / "figure_inputs.jsonl").is_file()
    assert seen_envs == [("docker", False, False), ("docker", False, True)]


async def test_validator_rejects_prefix_with_high_empty_baseline(tmp_path):
    solution = tmp_path / "solution"
    solution.mkdir()
    (solution / "solve.sh").write_text("# STEP 1\ntouch a\n# STEP 2\ntouch b\n# STEP 3\ntouch c\n")
    records = tmp_path / "validation.jsonl"
    saved = [
        {"check": "admission", "value": {"passed": True, "checks": [
            {"name": EMPTY, "data": {"reward": 0.0}},
        ]}},
        {"check": "reassembled-stability", "value": [1.0, 1.0, 1.0]},
    ]
    records.write_text("".join(json.dumps(r) + "\n" for r in saved))

    class Runner:
        async def run(self, task_dir, agent, *, label):
            trial_dir = tmp_path / label
            (trial_dir / "rewind").mkdir(parents=True)
            (trial_dir / "rewind" / "rewind-prefix-ok").touch()
            if agent.kwargs["mode"] == "suffix":
                reward = 1.0
            else:
                # k=1 has safe baseline 0.2; k=2 already passes 0.8 of tests with no solver action
                reward = 0.2 if agent.kwargs["k"] == 1 else 0.8
            return RunResult([TrialOutcome(label, trial_dir=trial_dir, reward=reward)])

    ledger = BudgetLedger(tmp_path / "ledger.jsonl", "week1", 1)
    parsed = await validator.validate_task(
        HarborTask(tmp_path), Settings(), Runner(), ledger=ledger, records=records,
    )
    assert parsed.startable_k == [0, 1]
    assert parsed.prefix_empty_scores == {0: 0.0, 1: 0.2, 2: 0.8}


async def test_calibrator_and_staircase_prevent_prefix_baseline_freeloading(tmp_path, monkeypatch):
    from random import Random

    from autoenvscaling.rewind.schemas import CalibrationResult
    from autoenvscaling.rewind.training import rollout_fn
    from autoenvscaling.rewind.training.rollout_fn import RewindPool, RolloutBridge
    from autoenvscaling.rewind.training.staircase_pool import StaircaseTaskPool
    from autoenvscaling.trajectories.schema import SolverTrajectory

    solution = tmp_path / "solution"
    solution.mkdir()
    (solution / "solve.sh").write_text("# STEP 1\ntouch a\n# STEP 2\ntouch b\n# STEP 3\ntouch c\n")
    task = HarborTask(tmp_path)
    parsed = validator.parse_task(task).model_copy(update={
        "validated_3x": True,
        "sliceable": True,
        "startable_k": [0, 1],
        "prefix_empty_scores": {0: 0.0, 1: 0.4},
    })
    solver = SolverEndpoint("http://solver.test", "test")

    async def at_zero(*args, **kwargs):
        return CalibrationReport(task.task_id, rewards=[0.0] * 4)

    # Solver freeloads on e_1=0.4 (sometimes breaking files to 0.2): raw mean=0.30, std=0.10
    # Without normalization this would falsely admit k*=1; with normalization progress=[0,0,0,0].
    async def freeload_solve(task, endpoint, *, n, **kwargs):
        rewards = [0.4, 0.4, 0.2, 0.2][:n]
        return [SolverTrajectory(f"t-{i}", task.task_id, endpoint.model, reward=r)
                for i, r in enumerate(rewards)]

    monkeypatch.setattr(calibrator, "calibrate_at_zero", at_zero)
    monkeypatch.setattr(calibrator, "run_solver", freeload_solve)
    ledger = BudgetLedger(tmp_path / "ledger.jsonl", "exp", 1)
    rejected = await calibrator.calibrate(
        task, parsed, solver, Settings(), mode="rewind", runner=None, ledger=ledger,
    )
    assert not rejected.admitted and rejected.reject_reason == "unrecoverable"

    # Now verify Staircase does not falsely rewind when solver freeloads at e_1=0.4,
    # while still returning raw rewards (0.4) to Miles RL training.
    pool = RewindPool(tmp_path / "pool")
    entry = pool.admit(task, source="rewind", copy=False)
    bridge = RolloutBridge(
        pool, StaircaseTaskPool(), mode="rewind", settings=Settings(), runner=object(),
        ledger=ledger, rng=Random(0), step=lambda: 1, journal=tmp_path / "groups.jsonl",
        base_max_turns=20,
    )
    cal = CalibrationResult(
        task_id=parsed.task_id, mode="rewind", admitted=True, k_star=1,
        p0_mean=0.0, probes=[], total_cal_rollouts=8,
    )
    bridge.add_task(entry.task_id, parsed, cal)

    async def stale_solve(task, endpoint, *, n, **kwargs):
        return [SolverTrajectory(f"r-{i}", task.task_id, endpoint.model, reward=0.8)
                for i in range(n)]

    # Even if raw reward is 0.8 when baseline is 0.4, progress = (0.8 - 0.4) / 0.6 = 0.667 < 0.75
    # so Staircase MUST NOT rewind k* from 1 to 0, while RL still receives raw 0.8!
    monkeypatch.setattr(rollout_fn, "run_solver", stale_solve)
    for _ in range(3):
        attempts = await bridge.rollout_fn(entry, task, 4, solver)
        assert [a.reward for a in attempts] == [0.8] * 4
    assert pool.staircase[entry.task_id].k_star == 1
