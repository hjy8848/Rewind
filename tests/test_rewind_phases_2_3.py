import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from autoenvscaling.config import Settings
from autoenvscaling.evals.terminal_bench import EvalSettings
from autoenvscaling.pool import Pool
from autoenvscaling.rewind import ledger as budget_module
from autoenvscaling.rewind.evaluation import heldout_runner, tb21_runner
from autoenvscaling.rewind.oracle.step_parser import parse_task
from autoenvscaling.rewind.training import train
from autoenvscaling.rewind.training.b2_sft_collector import _sft_row
from autoenvscaling.selfplay.loop import STATIC, LoopConfig
from autoenvscaling.tasks import HarborTask
from autoenvscaling.trajectories.export import ChatFormat
from autoenvscaling.trajectories.schema import SolverTrajectory, Turn
from autoenvscaling.validation.harbor_runner import RunResult, TrialOutcome


@pytest.mark.parametrize(("adaptive", "second_size"), [(False, 12), (True, 5)])
async def test_budgeted_loop_adapts_oversampling_after_resume(tmp_path, adaptive, second_size):
    settings = Settings()
    settings.selfplay.solver_envs_per_batch = 4
    settings.selfplay.solver_rollouts_per_env = 2
    pool = Pool(tmp_path / "pool")
    for i in range(12):
        task_dir = tmp_path / f"task-{i}"
        task_dir.mkdir()
        (task_dir / "instruction.md").write_text(f"Task {i}")
        pool.admit(HarborTask(task_dir), copy=False)
    ledger = budget_module.BudgetLedger(tmp_path / "budget.jsonl", "test", 1)
    config = LoopConfig(mode=STATIC, oversample_envs=8)

    async def draw(entry, task, n, endpoint):
        return [
            SolverTrajectory(f"trial-{i}", entry.task_id, "test",
                             [Turn("assistant", "answer")], reward=float(i))
            for i in range(n)
        ]

    def make_loop():
        return train.BudgetedLoop(
            settings, config, pool=pool, trainer=object(), run_dir=tmp_path / "run",
            rollout_fn=draw, ledger=ledger, adaptive_oversampling=adaptive,
        )

    loop = make_loop()
    first = await loop.collect_solver_batch(None, 1)
    assert first.envs_tried == 12
    assert first.stats.groups_kept == 12 and first.extra_groups_discarded == 8
    loop.log("solver_update", step=1, envs_tried=first.envs_tried, grouping=first.stats.to_dict())
    second = await make_loop().collect_solver_batch(None, 2)
    assert second.envs_tried == second_size and len(second.groups) == 4
    assert config.oversample_envs == 8


@pytest.mark.parametrize(("mode", "budget_stop"), [
    ("filter_only", False), ("text_hint", False), ("rewind", False), ("filter_only", True),
])
async def test_two_update_dry_run_uses_upstream_groups_and_budget(tmp_path, monkeypatch, mode, budget_stop):
    source = tmp_path / "fixture"
    (source / "solution").mkdir(parents=True)
    (source / "instruction.md").write_text("Produce an output.")
    (source / "solution" / "solve.sh").write_text(
        "# STEP 1\ntouch a\n# STEP 2\ntouch b\n# STEP 3\ntouch c\n"
    )
    parsed = parse_task(HarborTask(source)).model_copy(update={"validated_3x": True,
                                                             "sliceable": True,
                                                             "startable_k": [0, 1, 2],
                                                             "prefix_empty_scores": {1: 0.0, 2: 0.0}})
    prepared = tmp_path / "prepared.jsonl"
    validated = tmp_path / "validated.jsonl"
    validated.write_text(parsed.to_json() + "\n")
    holdout = tmp_path / "holdout.json"
    holdout.write_text(json.dumps({"task_ids": ["reserved"]}))
    train.export_prepared(validated, holdout, prepared)
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Shared harness prompt.")
    tools = tmp_path / "tools.json"
    tools.write_text("[]")
    records = []
    clock = [10.0]
    monkeypatch.setattr(budget_module, "monotonic", lambda: clock[0])

    class Runner:
        def __init__(self, *args, **kwargs):
            pass

        async def run(self, task_dir, agent, *, n_attempts, label, instruction, **kwargs):
            index = len(records)
            clock[0] += 2
            records.append((agent, label, instruction))
            rewards = ([0.0] * n_attempts if index == 0 and mode != "filter_only"
                       else [float(i % 2) for i in range(n_attempts)])
            trials = []
            for i, reward in enumerate(rewards):
                path = tmp_path / f"job-{index}-{i}"
                (path / "agent").mkdir(parents=True)
                event = {"type": "message_end", "message": {"role": "assistant", "content": "answer"}}
                (path / "agent" / "pi.txt").write_text(json.dumps(event) + "\n")
                trials.append(TrialOutcome(path.name, trial_dir=path, reward=reward))
            return RunResult(trials)

    monkeypatch.setattr(train, "HarborRunner", Runner)

    async def checkout(argv, *, timeout):
        assert argv == ["git", "rev-parse", "HEAD"]
        return SimpleNamespace(returncode=0, stdout=b"test-checkout\n")

    monkeypatch.setattr(train, "run_command", checkout)
    monkeypatch.setenv("AES_SOLVER_BASE_URL", "http://unused.test/v1")
    monkeypatch.setenv("AES_SOLVER_MODEL", "fixture")
    args = SimpleNamespace(config=Path(f"{mode}.toml"), out=tmp_path / "out",
                           prepared_tasks=prepared, solver_tools=tools, solver_prompt=prompt,
                           proposer_prompt=prompt, collect_sft=False, dry_run_steps=2, holdout=holdout)
    config = {"seed": 0, "calibrator": {"mode": mode}, "sandbox": {"backend": "docker",
              "harbor_env": "docker"}, "budget": {"gpu_hours_total": 3 / 3600 if budget_stop else 1},
              "gpus": 2}
    assert await train.run(args, config) == 0
    ledger = [json.loads(line) for line in (args.out / "budget_ledger.jsonl").read_text().splitlines()]
    if budget_stop:
        assert len(records) == 1 and not (args.out / "batches").exists()
        assert {row["phase"] for row in ledger} == {"calibrate"}
        assert sum(row["gpu_seconds"] for row in ledger) == 4.0
        return
    assert json.loads((args.out / "state.json").read_bytes())["solver_steps"] == 2
    assert {row["phase"] for row in ledger} == {"train", "calibrate"}
    assert len(list((args.out / "batches").glob("*.jsonl"))) == 2
    if mode == "text_hint":
        assert any(agent.timeout_sec > records[0][0].timeout_sec and "touch a" in instruction
                   for agent, _, instruction in records if instruction)
    if mode == "rewind":
        assert any(agent.kwargs.get("prefix_b64") for agent, _, _ in records)


def test_sft_rejects_missing_environment_observations_and_preserves_steps():
    turns = [Turn("assistant", "<think>work</think>", tool_calls=[
        {"id": "one", "name": "bash", "arguments": {"command": "pwd"}},
    ]), Turn("tool", "/app", tool_call_id="one"), Turn("assistant", "next", tool_calls=[
        {"id": "two", "name": "bash", "arguments": {"command": "ls"}},
    ]), Turn("tool", "result", tool_call_id="two")]
    trajectory = SolverTrajectory("trace", "task", "teacher", turns, reward=1.0)
    chat = ChatFormat(system_prompt="system", tools=[])
    row = _sft_row("task", trajectory, chat)
    assert [message["role"] for message in row["messages"]] == [
        "system", "assistant", "tool", "assistant", "tool",
    ]
    trajectory.turns.pop()
    assert _sft_row("task", trajectory, chat) is None


async def test_final_evaluation_bootstraps_complete_tasks_and_uses_no_oracle(tmp_path, monkeypatch):
    calls = []

    async def runner(settings):
        calls.append(settings)
        return tmp_path

    def report(jobs, repeats, *, benchmark):
        return {"tasks": [{"rewards": [0.4] * repeats, "mean": 0.4},
                          {"rewards": [0.9], "mean": 0.9}]}

    monkeypatch.setattr(tb21_runner.terminal_bench, "run_eval", runner)
    monkeypatch.setattr(tb21_runner.terminal_bench, "report", report)
    result = await tb21_runner.evaluate(EvalSettings(), repeats=5)
    assert result["k_used"] == 0 and result["ci_complete_tasks"] == 1
    assert result["mean_ci95"] == pytest.approx([0.4, 0.4])
    assert calls[0].k == 5 and calls[0].benchmark == "tb2.1"
    scan = tmp_path / "scan.jsonl"
    scan.write_text(json.dumps({"id": "hard-task-digest/Qwen/model/0", "value": {"k": 0, "mean": 0}}))
    assert heldout_runner.hard_task_names(scan) == ["hard-task"]


def test_holdout_is_frozen_and_disjoint(tmp_path):
    scan = tmp_path / "scan.jsonl"
    scan.write_text('\n'.join(json.dumps({"task_id": task, "k": 0, "mean": score})
                              for task, score in [("hard", 0.125), ("edge", 0.25)]))
    holdout = tmp_path / "frozen.json"
    assert heldout_runner.freeze_holdout(scan, holdout) == ["hard"]
    with pytest.raises(FileExistsError):
        heldout_runner.freeze_holdout(scan, holdout)
    rows = []
    for name in ("hard", "edge"):
        task = tmp_path / name
        (task / "solution").mkdir(parents=True)
        (task / "solution" / "solve.sh").write_text("touch a\n")
        rows.append(parse_task(HarborTask(task)).model_copy(update={"validated_3x": True}).to_json())
    source = tmp_path / "candidates.jsonl"
    source.write_text("\n".join(rows) + "\n")
    manifest = tmp_path / "prepared.jsonl"
    train.export_prepared(source, holdout, manifest)
    assert [task.task_id for task in train.prepared_tasks(manifest, holdout)] == ["edge"]
    with manifest.open("a") as stream:
        stream.write(rows[0] + "\n")
    with pytest.raises(ValueError, match="overlap.*hard"):
        train.prepared_tasks(manifest, holdout)


async def test_eval_neutral_uses_the_same_base_flag_and_bills_gpu_time(tmp_path, monkeypatch):
    base = tmp_path / "base.toml"
    base.write_text("gpus = 2\n[harness]\nuse_neutral_prompt = true\n")
    clock = [0.0]
    monkeypatch.setattr(budget_module, "monotonic", lambda: clock[0])

    async def neutral_runner(settings):
        clock[0] += 3
        return tmp_path

    monkeypatch.setattr(tb21_runner, "_run_neutral_eval", neutral_runner)
    monkeypatch.setattr(tb21_runner.terminal_bench, "report", lambda *args, **kwargs: {
        "tasks": [], "n_attempts_scored": 0, "n_infra_errors": 0, "n_verifier_broken": 0,
    })
    ledger = budget_module.BudgetLedger(tmp_path / "budget.jsonl", "eval", 1, gpus=2)
    result = await tb21_runner.evaluate(EvalSettings(), base_config=base, ledger=ledger)
    assert result["use_neutral_prompt"] is True
    assert ledger.totals(phase="eval").gpu_seconds == 6.0


def test_gpu_meter_counts_parallel_calibration_once(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(budget_module, "monotonic", lambda: now[0])
    ledger = budget_module.BudgetLedger(tmp_path / "budget.jsonl", "fixture", 1, gpus=2)
    with ledger.measure("train"):
        now[0] = 1
        with ledger.measure("calibrate"):
            now[0] = 3
            with ledger.measure("calibrate"):
                now[0] = 4
            now[0] = 6
        now[0] = 7
    assert ledger.totals(phase="train").gpu_seconds == 4.0
    assert ledger.totals(phase="calibrate").gpu_seconds == 10.0
    assert ledger.totals().gpu_seconds == 14.0


async def test_workspace_check_ignores_unrelated_rewind_named_files(tmp_path):
    import asyncio
    import shlex

    from autoenvscaling.rewind.agents.prefix_pi import WorkspaceArtifactError, check_workspace

    workspace = tmp_path / "app"
    workspace.mkdir()
    elsewhere = tmp_path / "usr" / "bin"
    elsewhere.mkdir(parents=True)
    (elsewhere / "rewind-helper").touch()

    class Environment:
        async def exec(self, *, command, timeout_sec, user):
            command = command.replace("find / ", f"find {shlex.quote(str(tmp_path))} ")
            process = await asyncio.create_subprocess_exec(
                "bash", "-c", command, cwd=workspace, env={"HOME": str(workspace)},
            )
            return SimpleNamespace(return_code=await process.wait())

    await check_workspace(Environment(), 5)
    (elsewhere / "rewind-suffix.log").touch()
    with pytest.raises(WorkspaceArtifactError):
        await check_workspace(Environment(), 5)


def test_load_jsonl_rows_tolerates_truncated_tail_only(tmp_path):
    from autoenvscaling.rewind.runtime import append_jsonl, load_jsonl_rows

    journal = tmp_path / "journal.jsonl"
    append_jsonl(journal, {"id": "a", "value": 1}, fsync=True)
    with journal.open("a", encoding="utf-8") as stream:
        stream.write('{"id": "b", "value":')
    assert load_jsonl_rows(journal, allow_truncated_tail=True) == [{"id": "a", "value": 1}]
    with pytest.raises(json.JSONDecodeError):
        load_jsonl_rows(journal, allow_truncated_tail=False)

    corrupted = tmp_path / "midfile.jsonl"
    corrupted.write_text('{"id": "a"}\n{broken\n{"id": "c"}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_jsonl_rows(corrupted, allow_truncated_tail=True)


def test_ledger_incremental_sync_and_truncation_reset(tmp_path):
    from autoenvscaling.rewind.schemas import BudgetEvent

    path = tmp_path / "budget.jsonl"
    ledger = budget_module.BudgetLedger(path, "exp", gpu_hours_total=1.0)
    ledger.record(BudgetEvent(timestamp=1.0, exp_name="exp", phase="calibrate", gpu_seconds=100.0))
    assert ledger.totals().gpu_seconds == 100.0
    ledger.record(BudgetEvent(timestamp=2.0, exp_name="exp", phase="train", gpu_seconds=250.0))
    assert ledger.totals().gpu_seconds == 350.0
    assert ledger.totals(phase="train").gpu_seconds == 250.0
    # Rewriting/truncating the file resets the incremental offset cleanly.
    path.write_text(
        BudgetEvent(timestamp=3.0, exp_name="exp", phase="train", gpu_seconds=50.0).to_json() + "\n",
        encoding="utf-8",
    )
    assert ledger.totals().gpu_seconds == 50.0


async def test_verify_metadata_allow_commit_change(tmp_path, monkeypatch):
    commits = iter(["commit-aaa", "commit-bbb", "commit-bbb", "commit-ccc"])

    async def fake_git(argv, *, timeout):
        assert argv == ["git", "rev-parse", "HEAD"]
        return SimpleNamespace(returncode=0, stdout=f"{next(commits)}\n".encode())

    monkeypatch.setattr(train, "run_command", fake_git)
    kwargs = {
        "condition": "rewind",
        "config": {"seed": 0},
        "holdout_digest": "h1",
        "solver_prompt": "s1",
        "proposer_prompt": "p1",
        "backend": "docker",
    }
    await train._verify_and_write_metadata(tmp_path, **kwargs)
    with pytest.raises(ValueError, match="run configuration changed"):
        await train._verify_and_write_metadata(tmp_path, **kwargs)
    resumed = await train._verify_and_write_metadata(
        tmp_path, allow_commit_change=True, **kwargs,
    )
    assert resumed["git_commit"] == "commit-bbb"
    assert resumed["resumed_from_commit"] == "commit-aaa"
    with pytest.raises(ValueError, match="run configuration changed"):
        await train._verify_and_write_metadata(
            tmp_path, allow_commit_change=True, **{**kwargs, "config": {"seed": 1}},
        )


def test_streamlined_proposer_config_env_prompt_and_rollout_summary(tmp_path):
    from autoenvscaling.rewind.training.generation import (
        ProposerStreamlineConfig,
        filtered_proposer_env,
        summarize_workspace_rollouts,
    )
    from autoenvscaling.rewind.training.prompt_builder import shared_proposer_prompt

    cfg = ProposerStreamlineConfig.from_dict({
        "timeout_s": 2700,
        "max_revisions": 1,
        "max_turns": 40,
        "disable_solver_tool": True,
        "disable_web_tools": True,
        "summarize_rollouts": True,
        "summary_tail_turns": 3,
        "allowed_base_images": ["rewind-py312-base:latest"],
    })
    assert cfg.timeout_s == 2700 and cfg.max_revisions == 1

    env = filtered_proposer_env({
        "AES_PROPOSER_BASE_URL": "http://proposer.test/v1",
        "AES_PROPOSER_API_KEY": "sk-prop",
        "AES_SOLVER_BASE_URL": "http://solver.test/v1",
        "AES_SOLVER_MODEL": "qwen-9b",
        "SERPER_API_KEY": "serper-secret",
    }, cfg)
    assert "AES_PROPOSER_BASE_URL" in env and "AES_PROPOSER_API_KEY" in env
    assert "AES_SOLVER_BASE_URL" not in env and "AES_SOLVER_MODEL" not in env
    assert "SERPER_API_KEY" not in env

    prompt = shared_proposer_prompt(
        "Base skill.", max_turns=cfg.max_turns, allowed_base_images=cfg.allowed_base_images,
    )
    assert "40 agent turns" in prompt and "rewind-py312-base:latest" in prompt

    rollout_file = tmp_path / "past_rollouts" / "failed" / "t1" / "r1.json"
    rollout_file.parent.mkdir(parents=True)
    rollout_file.write_text(json.dumps({
        "task_id": "t1",
        "trajectory_id": "r1",
        "model": "qwen-9b",
        "outcome": "failed",
        "reward": 0.25,
        "tests_passed": 1,
        "tests_total": 4,
        "verifier_output": "x" * 3000,
        "turns": [{"role": "assistant", "content": f"step {i} " + ("a" * 800)} for i in range(10)],
    }), encoding="utf-8")
    assert summarize_workspace_rollouts(tmp_path, tail_turns=3, max_chars=200) == 1
    summarized = json.loads(rollout_file.read_text(encoding="utf-8"))
    assert summarized["summarized"] is True
    assert summarized["total_turns"] == 10
    assert len(summarized["last_turns"]) == 3
    assert summarized["last_turns"][-1]["content"].startswith("step 9 ")
    assert summarized["last_turns"][-1]["content"].endswith("... [truncated]")
    assert len(summarized["verifier_output"]) < 2100
