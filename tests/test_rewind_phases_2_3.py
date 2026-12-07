import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from autoenvscaling.evals.terminal_bench import EvalSettings
from autoenvscaling.rewind.evaluation import heldout_runner, tb21_runner
from autoenvscaling.rewind.oracle.step_parser import parse_task
from autoenvscaling.rewind.training import train
from autoenvscaling.rewind.training.b2_sft_collector import _sft_row
from autoenvscaling.tasks import HarborTask
from autoenvscaling.trajectories.export import ChatFormat
from autoenvscaling.trajectories.schema import SolverTrajectory, Turn
from autoenvscaling.validation.harbor_runner import RunResult, TrialOutcome


@pytest.mark.parametrize("mode", ["filter_only", "text_hint", "rewind"])
async def test_two_update_dry_run_uses_upstream_groups_and_budget(tmp_path, monkeypatch, mode):
    source = tmp_path / "fixture"
    (source / "solution").mkdir(parents=True)
    (source / "instruction.md").write_text("Produce an output.")
    (source / "solution" / "solve.sh").write_text(
        "# STEP 1\ntouch a\n# STEP 2\ntouch b\n# STEP 3\ntouch c\n"
    )
    parsed = parse_task(HarborTask(source)).model_copy(update={"validated_3x": True,
                                                             "sliceable": True,
                                                             "startable_k": [0, 1, 2]})
    prepared = tmp_path / "prepared.jsonl"
    prepared.write_text(parsed.to_json() + "\n")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Shared harness prompt.")
    tools = tmp_path / "tools.json"
    tools.write_text("[]")
    records = []

    class Runner:
        def __init__(self, *args, **kwargs):
            pass

        async def run(self, task_dir, agent, *, n_attempts, label, instruction, **kwargs):
            index = len(records)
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
                           proposer_prompt=prompt, collect_sft=False, dry_run_steps=2)
    config = {"seed": 0, "calibrator": {"mode": mode}, "sandbox": {"backend": "docker",
              "harbor_env": "docker"}, "budget": {"gpu_hours_total": 1}}
    assert await train.run(args, config) == 0
    assert json.loads((args.out / "state.json").read_bytes())["solver_steps"] == 2
    ledger = [json.loads(line) for line in (args.out / "budget_ledger.jsonl").read_text().splitlines()]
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
