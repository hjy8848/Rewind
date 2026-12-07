import base64
import json
from types import SimpleNamespace

import pytest

from autoenvscaling.config import Settings
from autoenvscaling.results import EMPTY, REFERENCE, CheckResult, ValidationReport
from autoenvscaling.rewind.agents.oracle_split import OracleSplitAgent
from autoenvscaling.rewind.calibration.calibrator import coarse_grid
from autoenvscaling.rewind.calibration.full_sweep import SweepJournal
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.oracle import validator
from autoenvscaling.rewind.reporting.stopgo_report import write_reports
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
    agent = OracleSplitAgent(logs_dir=tmp_path, mode="suffix", k=1,
                             prefix_b64=prefix, suffix_b64=suffix, strict_anti_cheat_check=True)
    await agent.run("visible instruction", Environment(), None)
    assert len(calls) == 3
    assert f"echo {prefix} |" in calls[0]["command"]
    assert "HISTFILE" in calls[0]["command"] and calls[0]["timeout_sec"] == 120
    assert f"echo {suffix} |" in calls[2]["command"]
    assert (tmp_path / "rewind-workspace-clean").exists()
    assert "oracle stdout" in (tmp_path / "rewind-prefix.log").read_text()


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
            (trial / "agent").mkdir(parents=True)
            (trial / "agent" / "rewind-prefix-ok").touch()
            return RunResult([TrialOutcome(label, trial_dir=trial,
                                           reward=float(label == "rewind-suffix-1"))])

    monkeypatch.setattr(validator, "validate", admission)
    ledger = BudgetLedger(tmp_path / "ledger.jsonl", "week1", 1)
    kwargs = {"ledger": ledger, "records": tmp_path / "valid.jsonl"}
    parsed = await validator.validate_task(HarborTask(task_dir), Settings(), Runner(), **kwargs)
    assert source.read_bytes() == original
    assert parsed.validated_3x and parsed.sliceable and parsed.startable_k == [0, 1]
    assert calls == ["admission", ("rewind-stability", 3), ("rewind-prefix-1", 1),
                     ("rewind-suffix-1", 1), ("rewind-prefix-2", 1), ("rewind-suffix-2", 1)]
    calls.clear()
    assert await validator.validate_task(HarborTask(task_dir), Settings(), Runner(), **kwargs) == parsed
    assert calls == [] and ledger.totals(phase="validate").rollouts == 9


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
    point = {"mean": 0.5, "std": 0.5, "trials": [{"trajectory_id": "trial", "turns": []}]}
    journal.write("seed/positive", point)
    assert SweepJournal(journal.path).rows["seed/positive"] == point
    assert json.loads(journal.path.read_text())["id"] == "seed/positive"
    write_reports(tmp_path, [{"n_steps": 3, "startable_k": [0, 1], "p0": 0,
                              "positive": [point], "neutral": [point]}], seed=0)
    assert "100.0% | PASS" in (tmp_path / "week1_stopgo_summary.md").read_text()
    assert "## trial" in (tmp_path / "audit_20_traces.md").read_text()
