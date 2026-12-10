"""Tests for REWIND experimental controls (items 1-6)."""

from __future__ import annotations

import base64
import json
import tomllib
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest

from autoenvscaling.config import Settings
from autoenvscaling.pipeline import ProposerSpec, plan_assignments
from autoenvscaling.rewind.agents import oracle_split, prefix_pi
from autoenvscaling.rewind.evaluation.heldout_runner import (
    NON_SLICEABLE,
    SLICEABLE,
    configure_heldout_contamination,
    evaluate_heldout,
    freeze_holdout,
    load_holdout_tags,
)
from autoenvscaling.rewind.evaluation.tb21_runner import (
    compare_reports,
    paired_bootstrap_ci,
)
from autoenvscaling.rewind.evaluation.tb21_runner import (
    main as tb21_main,
)
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.training.generation import (
    ProposerStreamlineConfig,
    RewindGenerationPipeline,
)
from autoenvscaling.rewind.training.prompt_builder import shared_proposer_prompt
from autoenvscaling.rewind.training.proposer_pilot import summarize_pilot_trajectories
from autoenvscaling.rewind.training.rollout_fn import RewindPool
from autoenvscaling.rewind.training.solver_tool_guard import (
    ENV_LOG_PATH,
    ENV_MAX_CALLS,
    ENV_MAX_N,
    record_solver_tool_budget,
    run_guarded_solver_tool,
)
from autoenvscaling.tasks import HarborTask
from autoenvscaling.trajectories.schema import Assignment, ProposerTrajectory
from autoenvscaling.validation.contamination import load_index


def _make_task(root: Path, task_id: str, instruction: str, solve_sh: str) -> HarborTask:
    task_dir = root / task_id
    (task_dir / "solution").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "task.toml").write_text(f"[task]\nname = '{task_id}'\n", encoding="utf-8")
    (task_dir / "instruction.md").write_text(instruction, encoding="utf-8")
    (task_dir / "solution" / "solve.sh").write_text(solve_sh, encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM python:3.12\n", encoding="utf-8")
    return HarborTask(task_dir)


@pytest.mark.parametrize("overflow", [False, True])
async def test_integrity_checks_existing_dependencies_and_all_test_files(tmp_path, overflow):
    import asyncio

    task = _make_task(tmp_path, "integrity", "Demo", "true\n")
    for name in (".git", ".venv", "node_modules", "__pycache__"):
        directory = task.path / name
        directory.mkdir()
        (directory / "test_hidden.py").write_text("ignored")
    dep = task.path / "conftest.py"
    dep.write_text("original")
    if overflow:
        for i in range(501):
            (task.path / f"existing-{i}").touch()

    class Environment:
        async def exec(self, *, command, timeout_sec, user):
            proc = await asyncio.create_subprocess_exec(
                "bash", "-c", command, cwd=task.path, stdout=asyncio.subprocess.PIPE,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
            return SimpleNamespace(return_code=proc.returncode, stdout=stdout.decode())

    env = Environment()
    before = await prefix_pi.snapshot_test_integrity(env, 10)
    assert list(before["deps"]) == ([] if overflow else ["conftest.py"])
    (task.path / "test_new_output.py").touch()
    (task.path / "node_modules" / "test_hidden.py").write_text("changed but ignored")
    await prefix_pi.verify_test_integrity(env, before, 10)

    dep.write_text("modified")
    if overflow:
        await prefix_pi.verify_test_integrity(env, before, 10)
    else:
        with pytest.raises(prefix_pi.TestIntegrityError):
            await prefix_pi.verify_test_integrity(env, before, 10)
    dep.write_text("original")
    (task.path / "tests" / "new.py").touch()
    with pytest.raises(prefix_pi.TestIntegrityError):
        await prefix_pi.verify_test_integrity(env, before, 10)


def test_unknown_positive_baseline_is_not_treated_as_zero(tmp_path):
    from autoenvscaling.rewind.oracle.step_parser import parse_task

    task = parse_task(_make_task(tmp_path, "baseline", "Demo", "true\n"))
    with pytest.raises(ValueError, match="at k=1 has not been measured"):
        task.baseline_score(1)
    assert task.baseline_score(0) == task.empty_sol_score


def test_admission_prompt_changes_only_the_calibration_paragraph():
    from autoenvscaling.proposer.prompts import build_prompt

    assignment = Assignment("a", "p", 0.5)
    inputs = {"skills": [], "settings": Settings()}
    b1 = build_prompt(assignment, **inputs)
    explicit_b1 = build_prompt(assignment, **inputs, rewind_admission=False)
    rewind = build_prompt(assignment, **inputs, rewind_admission=True)
    assert explicit_b1 == b1
    b1_before, b1_after = b1.split("\n\nCalibration: ", 1)
    rw_before, rw_after = rewind.split("\n\nCalibration: ", 1)
    b1_paragraph, b1_suffix = b1_after.split("\n\n", 1)
    rw_paragraph, rw_suffix = rw_after.split("\n\n", 1)
    assert (b1_before, b1_suffix) == (rw_before, rw_suffix)
    assert "is kept only if the" in b1_paragraph
    assert "keeps the environment if it finds a suitable start" in rw_paragraph


def test_litecoder_pool_reuses_matching_week1_parent_traces(tmp_path):
    from autoenvscaling.rewind.oracle.step_parser import parse_task
    from autoenvscaling.rewind.training.train import (
        export_prepared,
        install_week1_parent_feedback,
        prepared_tasks,
    )
    from autoenvscaling.trajectories.schema import SolverTrajectory

    records = []
    for name, model in (("parent", "org/model"), ("frozen", "org/model"), ("other", "different")):
        task = _make_task(tmp_path, name, f"Instruction for {name}", "true\n")
        parsed = parse_task(task).model_copy(update={"validated_3x": True})
        trial = SolverTrajectory(f"scan-{name}", name, model, reward=0.4)
        records.extend([
            {"id": f"{name}-hash/validated", "value": parsed.model_dump()},
            {"id": f"{name}-hash/{model}/0", "value": {
                "mean": 0.4, "task_id": name, "trials": [json.loads(trial.to_json())],
            }},
        ])
    scan = tmp_path / "sweep.jsonl"
    scan.write_text("".join(json.dumps(r) + "\n" for r in records))
    holdout = tmp_path / "heldout.json"
    holdout.write_text(json.dumps({"task_ids": ["frozen"]}))
    prepared = tmp_path / "prepared.jsonl"
    export_prepared(scan, holdout, prepared, week1_model="org/model")
    tasks = prepared_tasks(prepared, holdout)
    assert [task.task_id for task in tasks] == ["parent"]
    pool = RewindPool(tmp_path / "pool")
    entry = pool.admit(HarborTask(Path(tasks[0].task_dir)), copy=False)
    assert install_week1_parent_feedback(prepared, pool)
    assert install_week1_parent_feedback(prepared, pool)
    [trial] = pool.latest_rollout_trajectories(entry.task_id)
    assert trial.task_id == entry.task_id and trial.trajectory_id == "scan-parent"
    assert entry.latest_mean == 0.4 and entry.exposures == 0


async def test_generated_audit_includes_rewind_only_and_unmeasured_tasks(tmp_path, monkeypatch):
    from autoenvscaling.calibration.solver import SolverEndpoint
    from autoenvscaling.results import CheckResult, ValidationReport
    from autoenvscaling.rewind.oracle.step_parser import parse_task
    from autoenvscaling.rewind.reporting.generated_tasks import summarize
    from autoenvscaling.rewind.schemas import CalibrationProbe, CalibrationResult
    from autoenvscaling.rewind.training import generation

    settings = Settings(work_dir=tmp_path)
    settings.sandbox.harbor_env = "docker"
    script = "# STEP 1\ntouch a\n# STEP 2\ntouch b\n# STEP 3\ntouch c\n"
    admitted = _make_task(tmp_path, "admitted", "Admitted task", script)
    frozen = _make_task(tmp_path, "frozen", "Frozen task", script)
    contaminated = _make_task(tmp_path, "contaminated", "Overlaps a held-out task", script)
    ledger = BudgetLedger(tmp_path / "ledger.jsonl", "audit", 1)
    added = []
    bridge = SimpleNamespace(
        mode="rewind", condition="rewind", pool=None, ledger=ledger, policy_version=lambda: 2,
        add_task=lambda *args, **kwargs: added.append(args[0]),
    )

    async def verify(task, *args, **kwargs):
        return parse_task(task).model_copy(update={"prefix_empty_scores": {1: 0.0}})

    async def check_contamination(task, settings, *, checks):
        assert checks == ("contamination",)
        return ValidationReport(task.task_id, [CheckResult("contamination", task != contaminated)])

    async def calibrate(task, *args, **kwargs):
        return CalibrationResult(
            task_id=task.task_id, mode="rewind", admitted=True, k_star=1, p0_mean=0.0,
            total_cal_rollouts=12, would_b1_admit=False, api_cost_usd=0.3, policy_version=2,
            probes=[
                CalibrationProbe(k=0, n_rollouts=4, rewards=[0.0] * 4, mean_reward=0.0, variance=0.0),
                CalibrationProbe(k=1, n_rollouts=8, rewards=[0.0, 1.0] * 4,
                                 mean_reward=0.5, variance=0.25),
            ],
        )

    monkeypatch.setattr(generation, "validate_task", verify)
    monkeypatch.setattr(generation, "validate", check_contamination)
    monkeypatch.setattr(generation, "calibrate", calibrate)
    pipeline = generation.generation_factory(
        settings=settings, bridge=bridge, runner=None, out=tmp_path, neutral=False,
        base_turns=40, held_out={"frozen"}, concurrency=1,
    )(ProposerSpec("pi", "test", base_url="http://unused.test/v1"),
      SolverEndpoint("http://unused.test/v1", "solver"))
    for task in (admitted, frozen, contaminated):
        await pipeline.score(ProposerTrajectory(
            task.task_id, Assignment("a", "parent", 0.5), "test", "pi",
            task_dir=str(task.path), usage={"cost_usd": 0.1},
        ))

    assert added == [admitted.digest()]
    audit = tmp_path / "generated_task_audit.jsonl"
    row, skipped, rejected = [json.loads(line) for line in audit.read_text().splitlines()]
    assert (row["would_b1_admit"], row["k_star"], row["oracle_steps"]) == (False, 1, 3)
    assert row["api_cost_usd"] == pytest.approx(0.4)
    assert skipped["would_b1_admit"] is None and skipped["k_star"] is None
    assert rejected["validation_passed"] is False and rejected["admitted"] is None
    report = summarize([audit])["rewind"]
    assert report["generated"] == 3 and report["b1_measured"] == 1
    assert report["admitted"] == 1 and report["would_b1_admit"] == 0


# ---- Item 1: persist_state=False & no step-count requirement in proposer prompt ----------------

def test_base_config_disables_persist_state_and_prompt_omits_step_count():
    base = tomllib.loads(Path("cmd/rewind/base.toml").read_text(encoding="utf-8"))
    cfg = ProposerStreamlineConfig.from_dict(base.get("proposer"))
    assert cfg.persist_state is False
    assert cfg.solver_tool_max_calls == 2
    assert cfg.solver_tool_max_n == 4

    prompt = shared_proposer_prompt("Base instructions.", max_turns=40)
    assert "3–10" not in prompt
    assert "3-10" not in prompt
    assert "# STEP N: title" in prompt


@pytest.mark.parametrize("rewind_admission", [False, True])
async def test_generated_authoring_prompt_omits_rubric(rewind_admission):
    from autoenvscaling.calibration.feedback import revision_feedback
    from autoenvscaling.proposer.prompts import build_prompt
    from autoenvscaling.results import CONTAMINATION, CheckResult, ValidationReport
    from autoenvscaling.rewind.training.generation import SharedEpisodeRunner

    class Sandbox:
        async def read_file(self, path):
            if Path(path).parent.name == "auto_env_scaling":
                return Path("skills/auto_env_scaling/SKILL.md").read_bytes()
            return b"Build a Harbor task."

    settings = Settings()
    runner = SharedEpisodeRunner(settings, backend=object(), rewind_admission=rewind_admission)
    feedback = revision_feedback(ValidationReport("t", [CheckResult(CONTAMINATION, False)]))
    prompt = build_prompt(Assignment("a", "parent", 0.5), settings=settings,
                          skills=await runner._read_skills(Sandbox()), feedback=feedback,
                          **runner.prompt_options())
    assert "rubric" not in prompt and "harbor check" not in prompt
    assert "13-gram" in prompt and "empty solution" in prompt


async def test_rewind_pipeline_skips_save_and_restore_persistent(tmp_path, monkeypatch):
    from autoenvscaling import pipeline as upstream_pipeline
    from autoenvscaling.proposer import workspace as ws_mod
    from autoenvscaling.results import CalibrationReport, CheckResult, ValidationReport

    save_calls = []
    restore_calls = []
    monkeypatch.setattr(upstream_pipeline, "save_persistent", lambda *a, **kw: save_calls.append(a))
    monkeypatch.setattr(
        ws_mod.ProposerWorkspace,
        "restore_persistent",
        lambda self, *a, **kw: restore_calls.append(a),
    )

    out_dir = tmp_path / "rounds"
    # Pre-populate state_dir with stale memory/tools that must NOT be restored.
    stale_mem = out_dir / upstream_pipeline.STATE_DIR / "memory" / "stale.md"
    stale_mem.parent.mkdir(parents=True)
    stale_mem.write_text("do not leak across rounds", encoding="utf-8")

    task = _make_task(tmp_path / "out", "gen-1", "Solve task.", "# STEP 1\necho hi\n")

    async def fake_episode(assignment, **kwargs):
        ws_dir = Path(kwargs["workspace_dir"])
        assert not (ws_dir / "memory" / "stale.md").exists()
        return ProposerTrajectory(
            trajectory_id="t-1", assignment=assignment, model="m", harness="pi",
            task_dir=str(task.path), wall_time_s=1.0,
        )

    async def fake_validate(t, settings):
        return ValidationReport(t.task_id, [CheckResult("ok", True, "")])

    async def fake_calibrate(t, solver, settings):
        return CalibrationReport(t.task_id, rewards=[0.0, 1.0, 0.0, 1.0])

    def clean_workspace(workspace_dir, pool, assignments, include_solver_rollouts, state_dir=None):
        return upstream_pipeline.build_workspace(
            workspace_dir, pool, assignments, include_solver_rollouts, state_dir=None,
        )

    pool = RewindPool(tmp_path / "pool")
    pipe = RewindGenerationPipeline(
        Settings(work_dir=tmp_path),
        proposer=ProposerSpec("pi", "m"),
        solver=SimpleNamespace(base_url="http://s", model="s"),
        out_dir=out_dir,
        pool=pool,
        episode_fn=fake_episode,
        validate_fn=fake_validate,
        calibrate_fn=fake_calibrate,
        workspace_fn=clean_workspace,
        persist_state=False,
    )
    assignment = Assignment("a-1", "seed-1", 0.5)
    await pipe.run_round([assignment], episodes_per_assignment=1, round_id="r-1", step=1)
    assert save_calls == []
    assert restore_calls == []


# ---- Item 2: 13-gram contamination (TB 2.1 + frozen holdout) & holdout excluded from parents ---

def test_contamination_checks_both_tb21_and_frozen_holdout_and_excludes_parents(tmp_path):
    tb21_dir = tmp_path / "tb21"
    dataset_dir = tmp_path / "seeds"
    tb21_text = (
        "implement a deterministic distributed lock service using etcd leases with automatic "
        "fencing token validation and snapshot recovery"
    )
    holdout_text = (
        "configure a custom nftables egress firewall rule set blocking arbitrary outbound "
        "connections while allowing verified dns queries"
    )
    train_text = "build a simple csv parser that outputs json summary rows"

    _make_task(tb21_dir, "tb21-lock", tb21_text, "# STEP 1\necho 1\n")
    _make_task(dataset_dir, "heldout-fw", holdout_text, "# STEP 1\necho 1\n# STEP 2\necho 2\n# STEP 3\necho 3\n")
    train_task = _make_task(dataset_dir, "train-csv", train_text, "# STEP 1\necho 1\n# STEP 2\necho 2\n# STEP 3\necho 3\n")

    scan = tmp_path / "scan.jsonl"
    scan.write_text(json.dumps({"task_id": "heldout-fw", "k": 0, "mean": 0.0}) + "\n", encoding="utf-8")
    holdout_file = tmp_path / "holdout.json"
    freeze_holdout(scan, holdout_file, dataset=dataset_dir)

    settings = Settings(work_dir=tmp_path)
    settings.validation.heldout_dataset = str(tb21_dir)
    combined = configure_heldout_contamination(
        settings,
        holdout=holdout_file,
        dataset_dirs=[dataset_dir],
        dest_dir=tmp_path / "contamination" / "frozen-holdout",
    )
    assert str(tb21_dir) in combined
    assert "frozen-holdout" in combined

    index = load_index(combined, tmp_path / "cache", n=13)
    assert index.matches(tb21_text)
    assert index.matches(holdout_text)
    assert not index.matches(train_text)

    # Holdout task can NEVER enter RewindPool or parent assignments.
    pool = RewindPool(tmp_path / "pool")
    pool.held_out = {"heldout-fw"}
    with pytest.raises(ValueError, match="held-out task"):
        pool.admit(HarborTask(dataset_dir / "heldout-fw"), source="seed", copy=False)

    train_entry = pool.admit(train_task, source="seed", copy=False)
    # Even if a held-out entry was injected directly into pool.entries (by name OR digest),
    # active() and plan_assignments() exclude it.
    from autoenvscaling.pool import PoolEntry
    pool.entries["heldout-fw"] = PoolEntry(
        task_id="heldout-fw", task_dir=str(dataset_dir / "heldout-fw"), source="seed",
    )
    pool.entries["deadbeef12345678"] = PoolEntry(
        task_id="deadbeef12345678", task_dir=str(dataset_dir / "heldout-fw"), source="seed",
    )
    assert [e.task_id for e in pool.active()] == [train_entry.task_id]
    assignments = plan_assignments(pool, [], 5, round_id="r-1", rng=Random(0), solver_feedback=False)
    assert assignments and all(a.parent_task_id == train_entry.task_id for a in assignments)


# ---- Item 3: Prefix test-integrity check -------------------------------------------------------

async def test_oracle_split_rejects_prefix_that_modifies_tests(tmp_path, monkeypatch):
    snapshots = iter(["DIR:/tests:1\nFILE:/tests/test.sh:aaa", "DIR:/tests:1\nFILE:/tests/test.sh:bbb"])
    executed = []

    async def fake_snapshot(env, timeout):
        return next(snapshots)

    async def fake_exec(env, encoded, diagnostics, label, timeout):
        executed.append(label)
        return True

    monkeypatch.setattr(oracle_split, "snapshot_test_integrity", fake_snapshot)
    monkeypatch.setattr(prefix_pi, "snapshot_test_integrity", fake_snapshot)

    async def fake_verify(env, before, timeout):
        after = await fake_snapshot(env, timeout)
        if after != before:
            raise prefix_pi.TestIntegrityError("modified")

    monkeypatch.setattr(oracle_split, "verify_test_integrity", fake_verify)
    monkeypatch.setattr(oracle_split, "execute_script", fake_exec)

    prefix_b64 = base64.b64encode(b"echo p\n").decode("ascii")
    suffix_b64 = base64.b64encode(b"echo s\n").decode("ascii")
    logs = tmp_path / "trial" / "agent"
    logs.mkdir(parents=True)

    agent = oracle_split.OracleSplitAgent(
        logs_dir=logs, mode="suffix", k=1, prefix_b64=prefix_b64, suffix_b64=suffix_b64,
    )
    await agent.run("inst", object(), None)
    diag = logs.parent / "rewind"
    assert (diag / "rewind-test-integrity-failed").is_file()
    assert not (diag / "rewind-prefix-ok").exists()
    assert executed == ["prefix"]  # suffix never ran


async def test_oracle_split_supports_prefix_mode_when_tests_intact(tmp_path, monkeypatch):
    executed = []

    async def fake_snapshot(env, timeout):
        return "ABSENT:/tests"

    async def fake_verify(env, before, timeout):
        assert before == "ABSENT:/tests"

    async def fake_exec(env, encoded, diagnostics, label, timeout):
        executed.append(label)
        return True

    monkeypatch.setattr(oracle_split, "snapshot_test_integrity", fake_snapshot)
    monkeypatch.setattr(oracle_split, "verify_test_integrity", fake_verify)
    monkeypatch.setattr(oracle_split, "execute_script", fake_exec)

    prefix_b64 = base64.b64encode(b"echo p\n").decode("ascii")
    logs = tmp_path / "trial2" / "agent"
    logs.mkdir(parents=True)
    agent = oracle_split.OracleSplitAgent(logs_dir=logs, mode="prefix", k=1, prefix_b64=prefix_b64)
    await agent.run("inst", object(), None)
    assert (logs.parent / "rewind" / "rewind-prefix-ok").is_file()
    assert executed == ["prefix"]


# ---- Item 4 & 5: Holdout sliceable tags, grouped reporting, paired bootstrap 10000 CI ----------

async def test_holdout_tagging_grouped_eval_and_paired_bootstrap_ci(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    _make_task(dataset, "t-slice-1", "i1", "# STEP 1\na\n# STEP 2\nb\n# STEP 3\nc\n")
    _make_task(dataset, "t-slice-2", "i2", "# STEP 1\na\n# STEP 2\nb\n# STEP 3\nc\n# STEP 4\nd\n")
    _make_task(dataset, "t-nonslice-1", "i3", "# STEP 1\na\n# STEP 2\nb\n")

    scan = tmp_path / "scan.jsonl"
    scan.write_text(
        "\n".join(json.dumps({"task_id": tid, "k": 0, "mean": 0.0})
                  for tid in ("t-slice-1", "t-slice-2", "t-nonslice-1")) + "\n",
        encoding="utf-8",
    )
    holdout = tmp_path / "holdout.json"
    freeze_holdout(scan, holdout, dataset=dataset)
    tags = load_holdout_tags(holdout)
    assert tags == {
        "t-slice-1": SLICEABLE,
        "t-slice-2": SLICEABLE,
        "t-nonslice-1": NON_SLICEABLE,
    }

    async def fake_eval(settings, **kwargs):
        return {
            "tasks": [
                {"task_id": "t-slice-1", "mean": 0.8, "rewards": [0.8]},
                {"task_id": "t-slice-2", "mean": 0.6, "rewards": [0.6]},
                {"task_id": "t-nonslice-1", "mean": 0.2, "rewards": [0.2]},
            ],
            "n_attempts_scored": 3,
            "n_infra_errors": 0,
            "n_verifier_broken": 0,
        }

    from autoenvscaling.evals.terminal_bench import EvalSettings
    from autoenvscaling.rewind.evaluation import heldout_runner
    monkeypatch.setattr(heldout_runner, "evaluate", fake_eval)
    rw_report = await evaluate_heldout(
        EvalSettings(),
        dataset=dataset, holdout=holdout, repeats=1, seed=0,
    )
    assert rw_report["grouped_scores"][SLICEABLE]["mean"] == pytest.approx(0.7)
    assert rw_report["grouped_scores"][NON_SLICEABLE]["mean"] == pytest.approx(0.2)

    b1_report = {
        "tasks": [
            {"task_id": "t-slice-1", "mean": 0.3, "rewards": [0.3], "slice_tag": SLICEABLE},
            {"task_id": "t-slice-2", "mean": 0.2, "rewards": [0.2], "slice_tag": SLICEABLE},
            {"task_id": "t-nonslice-1", "mean": 0.2, "rewards": [0.2], "slice_tag": NON_SLICEABLE},
        ]
    }
    cmp = compare_reports(rw_report, b1_report, seed=42, samples=10000)
    assert cmp["overall"]["samples"] == 10000
    assert cmp["overall"]["n_paired"] == 3
    assert cmp["overall"]["diff_mean"] == pytest.approx((0.5 + 0.4 + 0.0) / 3)
    assert cmp["grouped"][SLICEABLE]["diff_mean"] == pytest.approx(0.45)
    assert cmp["grouped"][SLICEABLE]["ci95"][0] > 0.0
    assert cmp["grouped"][NON_SLICEABLE]["diff_mean"] == pytest.approx(0.0)

    # Also test CLI entrypoint.
    rw_path = tmp_path / "rw.json"
    b1_path = tmp_path / "b1.json"
    out_path = tmp_path / "cmp.json"
    rw_path.write_text(json.dumps(rw_report), encoding="utf-8")
    b1_path.write_text(json.dumps(b1_report), encoding="utf-8")
    assert tb21_main(["--compare-rewind", str(rw_path), "--compare-b1", str(b1_path),
                      "--samples", "10000", "--out", str(out_path)]) == 0
    cli_cmp = json.loads(out_path.read_text(encoding="utf-8"))
    assert cli_cmp["overall"]["samples"] == 10000
    assert paired_bootstrap_ci({}, {}, samples=10000)["n_paired"] == 0


# ---- Item 6: B1 pilot configs, solver tool guard, GPU ledger accounting, pilot stats -----------

def test_pilot_configs_solver_tool_guard_and_summary(tmp_path):
    off_cfg = tomllib.loads(Path("cmd/rewind/pilot_b1_solver_off.toml").read_text(encoding="utf-8"))
    on_cfg = tomllib.loads(Path("cmd/rewind/pilot_b1_solver_on.toml").read_text(encoding="utf-8"))
    assert off_cfg["proposer"]["disable_solver_tool"] is True
    assert off_cfg["proposer"]["persist_state"] is False
    assert on_cfg["proposer"]["disable_solver_tool"] is False
    assert on_cfg["proposer"]["solver_tool_max_calls"] == 2
    assert on_cfg["proposer"]["solver_tool_max_n"] == 4
    assert on_cfg["proposer"]["persist_state"] is False

    log_path = tmp_path / "solver_tool.jsonl"
    env = {ENV_MAX_CALLS: "2", ENV_MAX_N: "4", ENV_LOG_PATH: str(log_path)}
    seen = []

    def fake_delegate(argv: list[str]) -> int:
        seen.append(argv)
        return 0

    # Rejects n > 4.
    assert run_guarded_solver_tool(["task", "-n", "5"], env=env, delegate=fake_delegate) == 2
    assert seen == []

    # Allows up to 2 calls with n <= 4.
    assert run_guarded_solver_tool(["task", "-n", "4"], env=env, delegate=fake_delegate) == 0
    assert run_guarded_solver_tool(["task"], env=env, delegate=fake_delegate) == 0
    assert seen == [["task", "-n", "4"], ["task", "-n", "4"]]

    # Rejects 3rd call.
    assert run_guarded_solver_tool(["task", "-n", "2"], env=env, delegate=fake_delegate) == 2

    # Record into BudgetLedger.
    ledger = BudgetLedger(tmp_path / "ledger.jsonl", "pilot", 10.0, gpus=4)
    summary = record_solver_tool_budget(log_path, ledger)
    assert summary["calls"] == 2 and summary["rollouts"] == 8
    assert ledger.totals(phase="propose").rollouts == 8

    # Summarize pilot trajectories neutrally.
    a = Assignment("a1", "p1", 0.5)
    trajs = [
        ProposerTrajectory(
            "a1-s000-r0", a, "m", "pi", wall_time_s=100.0,
            validation={"passed": True}, calibration={"passed": True},
            usage={"cost_usd": 0.25, "prompt_tokens": 1000, "completion_tokens": 200},
        ),
        ProposerTrajectory(
            "a2-s000-r0", a, "m", "pi", wall_time_s=2700.0,
            validation={"passed": False}, calibration=None,
            usage={"cost_usd": 0.50, "error": "timeout"},
        ),
    ]
    report = summarize_pilot_trajectories(trajs, timeout_s=2700.0, ledger=ledger, solver_tool_stats=[summary])
    assert report["n_episodes"] == 2
    assert report["admission_rate"] == pytest.approx(0.5)
    assert report["timeout_rate"] == pytest.approx(0.5)
    assert report["api_cost_usd"]["total"] == pytest.approx(0.75)
    assert report["solver_tool"]["calls"] == 2


async def test_docker_task_service_serves_validate_and_solve_and_networked_backend(tmp_path, monkeypatch):
    import asyncio

    from autoenvscaling.calibration.solver import SolverEndpoint
    from autoenvscaling.results import CheckResult, ValidationReport
    from autoenvscaling.rewind.training import docker_task_service as dts
    from autoenvscaling.rewind.training.generation import NetworkedDockerBackend
    from autoenvscaling.sandbox.base import SandboxSpec
    from autoenvscaling.sandbox.task_service import request_trial
    from autoenvscaling.trajectories.schema import SolverTrajectory

    # 1) NetworkedDockerBackend injects --network right after `docker run`.
    backend = NetworkedDockerBackend(network="rewind-net", docker="docker", host_env={})
    argv, _ = backend.run_argv(SandboxSpec(image="img:latest"), "ctr-1")
    assert argv[1:4] == ["run", "--network", "rewind-net"]

    # 2) DockerTaskService serves both /tools/validate and /tools/solve over HTTP.
    task = _make_task(tmp_path / "src", "demo-task", "Solve it.", "# STEP 1\necho ok\n")
    validations = []

    async def fake_validate(t, settings, *, checks, runner):
        validations.append(t.digest())
        return ValidationReport(t.task_id, [
            CheckResult("reference_solution", True, "ok", {"reward": 1.0}),
            CheckResult("empty_solution", True, "ok", {"reward": 0.0}),
        ])

    async def fake_run_solver(t, solver, *, n, harbor_env, hints, runner):
        assert harbor_env == "docker" and n == 2
        return [
            SolverTrajectory(f"tr-{i}", t.task_id, solver.model, reward=float(i % 2))
            for i in range(n)
        ]

    monkeypatch.setattr(dts, "validate", fake_validate)
    monkeypatch.setattr(dts, "run_solver", fake_run_solver)

    solver = SolverEndpoint("http://solver.test/v1", "dashscope/qwen3.5-35b-a3b", public_network=True)
    service = dts.DockerTaskService(
        tmp_path / "svc", Settings(work_dir=tmp_path),
        solver=solver, bind_host="127.0.0.1", advertise_host="127.0.0.1",
        runner_factory=lambda jobs_dir: object(),
    )
    async with service:
        val_resp = await asyncio.to_thread(request_trial, service.endpoint, task.path, kind="validate")
        assert val_resp["passed"] is True
        assert val_resp["checks"][0]["name"] == "reference_solution"
        empty = await asyncio.to_thread(request_trial, service.endpoint, task.path, kind="validate", only="empty")
        assert [check["name"] for check in empty["checks"]] == ["empty_solution"]
        assert len(validations) == 1

        solve_resp = await asyncio.to_thread(request_trial, service.endpoint, task.path, kind="solve", n=2)
        assert solve_resp["attempts_with_reward"] == 2
        assert solve_resp["rewards"] == [0.0, 1.0]
