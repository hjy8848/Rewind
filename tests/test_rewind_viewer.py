"""Tests for the Rewind Viewer FastAPI backend, artifact store, demo seeder, and SSE."""

from __future__ import annotations

from fastapi.testclient import TestClient

from autoenvscaling.rewind.viewer.app import create_app
from autoenvscaling.rewind.viewer.demo import seed_demo_run


def test_viewer_demo_run_and_all_four_core_endpoints(tmp_path):
    seed_demo_run(tmp_path)
    app = create_app(tmp_path, sse_poll_interval=0.05)
    client = TestClient(app)

    assert client.get("/api/health").json()["status"] == "ok"

    runs = client.get("/api/runs").json()["runs"]
    assert len(runs) == 1
    run_id = runs[0]["run_id"]
    assert run_id == "demo-rewind"
    assert runs[0]["task_count"] == 3
    assert runs[0]["trace_count"] >= 5

    # 01 / Overview + Task Explorer + CSV preview + Oracle milestones
    overview = client.get(f"/api/runs/{run_id}/overview").json()
    assert len(overview["tasks"]) == 3
    assert overview["budget"]["total_rollouts"] > 0

    task = client.get(f"/api/runs/{run_id}/tasks/task-002-fx-ledger-v2").json()
    assert task["k_star"] == 0  # rewound from 3 -> 0 in staircase history
    assert task["initial_k_star"] == 3
    assert len(task["oracle_steps"]) == 5
    assert any(f["path"] == "instruction.md" for f in task["files"])
    assert any(f["path"] == "data/orders.csv" for f in task["files"])

    md = client.get(
        f"/api/runs/{run_id}/tasks/task-002-fx-ledger-v2/file",
        params={"path": "instruction.md"},
    ).json()
    assert md["viewer_kind"] == "markdown"
    assert "每个订单最多应用一种促销规则" in md["content"]

    csv_file = client.get(
        f"/api/runs/{run_id}/tasks/task-002-fx-ledger-v2/file",
        params={"path": "data/orders.csv"},
    ).json()
    assert csv_file["viewer_kind"] == "csv"
    assert csv_file["csv_preview"]["headers"][0] == "order_id"
    assert csv_file["csv_preview"]["total_rows"] == 6

    # Path traversal is blocked
    bad = client.get(
        f"/api/runs/{run_id}/tasks/task-002-fx-ledger-v2/file",
        params={"path": "../../run_meta.json"},
    )
    assert bad.status_code == 400

    # 02 / Agent Trace Replay (both Solver and Proposer)
    solver_trace = client.get(f"/api/runs/{run_id}/traces/t2-k3-rollout-01").json()
    assert solver_trace["role"] == "solver"
    assert solver_trace["reward"] == 0.625
    assert solver_trace["error_count"] >= 1
    assert any(e["kind"] == "thinking" for e in solver_trace["events"])
    assert any(e["kind"] == "tool_call" for e in solver_trace["events"])
    assert any(e["kind"] == "verifier" for e in solver_trace["events"])

    proposer_trace = client.get(f"/api/runs/{run_id}/traces/prop-task-002-rev0").json()
    assert proposer_trace["role"] == "proposer"
    assert proposer_trace["reward"] == 1.0

    # 03 / Task Evolution & Diff
    evo = client.get(f"/api/runs/{run_id}/evolution/task-002-fx-ledger-v2").json()
    assert [n["task_id"] for n in evo["lineage"]] == [
        "task-001-fx-ledger",
        "task-002-fx-ledger-v2",
        "task-003-fx-reconcile",
    ]
    assert evo["parent_task_id"] == "task-001-fx-ledger"
    instr_diff = next(d for d in evo["diffs"] if d["path"] == "instruction.md")
    assert instr_diff["changed"] is True
    assert "支持多种促销规则叠加" in instr_diff["original"]
    assert "每个订单最多应用一种促销规则" in instr_diff["modified"]

    # 04 / Calibration probes linked directly to Solver traces
    k3_probe = next(p for p in task["calibration"]["probes"] if p["k"] == 3)
    assert k3_probe["mean_reward"] == 0.625
    assert k3_probe["rollouts"][0]["trace_id"] == "t2-k3-rollout-01"
    assert len(task["staircase_history"]) == 11

    # 05 / Run-level aggregates for the overview and cross-run comparison
    metrics = client.get(f"/api/runs/{run_id}/metrics").json()
    assert metrics["condition"] == "rewind"
    assert metrics["curve"], "staircase history should aggregate into per-step rows"
    assert all(0 <= row["valid_fraction"] <= 1 for row in metrics["curve"])
    steps = [row["step"] for row in metrics["curve"]]
    assert steps == sorted(steps)
    assert metrics["cumulative"][-1]["rollouts"] == overview["budget"]["total_rollouts"]
    assert sum(row["initial"] for row in metrics["k_star_counts"]) == 3
    assert {e["task_id"] for e in metrics["evolved"]} >= {"task-002-fx-ledger-v2"}
    assert client.get("/api/runs/nope/metrics").status_code == 404
