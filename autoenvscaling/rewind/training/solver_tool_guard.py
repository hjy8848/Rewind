#!/usr/bin/env python3
"""Guarded wrapper for in-sandbox ``solver_model`` calls with per-episode caps and budget logging.

When B1/REWIND enables the proposer's solver self-test tool, each episode is capped at:
- at most ``REWIND_SOLVER_TOOL_MAX_CALLS`` invocations (default 2),
- at most ``REWIND_SOLVER_TOOL_MAX_N`` rollouts per call (default 4).

Each invocation appends its rollout count and wall-clock duration to ``REWIND_SOLVER_TOOL_LOG``
so the host can record GPU time into ``BudgetLedger``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from autoenvscaling.rewind.ledger import BudgetLedger

ENV_MAX_CALLS = "REWIND_SOLVER_TOOL_MAX_CALLS"
ENV_MAX_N = "REWIND_SOLVER_TOOL_MAX_N"
ENV_LOG_PATH = "REWIND_SOLVER_TOOL_LOG"


USAGE_LOG = "rewind_usage.jsonl"


def run_guarded_solver_tool(
    argv: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    delegate: Callable[[list[str]], int] | None = None,
) -> int:
    """Enforce the episode's call and rollout caps before invoking solver_model."""
    import fcntl

    cfg = os.environ if env is None else env
    max_calls = int(cfg.get(ENV_MAX_CALLS, "2"))
    max_n = int(cfg.get(ENV_MAX_N, "4"))
    log_path = Path(cfg.get(ENV_LOG_PATH, f"logs/solver_model/{USAGE_LOG}"))
    parser = argparse.ArgumentParser(prog="solver_model", add_help=False)
    parser.add_argument("-n", type=int)
    args, _ = parser.parse_known_args(argv)
    n = max_n if args.n is None else args.n
    if not 1 <= n <= max_n:
        print(json.dumps({"error": "solver_model rollout limit exceeded", "max_n": max_n}))
        return 2

    forwarded = list(argv)
    if args.n is None:
        forwarded.extend(["-n", str(n)])
    if delegate is None:
        from autoenvscaling.proposer.solver_tool import main as delegate

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        calls = sum(bool(line.strip()) for line in stream)
        if calls >= max_calls:
            print(json.dumps({"error": "solver_model call limit reached", "max_calls": max_calls}))
            return 2
        started = time.monotonic()
        rc = None
        try:
            rc = int(delegate(forwarded))
            return rc
        finally:
            stream.write(json.dumps({
                "timestamp": time.time(), "call_index": calls + 1, "n": n,
                "wall_time_s": max(0.0, time.monotonic() - started), "exit_code": rc,
            }) + "\n")
            stream.flush()
            os.fsync(stream.fileno())


def summarize_solver_tool_log(log_path: Path) -> dict[str, float | int]:
    """Summarize calls, rollouts, and wall time from an episode's solver tool log."""
    from autoenvscaling.rewind.runtime import load_jsonl_rows

    rows = load_jsonl_rows(log_path, allow_truncated_tail=True)
    return {
        "calls": len(rows),
        "rollouts": sum(int(r.get("n") or 0) for r in rows),
        "wall_time_s": sum(float(r.get("wall_time_s") or 0.0) for r in rows),
    }


def record_solver_tool_budget(
    log_path: Path, ledger: BudgetLedger, *, covered_by_episode: bool = False,
) -> dict[str, float | int]:
    """Record GPU seconds and rollouts from in-sandbox solver_model calls into BudgetLedger."""
    from autoenvscaling.rewind.schemas import BudgetEvent

    summary = summarize_solver_tool_log(log_path)
    gpu_seconds = float(summary["wall_time_s"]) * ledger.gpus
    summary["gpu_seconds"] = gpu_seconds
    if summary["calls"] > 0:
        ledger.record(BudgetEvent(
            timestamp=time.time(),
            exp_name=ledger.exp_name,
            phase="propose",
            gpu_seconds=0.0 if covered_by_episode else gpu_seconds,
            solver_tool_gpu_seconds=gpu_seconds,
            rollouts=int(summary["rollouts"]),
        ))
    return summary


def main(argv: list[str] | None = None) -> int:
    from autoenvscaling.proposer.solver_tool import main as upstream

    args = sys.argv[1:] if argv is None else argv
    if not any(name in os.environ for name in (ENV_MAX_CALLS, ENV_MAX_N, ENV_LOG_PATH)):
        return upstream(args)
    return run_guarded_solver_tool(args, delegate=upstream)


if __name__ == "__main__":
    raise SystemExit(main())
