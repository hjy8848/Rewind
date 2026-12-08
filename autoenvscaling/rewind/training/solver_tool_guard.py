"""Guarded wrapper for in-sandbox ``solver_model`` calls with per-episode caps and budget logging.

When B1/REWIND enables the proposer's solver self-test tool, each episode is capped at:
- at most ``REWIND_SOLVER_TOOL_MAX_CALLS`` invocations (default 2),
- at most ``REWIND_SOLVER_TOOL_MAX_N`` rollouts per call (default 4).

Each invocation appends its rollout count and wall-clock duration to ``REWIND_SOLVER_TOOL_LOG``
so the host can record GPU time into ``BudgetLedger``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.runtime import append_jsonl, load_jsonl_rows
from autoenvscaling.rewind.schemas import BudgetEvent

ENV_MAX_CALLS = "REWIND_SOLVER_TOOL_MAX_CALLS"
ENV_MAX_N = "REWIND_SOLVER_TOOL_MAX_N"
ENV_LOG_PATH = "REWIND_SOLVER_TOOL_LOG"


def _parse_requested_n(argv: Sequence[str], default_n: int) -> int:
    for idx, arg in enumerate(argv):
        if arg == "-n" and idx + 1 < len(argv):
            return int(argv[idx + 1])
        if arg.startswith("-n") and len(arg) > 2:
            return int(arg[2:])
    return default_n


def run_guarded_solver_tool(
    argv: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    delegate: Callable[[list[str]], int] | None = None,
) -> int:
    """Enforce per-episode call count and rollout-count caps before invoking ``solver_model``."""
    cfg = os.environ if env is None else env
    max_calls = int(cfg.get(ENV_MAX_CALLS, "2"))
    max_n = int(cfg.get(ENV_MAX_N, "4"))
    log_path = Path(cfg.get(ENV_LOG_PATH, "logs/solver_model/rewind_usage.jsonl"))

    prior = load_jsonl_rows(log_path, allow_truncated_tail=True)
    if len(prior) >= max_calls:
        print(json.dumps({
            "error": f"solver_model call limit reached ({len(prior)}/{max_calls} calls used in this episode)"
        }))
        return 2

    try:
        requested_n = _parse_requested_n(argv, default_n=max_n)
    except ValueError:
        print(json.dumps({"error": "invalid -n argument for solver_model"}))
        return 2
    if requested_n < 1 or requested_n > max_n:
        print(json.dumps({
            "error": f"solver_model -n={requested_n} exceeds per-call limit (1 <= n <= {max_n})"
        }))
        return 2

    # Ensure -n is explicitly capped even if caller omitted -n and Settings default > max_n.
    forwarded = list(argv)
    if not any(a == "-n" or (a.startswith("-n") and len(a) > 2) for a in forwarded):
        forwarded.extend(["-n", str(requested_n)])

    if delegate is None:
        from autoenvscaling.proposer.solver_tool import main as delegate

    started = time.monotonic()
    rc = int(delegate(forwarded))
    elapsed = max(0.0, time.monotonic() - started)
    append_jsonl(
        log_path,
        {
            "timestamp": time.time(),
            "call_index": len(prior) + 1,
            "n": requested_n,
            "wall_time_s": elapsed,
            "exit_code": rc,
        },
        fsync=True,
    )
    return rc


def summarize_solver_tool_log(log_path: Path) -> dict[str, float | int]:
    """Summarize calls, rollouts, and wall time from an episode's solver tool log."""
    rows = load_jsonl_rows(log_path, allow_truncated_tail=True)
    return {
        "calls": len(rows),
        "rollouts": sum(int(r.get("n") or 0) for r in rows),
        "wall_time_s": sum(float(r.get("wall_time_s") or 0.0) for r in rows),
    }


def record_solver_tool_budget(log_path: Path, ledger: BudgetLedger) -> dict[str, float | int]:
    """Record GPU seconds and rollouts from in-sandbox solver_model calls into BudgetLedger."""
    summary = summarize_solver_tool_log(log_path)
    if summary["calls"] > 0:
        gpu_seconds = float(summary["wall_time_s"]) * ledger.gpus
        ledger.record(BudgetEvent(
            timestamp=time.time(),
            exp_name=ledger.exp_name,
            phase="propose",
            gpu_seconds=gpu_seconds,
            rollouts=int(summary["rollouts"]),
        ))
    return summary


def main(argv: list[str] | None = None) -> int:
    return run_guarded_solver_tool(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    raise SystemExit(main())
