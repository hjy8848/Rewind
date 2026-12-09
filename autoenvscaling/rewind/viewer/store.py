"""Filesystem-backed loader for real REWIND and AutoEnvScaling experiment artifacts."""

from __future__ import annotations

import csv
import io
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autoenvscaling.rewind.oracle.step_parser import parse_steps
from autoenvscaling.rewind.runtime import load_jsonl_rows

_TEXT_EXTENSIONS = {
    ".py", ".sh", ".bash", ".zsh", ".js", ".ts", ".tsx", ".jsx", ".json", ".jsonl",
    ".toml", ".yaml", ".yml", ".md", ".txt", ".csv", ".tsv", ".sql", ".c", ".cpp",
    ".h", ".hpp", ".rs", ".go", ".java", ".rb", ".dockerfile", ".ini", ".cfg", ".env",
    ".xml", ".html", ".css", ".makefile",
}
_LANG_BY_EXT = {
    ".py": "python",
    ".sh": "shell",
    ".bash": "shell",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".json": "json",
    ".jsonl": "json",
    ".toml": "ini",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".md": "markdown",
    ".csv": "plaintext",
    ".sql": "sql",
    ".c": "c",
    ".cpp": "cpp",
    ".rs": "rust",
    ".go": "go",
    ".html": "html",
    ".css": "css",
    ".xml": "xml",
}
_ERROR_LINE_RE = re.compile(
    r"(?:^|\b)(?:error|exception|traceback|failed|assertionerror|exit code [1-9]|"
    r"permission denied|command not found|no such file|syntaxerror|typeerror|valueerror)\b",
    re.IGNORECASE,
)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_MAX_FILE_BYTES = 512 * 1024


def _safe_resolve(root: Path, relative: str) -> Path:
    root_resolved = root.resolve()
    candidate = (root_resolved / relative).resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError("path escapes task directory")
    return candidate


def _detect_language(path: Path) -> str:
    if path.name.lower() == "dockerfile":
        return "dockerfile"
    if path.name.lower() == "makefile":
        return "makefile"
    return _LANG_BY_EXT.get(path.suffix.lower(), "plaintext")


def _categorize_file(rel: str) -> str:
    lower = rel.lower()
    if lower == "instruction.md":
        return "instruction"
    if lower.startswith("solution/") or lower.endswith("solve.sh"):
        return "oracle"
    if lower.startswith("tests/") or "test" in lower:
        return "tests"
    if lower.startswith("environment/") or lower in {"task.toml", "dockerfile"}:
        return "environment"
    if lower.startswith("data/") or lower.endswith((".csv", ".tsv", ".json", ".jsonl")):
        return "data"
    return "other"


def _looks_like_error(text: str) -> bool:
    return bool(text and _ERROR_LINE_RE.search(text))


def _normalize_turns(turns: list[dict[str, Any]], verifier_output: str = "",
                     tests_passed: int = 0, tests_total: int = 0,
                     reward: float | None = None) -> list[dict[str, Any]]:
    """Convert raw Turn dicts into structured documentary timeline events."""
    events: list[dict[str, Any]] = []
    tool_names: dict[str, str] = {}
    step_no = 0

    for idx, turn in enumerate(turns):
        role = turn.get("role", "assistant")
        content = turn.get("content") or ""
        tool_calls = turn.get("tool_calls") or []
        tool_call_id = turn.get("tool_call_id")

        if role == "system":
            continue

        if role == "user":
            step_no += 1
            events.append({
                "index": step_no,
                "kind": "user",
                "title": "Task Prompt" if idx <= 1 else "Feedback",
                "content": content,
                "is_error": False,
            })
            continue

        if role == "assistant":
            think_parts = _THINK_RE.findall(content)
            visible = _THINK_RE.sub("", content).strip()
            thinking = "\n\n".join(part.strip() for part in think_parts if part.strip())

            if thinking:
                step_no += 1
                events.append({
                    "index": step_no,
                    "kind": "thinking",
                    "title": "Reasoning",
                    "content": thinking,
                    "is_error": False,
                })

            if visible:
                step_no += 1
                events.append({
                    "index": step_no,
                    "kind": "assistant",
                    "title": "Assistant",
                    "content": visible,
                    "is_error": False,
                })

            for call in tool_calls:
                step_no += 1
                fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                name = call.get("name") or fn.get("name") or "tool"
                raw_args = call.get("arguments")
                if raw_args is None:
                    raw_args = fn.get("arguments")
                args: Any = raw_args
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        args = raw_args
                call_id = call.get("id") or f"call-{step_no}"
                tool_names[call_id] = name
                command = None
                if isinstance(args, dict):
                    command = args.get("command") or args.get("cmd")
                title = f"{name}"
                if isinstance(command, str) and command.strip():
                    first_line = command.strip().splitlines()[0][:72]
                    title = f"{name} · {first_line}"
                events.append({
                    "index": step_no,
                    "kind": "tool_call",
                    "title": title,
                    "tool_name": name,
                    "tool_call_id": call_id,
                    "command": command,
                    "arguments": args,
                    "content": command if isinstance(command, str) else json.dumps(
                        args, ensure_ascii=False, indent=2
                    ) if args is not None else "",
                    "is_error": False,
                })
            continue

        if role == "tool":
            step_no += 1
            name = turn.get("name") or tool_names.get(tool_call_id or "", "tool")
            is_err = _looks_like_error(content)
            events.append({
                "index": step_no,
                "kind": "tool_result",
                "title": f"{name} output",
                "tool_name": name,
                "tool_call_id": tool_call_id,
                "content": content,
                "is_error": is_err,
            })

    if verifier_output or tests_total > 0 or reward is not None:
        step_no += 1
        passed_all = reward is not None and reward >= 1.0
        is_err = (reward is not None and reward < 1.0) or _looks_like_error(verifier_output)
        summary = (
            f"Verifier · {tests_passed}/{tests_total} tests passed"
            if tests_total > 0
            else f"Verifier · reward {reward:.3f}" if reward is not None
            else "Verifier output"
        )
        events.append({
            "index": step_no,
            "kind": "verifier",
            "title": summary,
            "content": verifier_output or ("All verifier checks passed." if passed_all else ""),
            "tests_passed": tests_passed,
            "tests_total": tests_total,
            "reward": reward,
            "is_error": is_err and not passed_all,
        })

    return events


@dataclass
class _RunCache:
    signature: tuple[tuple[str, int, int], ...]
    payload: dict[str, Any]


class RunStore:
    """Read-only indexer over a runs directory containing REWIND experiment outputs."""

    def __init__(self, runs_dir: Path):
        self.runs_dir = Path(runs_dir).resolve()
        self._cache: dict[str, _RunCache] = {}

    def _run_dir(self, run_id: str) -> Path:
        candidate = _safe_resolve(self.runs_dir, run_id)
        if not candidate.is_dir():
            raise KeyError(f"unknown run: {run_id}")
        return candidate

    def _is_run_dir(self, path: Path) -> bool:
        if not path.is_dir() or path.name.startswith("."):
            return False
        markers = (
            "run_meta.json",
            "calibration.jsonl",
            "rollout_groups.jsonl",
            "sweep.jsonl",
            "budget_ledger.jsonl",
            "pool",
            "proposer_trajectories.jsonl",
        )
        return any((path / marker).exists() for marker in markers)

    def _run_signature(self, run_dir: Path) -> tuple[tuple[str, int, int], ...]:
        watched: list[Path] = []
        for rel in (
            "run_meta.json",
            "calibration.jsonl",
            "rollout_groups.jsonl",
            "generated_tasks.jsonl",
            "sweep.jsonl",
            "budget_ledger.jsonl",
            "efficiency.jsonl",
            "proposer_trajectories.jsonl",
            "pool/pool.jsonl",
            "pool/events.jsonl",
        ):
            p = run_dir / rel
            if p.is_file():
                watched.append(p)
        rollouts_dir = run_dir / "pool" / "rollouts"
        if rollouts_dir.is_dir():
            watched.extend(sorted(rollouts_dir.glob("*.jsonl")))
        rounds_dir = run_dir / "rounds"
        if rounds_dir.is_dir():
            watched.extend(sorted(rounds_dir.glob("**/proposer_trajectories.jsonl")))
        sig = []
        for p in watched:
            try:
                st = p.stat()
                sig.append((str(p.relative_to(run_dir)), st.st_mtime_ns, st.st_size))
            except OSError:
                continue
        return tuple(sig)

    def list_runs(self) -> list[dict[str, Any]]:
        if not self.runs_dir.is_dir():
            return []
        runs = []
        for child in sorted(self.runs_dir.iterdir()):
            if not self._is_run_dir(child):
                continue
            data = self._load_run(child.name)
            meta = data["meta"]
            budget = data["budget"]
            runs.append({
                "run_id": child.name,
                "condition": meta.get("condition") or child.name,
                "backend": meta.get("backend") or meta.get("configuration", {}).get("sandbox", {}).get(
                    "harbor_env", "unknown"
                ),
                "git_commit": (meta.get("git_commit") or "")[:8],
                "task_count": len(data["tasks"]),
                "trace_count": len(data["traces"]),
                "gpu_hours": round(budget["total_gpu_hours"], 3),
                "total_rollouts": budget["total_rollouts"],
                "api_cost_usd": round(budget["total_api_cost_usd"], 4),
            })
        return runs

    def get_signature(self, run_id: str) -> tuple[tuple[str, int, int], ...]:
        return self._run_signature(self._run_dir(run_id))

    def _load_run(self, run_id: str) -> dict[str, Any]:
        run_dir = self._run_dir(run_id)
        sig = self._run_signature(run_dir)
        cached = self._cache.get(run_id)
        if cached is not None and cached.signature == sig:
            return cached.payload
        payload = self._parse_run(run_dir, run_id)
        self._cache[run_id] = _RunCache(signature=sig, payload=payload)
        return payload

    def _resolve_task_path(self, run_dir: Path, raw_dir: str | None) -> Path | None:
        if not raw_dir:
            return None
        candidate = Path(raw_dir)
        if candidate.is_dir():
            return candidate.resolve()
        for base in (run_dir, run_dir / "pool", self.runs_dir, self.runs_dir.parent):
            joined = (base / raw_dir).resolve()
            if joined.is_dir():
                return joined
        return None

    def _parse_run(self, run_dir: Path, run_id: str) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        meta_path = run_dir / "run_meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}

        tasks: dict[str, dict[str, Any]] = {}
        traces: dict[str, dict[str, Any]] = {}
        task_traces: dict[str, list[str]] = defaultdict(list)

        def ensure_task(task_id: str) -> dict[str, Any]:
            if task_id not in tasks:
                tasks[task_id] = {
                    "task_id": task_id,
                    "title": task_id,
                    "task_dir": None,
                    "status": "active",
                    "source": "rewind",
                    "parent_task_id": None,
                    "assignment_id": None,
                    "trajectory_id": None,
                    "task_category": "unknown",
                    "n_steps": 0,
                    "startable_k": [0],
                    "sliceable": False,
                    "k_star": 0,
                    "initial_k_star": 0,
                    "p0_mean": None,
                    "latest_mean": None,
                    "calibration": None,
                    "staircase": None,
                    "staircase_history": [],
                    "reviews": [],
                    "proposer_rationale": None,
                }
            return tasks[task_id]

        # 1. Pool entries
        pool_path = run_dir / "pool" / "pool.jsonl"
        for row in load_jsonl_rows(pool_path, allow_truncated_tail=True):
            tid = row.get("task_id")
            if not tid:
                continue
            item = ensure_task(tid)
            resolved = self._resolve_task_path(run_dir, row.get("task_dir"))
            if resolved:
                item["task_dir"] = str(resolved)
            item["status"] = row.get("status", item["status"])
            item["source"] = row.get("source", item["source"])
            item["parent_task_id"] = row.get("parent_task_id") or item["parent_task_id"]
            item["assignment_id"] = row.get("assignment_id") or item["assignment_id"]
            item["trajectory_id"] = row.get("trajectory_id") or item["trajectory_id"]
            item["reviews"] = row.get("reviews") or item["reviews"]
            cal = row.get("calibration")
            if isinstance(cal, dict):
                if "probes" in cal:
                    item["calibration"] = cal
                    item["k_star"] = cal.get("k_star") if cal.get("k_star") is not None else item["k_star"]
                    item["initial_k_star"] = item["k_star"]
                    item["p0_mean"] = cal.get("p0_mean", item["p0_mean"])
                elif "mean" in cal:
                    item["latest_mean"] = cal.get("mean")
            if item["reviews"]:
                item["latest_mean"] = item["reviews"][-1].get("mean", item["latest_mean"])

        # 2. Generated tasks
        for row in load_jsonl_rows(run_dir / "generated_tasks.jsonl", allow_truncated_tail=True):
            tid = row.get("entry_id") or (row.get("task") or {}).get("task_id")
            if not tid:
                continue
            item = ensure_task(tid)
            parsed = row.get("task") or {}
            resolved = self._resolve_task_path(run_dir, parsed.get("task_dir"))
            if resolved:
                item["task_dir"] = str(resolved)
            item["n_steps"] = parsed.get("n_steps", item["n_steps"])
            item["startable_k"] = parsed.get("startable_k", item["startable_k"])
            item["sliceable"] = parsed.get("sliceable", item["sliceable"])
            item["task_category"] = parsed.get("task_category", item["task_category"])
            if row.get("calibration"):
                cal = row["calibration"]
                item["calibration"] = cal
                if cal.get("k_star") is not None:
                    item["k_star"] = cal["k_star"]
                    item["initial_k_star"] = cal["k_star"]
                item["p0_mean"] = cal.get("p0_mean", item["p0_mean"])

        # 3. Calibration results
        for row in load_jsonl_rows(run_dir / "calibration.jsonl", allow_truncated_tail=True):
            tid = row.get("task_id")
            if not tid:
                continue
            item = ensure_task(tid)
            item["calibration"] = row
            if row.get("k_star") is not None:
                item["k_star"] = row["k_star"]
                item["initial_k_star"] = row["k_star"]
            item["p0_mean"] = row.get("p0_mean", item["p0_mean"])
            probes = row.get("probes") or []
            if probes and item["latest_mean"] is None:
                match = next((p for p in probes if p.get("k") == item["k_star"]), probes[-1])
                item["latest_mean"] = match.get("mean_reward")

        # 4. Rollout groups (Staircase progression)
        for row in load_jsonl_rows(run_dir / "rollout_groups.jsonl", allow_truncated_tail=True):
            tid = row.get("task_id")
            if not tid:
                continue
            item = ensure_task(tid)
            state = row.get("state")
            if isinstance(state, dict):
                item["staircase"] = state
                item["k_star"] = state.get("k_star", item["k_star"])
                item["initial_k_star"] = state.get("initial_k_star", item["initial_k_star"])
                item["startable_k"] = state.get("startable_k", item["startable_k"])
                item["n_steps"] = state.get("n_steps", item["n_steps"])
            rewards = row.get("rewards") or []
            mean_r = sum(rewards) / len(rewards) if rewards else None
            if mean_r is not None:
                item["latest_mean"] = mean_r
            item["staircase_history"].append({
                "step": row.get("step", len(item["staircase_history"]) + 1),
                "phase": row.get("phase", "train"),
                "k": row.get("k", 0),
                "k_star": row.get("k_star", item["k_star"]),
                "is_primary_k": row.get("is_primary_k", True),
                "valid_group": row.get("valid_group", False),
                "mean": mean_r,
                "rewards": rewards,
            })

        # 5. Week-1 sweep.jsonl
        sweep_probes: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
        for row in load_jsonl_rows(run_dir / "sweep.jsonl", allow_truncated_tail=True):
            key = row.get("id", "")
            val = row.get("value")
            if not isinstance(val, dict):
                continue
            if key.endswith("/validated"):
                tid = val.get("task_id") or key.split("/")[0]
                item = ensure_task(tid)
                resolved = self._resolve_task_path(run_dir, val.get("task_dir"))
                if resolved:
                    item["task_dir"] = str(resolved)
                item["n_steps"] = val.get("n_steps", item["n_steps"])
                item["startable_k"] = val.get("startable_k", item["startable_k"])
                item["sliceable"] = val.get("sliceable", item["sliceable"])
                item["task_category"] = val.get("task_category", item["task_category"])
            elif "k" in val and "rewards" in val:
                tid = val.get("task_id") or key.split("/")[0]
                item = ensure_task(tid)
                k_val = int(val["k"])
                rewards = val.get("rewards") or []
                std_val = float(val.get("std") or 0.0)
                sweep_probes[tid][k_val] = {
                    "k": k_val,
                    "n_rollouts": len(rewards),
                    "rewards": rewards,
                    "mean_reward": float(val.get("mean") or 0.0),
                    "variance": std_val * std_val,
                }
                if k_val == 0:
                    item["p0_mean"] = float(val.get("mean") or 0.0)
                for idx, trial in enumerate(val.get("trials") or [], start=1):
                    trace_id = trial.get("trajectory_id") or f"{tid}-k{k_val}-r{idx}"
                    events = _normalize_turns(
                        trial.get("turns") or [],
                        verifier_output=trial.get("verifier_output") or "",
                        tests_passed=trial.get("tests_passed", 0),
                        tests_total=trial.get("tests_total", 0),
                        reward=trial.get("reward"),
                    )
                    traces[trace_id] = {
                        "trace_id": trace_id,
                        "role": "solver",
                        "task_id": tid,
                        "label": f"Rollout {idx:02d} · k={k_val}",
                        "k_used": k_val,
                        "model": trial.get("model") or "solver",
                        "reward": trial.get("reward"),
                        "tests_passed": trial.get("tests_passed", 0),
                        "tests_total": trial.get("tests_total", 0),
                        "duration_s": trial.get("wall_time_s"),
                        "error_count": sum(1 for e in events if e.get("is_error")),
                        "event_count": len(events),
                        "events": events,
                    }
                    if trace_id not in task_traces[tid]:
                        task_traces[tid].append(trace_id)

        for tid, by_k in sweep_probes.items():
            item = ensure_task(tid)
            if item["calibration"] is None:
                ordered = [by_k[k] for k in sorted(by_k)]
                item["calibration"] = {
                    "task_id": tid,
                    "mode": "rewind",
                    "admitted": True,
                    "k_star": item["k_star"],
                    "p0_mean": item["p0_mean"] or 0.0,
                    "probes": ordered,
                    "total_cal_rollouts": sum(p["n_rollouts"] for p in ordered),
                    "reject_reason": None,
                }

        # 6. Pool solver rollouts
        rollouts_dir = run_dir / "pool" / "rollouts"
        if rollouts_dir.is_dir():
            for file_path in sorted(rollouts_dir.glob("*.jsonl")):
                default_tid = file_path.stem
                for idx, row in enumerate(load_jsonl_rows(file_path, allow_truncated_tail=True), start=1):
                    tid = row.get("task_id") or default_tid
                    ensure_task(tid)
                    trace_id = row.get("trajectory_id") or f"{tid}-rollout-{idx:02d}"
                    k_used = row.get("k_used")
                    events = _normalize_turns(
                        row.get("turns") or [],
                        verifier_output=row.get("verifier_output") or "",
                        tests_passed=row.get("tests_passed", 0),
                        tests_total=row.get("tests_total", 0),
                        reward=row.get("reward"),
                    )
                    label = row.get("label") or (
                        f"Rollout {idx:02d} · k={k_used}" if k_used is not None else f"Rollout {idx:02d}"
                    )
                    traces[trace_id] = {
                        "trace_id": trace_id,
                        "role": "solver",
                        "task_id": tid,
                        "label": label,
                        "k_used": k_used,
                        "model": row.get("model") or "solver",
                        "reward": row.get("reward"),
                        "tests_passed": row.get("tests_passed", 0),
                        "tests_total": row.get("tests_total", 0),
                        "duration_s": row.get("wall_time_s"),
                        "error_count": sum(1 for e in events if e.get("is_error")),
                        "event_count": len(events),
                        "events": events,
                    }
                    if trace_id not in task_traces[tid]:
                        task_traces[tid].append(trace_id)

        # 7. Proposer trajectories
        proposer_files: list[Path] = []
        direct_prop = run_dir / "proposer_trajectories.jsonl"
        if direct_prop.is_file():
            proposer_files.append(direct_prop)
        rounds_dir = run_dir / "rounds"
        if rounds_dir.is_dir():
            proposer_files.extend(sorted(rounds_dir.glob("**/proposer_trajectories.jsonl")))

        for prop_file in proposer_files:
            for idx, row in enumerate(load_jsonl_rows(prop_file, allow_truncated_tail=True), start=1):
                assignment = row.get("assignment") or {}
                child_tid = row.get("task_digest") or row.get("task_id")
                parent_tid = assignment.get("parent_task_id")
                if not child_tid and row.get("task_dir"):
                    child_tid = Path(row["task_dir"]).name
                tid = child_tid or parent_tid or f"proposer-{idx}"
                item = ensure_task(tid)
                if parent_tid and parent_tid != tid and not item["parent_task_id"]:
                    item["parent_task_id"] = parent_tid
                resolved = self._resolve_task_path(run_dir, row.get("task_dir"))
                if resolved and not item["task_dir"]:
                    item["task_dir"] = str(resolved)
                item["proposer_rationale"] = {
                    "assignment_id": assignment.get("assignment_id"),
                    "parent_task_id": parent_tid,
                    "parent_pass_rate": assignment.get("solver_pass_rate"),
                    "common_failure": assignment.get("common_failure") or "",
                    "direction": assignment.get("direction") or "auto",
                    "proposer_model": row.get("model"),
                    "proposer_reward": row.get("reward"),
                    "revision": row.get("revision", 0),
                    "validation": row.get("validation"),
                    "calibration": row.get("calibration"),
                }
                trace_id = row.get("trajectory_id") or f"proposer-{tid}-rev{row.get('revision', 0)}"
                events = _normalize_turns(
                    row.get("turns") or [],
                    reward=row.get("reward"),
                )
                traces[trace_id] = {
                    "trace_id": trace_id,
                    "role": "proposer",
                    "task_id": tid,
                    "label": f"Proposer · rev {row.get('revision', 0)}",
                    "k_used": None,
                    "model": row.get("model") or "proposer",
                    "harness": row.get("harness"),
                    "reward": row.get("reward"),
                    "tests_passed": 0,
                    "tests_total": 0,
                    "duration_s": row.get("wall_time_s"),
                    "assignment": assignment,
                    "validation": row.get("validation"),
                    "calibration": row.get("calibration"),
                    "error_count": sum(1 for e in events if e.get("is_error")),
                    "event_count": len(events),
                    "events": events,
                }
                if trace_id not in task_traces[tid]:
                    task_traces[tid].append(trace_id)

        # 8. Enrich task metadata from task_dir (instruction title, oracle steps)
        for tid, item in tasks.items():
            if not item["task_dir"]:
                fallback = run_dir / "pool" / "tasks" / tid
                if fallback.is_dir():
                    item["task_dir"] = str(fallback.resolve())
            if item["task_dir"]:
                tpath = Path(item["task_dir"])
                instr = tpath / "instruction.md"
                if instr.is_file():
                    for line in instr.read_text(encoding="utf-8", errors="replace").splitlines():
                        stripped = line.strip()
                        if stripped.startswith("#"):
                            item["title"] = stripped.lstrip("#").strip()
                            break
                solve = tpath / "solution" / "solve.sh"
                if solve.is_file() and item["n_steps"] == 0:
                    try:
                        _, steps = parse_steps(solve.read_text(encoding="utf-8", errors="replace"))
                        item["n_steps"] = len(steps)
                    except ValueError:
                        pass

        # 9. Budget ledger
        by_phase: dict[str, dict[str, float]] = {}
        total_gpu_s = 0.0
        total_rollouts = 0
        total_cost = 0.0
        ledger_timeline: list[dict[str, Any]] = []
        for row in load_jsonl_rows(run_dir / "budget_ledger.jsonl", allow_truncated_tail=True):
            phase = row.get("phase", "train")
            bucket = by_phase.setdefault(
                phase, {"gpu_hours": 0.0, "rollouts": 0, "api_cost_usd": 0.0, "tokens": 0}
            )
            gpu_s = float(row.get("gpu_seconds") or 0.0)
            rollouts = int(row.get("rollouts") or 0)
            cost = float(row.get("api_cost_usd") or 0.0)
            tokens = int(row.get("api_prompt_tokens") or 0) + int(row.get("api_completion_tokens") or 0)
            bucket["gpu_hours"] += gpu_s / 3600.0
            bucket["rollouts"] += rollouts
            bucket["api_cost_usd"] += cost
            bucket["tokens"] += tokens
            total_gpu_s += gpu_s
            total_rollouts += rollouts
            total_cost += cost
            ledger_timeline.append({
                "phase": phase,
                "gpu_hours": total_gpu_s / 3600.0,
                "rollouts": total_rollouts,
                "api_cost_usd": total_cost,
            })

        budget = {
            "total_gpu_hours": total_gpu_s / 3600.0,
            "total_rollouts": total_rollouts,
            "total_api_cost_usd": total_cost,
            "by_phase": [
                {
                    "phase": phase,
                    "gpu_hours": round(vals["gpu_hours"], 4),
                    "rollouts": int(vals["rollouts"]),
                    "api_cost_usd": round(vals["api_cost_usd"], 4),
                    "tokens": int(vals["tokens"]),
                }
                for phase, vals in by_phase.items()
            ],
        }

        return {
            "run_id": run_id,
            "meta": meta,
            "tasks": tasks,
            "traces": traces,
            "task_traces": dict(task_traces),
            "budget": budget,
            "ledger_timeline": ledger_timeline,
        }

    def get_metrics(self, run_id: str) -> dict[str, Any]:
        """Run-level aggregates: what the overview and cross-run comparison plot.

        `curve` has one row per training step over every task's staircase history, so it shows
        how much learnable signal (valid groups) the run produced and where k* sat.
        `cumulative` is the ledger as a running total, the x-axis for equal-budget comparison.
        """
        data = self._load_run(run_id)
        tasks = data["tasks"]

        by_step: dict[int, dict[str, Any]] = {}
        for item in tasks.values():
            for point in item["staircase_history"]:
                if point.get("phase", "train") != "train":
                    continue
                row = by_step.setdefault(int(point["step"]), {
                    "step": int(point["step"]), "groups": 0, "valid_groups": 0,
                    "reward_sum": 0.0, "reward_n": 0, "k_star_sum": 0.0,
                })
                row["groups"] += 1
                row["valid_groups"] += 1 if point.get("valid_group") else 0
                row["k_star_sum"] += float(point.get("k_star") or 0)
                if point.get("mean") is not None:
                    row["reward_sum"] += float(point["mean"])
                    row["reward_n"] += 1
        curve = [{
            "step": row["step"],
            "groups": row["groups"],
            "valid_groups": row["valid_groups"],
            "valid_fraction": row["valid_groups"] / row["groups"],
            "mean_reward": row["reward_sum"] / row["reward_n"] if row["reward_n"] else None,
            "mean_k_star": row["k_star_sum"] / row["groups"],
        } for _, row in sorted(by_step.items())]

        k_star_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"initial": 0, "current": 0})
        admitted = rejected = 0
        reject_reasons: dict[str, int] = defaultdict(int)
        for item in tasks.values():
            k_star_counts[str(item["initial_k_star"])]["initial"] += 1
            k_star_counts[str(item["k_star"])]["current"] += 1
            cal = item["calibration"]
            if isinstance(cal, dict) and "admitted" in cal:
                if cal["admitted"]:
                    admitted += 1
                else:
                    rejected += 1
                    reject_reasons[str(cal.get("reject_reason") or "unspecified")] += 1

        def _score(item: dict[str, Any]) -> float | None:
            return item["latest_mean"] if item["latest_mean"] is not None else item["p0_mean"]

        evolved = []
        for tid, item in tasks.items():
            parent = tasks.get(item["parent_task_id"] or "")
            if parent is None:
                continue
            evolved.append({
                "task_id": tid, "parent_task_id": parent["task_id"],
                "parent_mean": _score(parent), "mean": _score(item),
                "parent_k_star": parent["k_star"], "k_star": item["k_star"],
            })

        return {
            "run_id": run_id,
            "condition": data["meta"].get("condition") or run_id,
            "curve": curve,
            "cumulative": data.get("ledger_timeline", []),
            "k_star_counts": sorted(
                ({"k": int(k), **v} for k, v in k_star_counts.items()), key=lambda r: r["k"]),
            "admitted": admitted,
            "rejected": rejected,
            "reject_reasons": [{"reason": r, "count": c} for r, c in
                               sorted(reject_reasons.items(), key=lambda kv: -kv[1])],
            "evolved": evolved,
        }

    def get_overview(self, run_id: str) -> dict[str, Any]:
        data = self._load_run(run_id)
        task_summaries = []
        for tid, item in data["tasks"].items():
            trace_ids = data["task_traces"].get(tid, [])
            solver_traces = [data["traces"][i] for i in trace_ids if data["traces"][i]["role"] == "solver"]
            proposer_traces = [data["traces"][i] for i in trace_ids if data["traces"][i]["role"] == "proposer"]
            task_summaries.append({
                "task_id": tid,
                "title": item["title"],
                "status": item["status"],
                "task_category": item["task_category"],
                "parent_task_id": item["parent_task_id"],
                "n_steps": item["n_steps"],
                "startable_k": item["startable_k"],
                "k_star": item["k_star"],
                "initial_k_star": item["initial_k_star"],
                "p0_mean": item["p0_mean"],
                "latest_mean": item["latest_mean"],
                "solver_trace_count": len(solver_traces),
                "proposer_trace_count": len(proposer_traces),
                "error_count": sum(t["error_count"] for t in solver_traces),
            })
        return {
            "run_id": run_id,
            "meta": data["meta"],
            "budget": data["budget"],
            "tasks": task_summaries,
        }

    def _list_task_files(self, task_dir: Path) -> list[dict[str, Any]]:
        files = []
        for path in sorted(task_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(task_dir).as_posix()
            if any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(task_dir).parts):
                continue
            files.append({
                "path": rel,
                "name": path.name,
                "category": _categorize_file(rel),
                "language": _detect_language(path),
                "size_bytes": path.stat().st_size,
            })
        order = {"instruction": 0, "data": 1, "oracle": 2, "tests": 3, "environment": 4, "other": 5}
        files.sort(key=lambda f: (order.get(f["category"], 9), f["path"]))
        return files

    def _parse_oracle_steps(self, task_dir: Path, startable_k: list[int]) -> list[dict[str, Any]]:
        solve = task_dir / "solution" / "solve.sh"
        if not solve.is_file():
            return []
        text = solve.read_text(encoding="utf-8", errors="replace")
        try:
            _, steps = parse_steps(text)
        except ValueError:
            return []
        lines = text.splitlines()
        marker_lines: dict[int, int] = {}
        for line_no, line in enumerate(lines, start=1):
            m = re.match(r"^# STEP\s+(\d+)", line.strip())
            if m:
                marker_lines[int(m.group(1))] = line_no
        return [
            {
                "index": s.index,
                "title": s.title or f"Step {s.index}",
                "starts_daemon": s.starts_daemon,
                "startable": s.index in startable_k,
                "line": marker_lines.get(s.index, 1),
            }
            for s in steps
        ]

    def get_task(self, run_id: str, task_id: str) -> dict[str, Any]:
        data = self._load_run(run_id)
        if task_id not in data["tasks"]:
            raise KeyError(f"unknown task: {task_id}")
        item = data["tasks"][task_id]
        tpath = Path(item["task_dir"]) if item["task_dir"] else None
        files = self._list_task_files(tpath) if tpath and tpath.is_dir() else []
        oracle_steps = self._parse_oracle_steps(tpath, item["startable_k"]) if tpath and tpath.is_dir() else []

        trace_ids = data["task_traces"].get(task_id, [])
        traces_summary = []
        solver_by_k: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for tid in trace_ids:
            tr = data["traces"][tid]
            summary = {
                "trace_id": tr["trace_id"],
                "role": tr["role"],
                "label": tr["label"],
                "k_used": tr["k_used"],
                "model": tr["model"],
                "reward": tr["reward"],
                "tests_passed": tr["tests_passed"],
                "tests_total": tr["tests_total"],
                "duration_s": tr["duration_s"],
                "event_count": tr["event_count"],
                "error_count": tr["error_count"],
            }
            traces_summary.append(summary)
            if tr["role"] == "solver" and tr["k_used"] is not None:
                solver_by_k[int(tr["k_used"])].append(summary)

        # Link calibration probes to individual solver rollouts
        calibration = None
        if item["calibration"]:
            cal = dict(item["calibration"])
            enriched_probes = []
            for probe in cal.get("probes") or []:
                k_val = int(probe["k"])
                linked = solver_by_k.get(k_val, [])
                rewards = probe.get("rewards") or []
                rollouts = []
                for idx, reward in enumerate(rewards):
                    matched = linked[idx] if idx < len(linked) else None
                    rollouts.append({
                        "run_index": idx + 1,
                        "reward": reward,
                        "trace_id": matched["trace_id"] if matched else None,
                        "label": matched["label"] if matched else f"Run {idx + 1}",
                    })
                enriched_probes.append({**probe, "rollouts": rollouts})
            cal["probes"] = enriched_probes
            calibration = cal

        return {
            **item,
            "files": files,
            "oracle_steps": oracle_steps,
            "calibration": calibration,
            "traces": traces_summary,
        }

    def get_task_file(self, run_id: str, task_id: str, rel_path: str) -> dict[str, Any]:
        data = self._load_run(run_id)
        if task_id not in data["tasks"]:
            raise KeyError(f"unknown task: {task_id}")
        raw_dir = data["tasks"][task_id]["task_dir"]
        if not raw_dir:
            raise FileNotFoundError("task directory unavailable")
        target = _safe_resolve(Path(raw_dir), rel_path)
        if not target.is_file():
            raise FileNotFoundError(rel_path)
        raw = target.read_bytes()
        truncated = len(raw) > _MAX_FILE_BYTES
        content = raw[:_MAX_FILE_BYTES].decode("utf-8", errors="replace")
        ext = target.suffix.lower()
        viewer_kind = "code"
        csv_preview = None
        if ext == ".md":
            viewer_kind = "markdown"
        elif ext in {".csv", ".tsv"}:
            viewer_kind = "csv"
            delimiter = "\t" if ext == ".tsv" else ","
            reader = list(csv.reader(io.StringIO(content), delimiter=delimiter))
            headers = reader[0] if reader else []
            rows = reader[1:501] if len(reader) > 1 else []
            csv_preview = {
                "headers": headers,
                "rows": rows,
                "total_rows": max(0, len(reader) - 1),
            }
        elif ext == ".json":
            viewer_kind = "json"
        return {
            "path": rel_path,
            "name": target.name,
            "language": _detect_language(target),
            "viewer_kind": viewer_kind,
            "content": content,
            "truncated": truncated,
            "size_bytes": len(raw),
            "csv_preview": csv_preview,
        }

    def get_trace(self, run_id: str, trace_id: str) -> dict[str, Any]:
        data = self._load_run(run_id)
        if trace_id not in data["traces"]:
            raise KeyError(f"unknown trace: {trace_id}")
        return data["traces"][trace_id]

    def get_evolution(self, run_id: str, task_id: str) -> dict[str, Any]:
        data = self._load_run(run_id)
        if task_id not in data["tasks"]:
            raise KeyError(f"unknown task: {task_id}")

        # Walk up to root ancestor, then collect descendants for a clean lineage chain
        tasks = data["tasks"]
        ancestors: list[str] = []
        cursor: str | None = task_id
        seen: set[str] = set()
        while cursor and cursor in tasks and cursor not in seen:
            seen.add(cursor)
            ancestors.append(cursor)
            cursor = tasks[cursor].get("parent_task_id")
        ancestors.reverse()

        children_map: dict[str, list[str]] = defaultdict(list)
        for tid, item in tasks.items():
            pid = item.get("parent_task_id")
            if pid and pid in tasks:
                children_map[pid].append(tid)

        chain = list(ancestors)
        tail = task_id
        while children_map.get(tail):
            nxt = min(children_map[tail])
            if nxt in chain:
                break
            chain.append(nxt)
            tail = nxt

        nodes = []
        for tid in chain:
            item = tasks[tid]
            nodes.append({
                "task_id": tid,
                "title": item["title"],
                "parent_task_id": item["parent_task_id"],
                "k_star": item["k_star"],
                "p0_mean": item["p0_mean"],
                "latest_mean": item["latest_mean"],
                "n_steps": item["n_steps"],
                "status": item["status"],
                "proposer_rationale": item["proposer_rationale"],
            })

        current = tasks[task_id]
        parent_id = current.get("parent_task_id")
        parent = tasks.get(parent_id) if parent_id else None

        diffs: list[dict[str, Any]] = []
        if parent and parent["task_dir"] and current["task_dir"]:
            p_root = Path(parent["task_dir"])
            c_root = Path(current["task_dir"])
            p_files = {f["path"]: f for f in self._list_task_files(p_root)}
            c_files = {f["path"]: f for f in self._list_task_files(c_root)}
            for rel in sorted(set(p_files) | set(c_files)):
                orig = (
                    (p_root / rel).read_bytes()[:_MAX_FILE_BYTES].decode("utf-8", errors="replace")
                    if rel in p_files else ""
                )
                mod = (
                    (c_root / rel).read_bytes()[:_MAX_FILE_BYTES].decode("utf-8", errors="replace")
                    if rel in c_files else ""
                )
                changed = orig != mod
                if changed or rel in {"instruction.md", "solution/solve.sh", "tests/test.sh", "environment/Dockerfile"}:
                    orig_lines = orig.splitlines()
                    mod_lines = mod.splitlines()
                    diffs.append({
                        "path": rel,
                        "language": _detect_language(Path(rel)),
                        "changed": changed,
                        "original": orig,
                        "modified": mod,
                        "added_lines": max(0, len(mod_lines) - len(orig_lines)) if changed else 0,
                        "removed_lines": max(0, len(orig_lines) - len(mod_lines)) if changed else 0,
                    })

        return {
            "task_id": task_id,
            "parent_task_id": parent_id,
            "lineage": nodes,
            "rationale": current.get("proposer_rationale"),
            "parent_metrics": {
                "task_id": parent["task_id"],
                "p0_mean": parent["p0_mean"],
                "latest_mean": parent["latest_mean"],
                "k_star": parent["k_star"],
            } if parent else None,
            "current_metrics": {
                "task_id": current["task_id"],
                "p0_mean": current["p0_mean"],
                "latest_mean": current["latest_mean"],
                "k_star": current["k_star"],
            },
            "diffs": diffs,
        }
