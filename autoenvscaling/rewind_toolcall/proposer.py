"""Synthesize new tool-call tasks and targeted exercises.

A proposal is JSON: servers, a request, the initial state and the reference calls, optionally with
source for new tool modules. The reference is never trusted: the final state (the verifier's
target) comes from replaying it, and every task must pass the same checks as the initial pool.
"""

import asyncio
import json
import re
import subprocess
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import date
from os import environ
from pathlib import Path
from random import Random
from time import time

from autoenvscaling.rewind.runtime import append_jsonl, load_jsonl_rows
from autoenvscaling.rewind.schemas import BudgetEvent
from autoenvscaling.rewind.training.bottleneck import discard_partial_line
from autoenvscaling.rewind_pddl.generation.proposer import Generator as PDDLGenerator
from autoenvscaling.rewind_pddl.generation.proposer import admission_instruction
from autoenvscaling.rewind_pddl.runtime import seed_for
from autoenvscaling.rewind_pddl.solver.client import Client
from autoenvscaling.trajectories.schema import Assignment

from .data import dependent_calls
from .env import ToolLibrary
from .oracle import InvalidTask, build_task

_BLOCK = re.compile(r"<task>((?:(?!<task>).)*?)</task>", re.DOTALL)
DEFAULTS = {"model": "", "max_revisions": 2, "min_calls": 4, "max_calls": 12, "min_dependent": 1,
            "allow_new_tools": False, "max_tokens": 16000, "check_timeout_s": 60,
            "audit": False}  # audit.py: the pool audit for every new task of `ordinary.py` and `targeted.py`

FORMAT = """Reply with EXACTLY ONE <task>...</task> block holding one JSON object:
{"servers": ["Name"], "instruction": "the user's request",
 "initial_state": {"Name": {...state accepted by that server...}},
 "calls": [{"name": "Name-tool", "arguments": {...}, "masked_arguments": ["free-text or optional argument names"]}]}
Rules:
- The request must not mention tool names and must not contain answers the tools are supposed to find.
- `calls` must solve the request from `initial_state`, run without errors, and give the same result every time.
- Every title, note, message, description or search phrase given to a tool must appear word for word in the
  request or in an earlier result; the agent is never asked to compose text of its own.
- Use %(min_calls)s to %(max_calls)s calls; at least %(min_dependent)s call must need a value returned by an earlier call.
- Do not rely on the current date or on randomly generated ids."""
NEW_TOOLS = """
You may add a new server with "new_servers": {"Name": "<python source>"}. The module must define
`mcp = FastMCP(name=...)`, a state class with load_scenario/save_scenario, one instance of it, and
`@mcp.tool()` functions including load_scenario and save_scenario. Standard library and pydantic only."""


class Rejected(ValueError):
    pass


def _is_task_failure(trial: dict) -> bool:
    """Keep genuine task failures for Proposer feedback; drop infra & stop-only failures."""
    if trial.get("reward") != 0:
        return False
    if trial.get("termination_reason") == "infra_error" or trial.get("outcome") == "infra_error":
        return False
    if trial.get("task_success") is True:
        return False
    return True


def _clip(value, limit=20000):
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + " ... [truncated]"


def _task_block(task):
    return (f"Tools of the servers {task.servers}:\n{_clip(task.library.schemas(task.servers), 30000)}\n\n"
            f"Initial state:\n{_clip(task.initial)}\n\nConversation and request:\n{_clip(task.instruction, 6000)}\n\n"
            f"Reference calls:\n{_clip(task.calls)}")


def _rules(config):
    return FORMAT % config + (NEW_TOOLS if config["allow_new_tools"] else "")


def ordinary_prompt(parent, assignment, mode, attempts, config):
    return f"""Write ONE new tool-use task in the same style, with different data and a different goal.

Parent task (do not copy it):
{_task_block(parent)}

Direction: {assignment.direction}
Recent failed attempts of the agent:
{_clip([t.get("messages", [])[t.get("prompt_messages", 0):] for t in attempts[-2:]], 8000)}

Admission:
{admission_instruction(mode)}

{_rules(config)}"""


def exercise_prompt(parent, assignment, attempts, config):
    k_b, k_star = assignment.extra["k_b"], assignment.extra["k_star"]
    return f"""The agent finishes the parent task when it starts after reference step {k_star}, but fails when it
starts after step {k_b}. Write ONE new task that trains the skill needed for steps {k_b + 1}-{k_star}.

Parent task:
{_task_block(parent)}

Steps {k_b + 1}-{k_star}:
{_clip(parent.calls[k_b:k_star])}

Failed attempts from step {k_b}:
{_clip(attempts, 8000)}

Full successes from step {k_b}: {assignment.extra["k_b_full_successes"]}
Success rate from step {k_star}: {assignment.extra["k_star_full_success_rate"]}

Change the data, objects or goal so that repeating the parent's calls does not solve your task.

{_rules(config)}"""


def parse_proposal(text: str) -> dict:
    blocks = _BLOCK.findall(text.rsplit("</think>", 1)[-1])
    if len(blocks) != 1:
        raise Rejected("Return exactly one <task> block")
    try:
        data = json.loads(blocks[0].strip())
        if not isinstance(data["instruction"], str):
            raise Rejected("`instruction` must be a string")
        if not all(isinstance(server, str) for server in data["servers"]):
            raise Rejected("`servers` must be a list of names")
        for call in data["calls"]:
            masked = call.get("masked_arguments") if isinstance(call, dict) else ()
            if not (isinstance(call, dict) and isinstance(call.get("name"), str)
                    and isinstance(call.get("arguments", {}), dict)
                    and (masked is None or isinstance(masked, list) and all(isinstance(m, str) for m in masked))):
                raise Rejected("Every call needs a `name`, an `arguments` object and a list `masked_arguments`")
        return {"servers": list(data["servers"]), "instruction": [{"role": "user", "content": data["instruction"]}],
                "initial": dict(data["initial_state"]), "calls": list(data["calls"]),
                "new_servers": dict(data.get("new_servers") or {})}
    except Rejected:
        raise
    except (ValueError, KeyError, TypeError) as exc:
        raise Rejected(f"Unreadable task JSON: {type(exc).__name__}: {exc}") from exc


def _request_key(instruction):
    return " ".join(re.findall(r"[a-z0-9]+", instruction[-1]["content"].lower()))


def install_new_servers(sources: dict, library: ToolLibrary, spec: dict, out: Path, config) -> None:
    """Write proposed tool modules and register them after a time-limited check in a child process.

    This executes model-written Python. It is off unless `allow_new_tools` is set.
    """
    if not config["allow_new_tools"]:
        raise Rejected("New tool servers are not enabled")
    directory = out / "tools"
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for server, source in sources.items():
        if not server.isidentifier() or library.has(server):
            raise Rejected(f"New server name is invalid or taken: {server}")
        paths[server] = directory / f"{server}.py"
        paths[server].write_text(source, encoding="utf-8")
    request = directory / "check.json"
    request.write_text(json.dumps({"spec": spec, "tools": str(library.tools_dir),
                                   "extra": {**library.extra_paths, **{k: str(v) for k, v in paths.items()}}}),
                       encoding="utf-8")
    try:
        child = subprocess.run([sys.executable, "-m", __name__, str(request)], capture_output=True, text=True,
                               timeout=config["check_timeout_s"])
    except subprocess.TimeoutExpired as exc:
        raise Rejected("The new tool module did not finish its check in time") from exc
    if child.returncode:
        raise Rejected(f"The new tool module failed its check: {(child.stdout + child.stderr)[-600:]}")
    for server, path in paths.items():
        library.add_server(server, path)


def validate(proposal: dict, *, task_id: str, parent, pool, assignment, config, out: Path, holdout=None):
    library = pool.data
    bottleneck_id = assignment.extra.get("bottleneck_id")
    new_servers = proposal.pop("new_servers", {})
    spec = {**proposal, "task_id": task_id, "depth": int(bool(bottleneck_id)),
            "parent_bottleneck_id": bottleneck_id}
    if not config["min_calls"] <= len(spec["calls"]) <= config["max_calls"]:
        raise Rejected(f"Use {config['min_calls']} to {config['max_calls']} calls")
    text = spec["instruction"][-1]["content"]
    if "<tool_call>" in text or any(str(c.get("name", "")) in text for c in spec["calls"]):
        raise Rejected("The request must not mention tool calls")
    key = _request_key(spec["instruction"])
    if any(_request_key(task.instruction) == key for task in pool._tasks.values()):
        raise Rejected("The request duplicates an existing task")
    if holdout is not None and holdout.overlaps(spec["instruction"]):
        raise Rejected("The request overlaps the evaluation data")
    try:
        if new_servers:
            install_new_servers(new_servers, library, spec, out, config)
        task = build_task(library, spec)
    except InvalidTask as exc:
        raise Rejected(str(exc)) from exc
    if dependent_calls(task) < config["min_dependent"]:
        raise Rejected("No later call needs a value returned by an earlier call")
    today = date.today().isoformat()
    if today in json.dumps([task.results, task.expected]) and today not in json.dumps([task.initial, task.calls]):
        raise Rejected("The task depends on the current date")
    if bottleneck_id:
        session, _ = task.session_at(0)
        made = [c for c in parent.calls[assignment.extra["k_b"]:assignment.extra["k_star"]]
                if session.call(c["name"], c["arguments"])[0]]
        if task.score(0, made, session.state())["reward"] == 1:
            raise Rejected("The parent's own segment solves the proposed exercise")
    return task


class Generator:
    """Background synthesis in the form the shared loop expects."""

    _assignments = PDDLGenerator._assignments  # schedules are saved per step, so restarts repeat them

    def __init__(self, out: Path, config: dict, endpoint: str | None = None, *, client_factory=None,
                 holdout=None):
        self.out, self.config, self.endpoint = out, DEFAULTS | config, endpoint
        self.client_factory, self.holdout = client_factory or self._client, holdout
        self.attempts = out / "proposer_attempts.jsonl"
        self.audit = out / "generated_task_audit.jsonl"
        self.schedule = out / "generation_schedule.jsonl"
        for path in (self.attempts, self.audit, self.schedule):
            discard_partial_line(path)
        self.saved = {row["key"]: row for row in load_jsonl_rows(self.attempts)}
        self.scheduled = {row["key"]: row["assignments"] for row in load_jsonl_rows(self.schedule)}

    @asynccontextmanager
    async def _client(self):
        if not self.config["model"]:
            raise ValueError("Set proposer.model for task generation")
        async with Client(self.endpoint or environ["AES_PROPOSER_BASE_URL"], self.config["model"],
                          key_env="AES_PROPOSER_API_KEY", timeout=300) as client:
            yield client

    async def __call__(self, loop, solver):
        raise RuntimeError("Tool-call synthesis runs through start_background (online calibration)")

    def start_background(self, loop):
        """Snapshot the assignments on the main loop, then call the model in the background."""
        cfg, step = loop.cfg, loop.step
        rng = Random(seed_for(cfg.seed, "propose", step))
        work = []
        if loop.bottleneck is not None:
            pending = self._assignments(step, "bottleneck",
                                        lambda: loop.bottleneck.take_pending(cfg.bottleneck.max_new_per_round))
            if any(loop.bottleneck.records[a.assignment_id].status == "pending" for a in pending):
                resumed = loop.bottleneck.take_pending(cfg.bottleneck.max_new_per_round)
                if [a.assignment_id for a in resumed] != [a.assignment_id for a in pending]:
                    raise RuntimeError("Recovered bottleneck schedule differs from saved assignments")
            loop.save()
            for assignment in pending:
                record_id = assignment.extra["bottleneck_id"]
                parent = loop.pool.task(loop.pool.entries[assignment.parent_task_id])
                groups = loop.bottleneck.probe_rollouts[parent.task_id, assignment.extra["k_b"]]
                attempts = [trial["turns"][-12:] for group in groups
                            for trial in [t for t in group if _is_task_failure(t)][:2]]
                prompt = exercise_prompt(parent, assignment, attempts, self.config)
                for sample in range(cfg.bottleneck.exercises_per_bottleneck):
                    if sample not in loop.bottleneck.completed_samples.get(record_id, set()):
                        work.append((assignment, sample, parent, prompt, record_id))

        def ordinary():
            active = loop.pool.active()
            for index in range(loop.pool.open_slots() if active else 0):
                entry = rng.choice(active)
                direction = ("simpler" if entry.k0_rate < 0.25 else
                             "harder" if entry.k0_rate > 0.75 else "auto")
                yield Assignment(f"ordinary-{step}-{index}", entry.task_id, entry.k0_rate,
                                 direction=direction, domain="toolcall")

        for assignment in self._assignments(step, "ordinary", ordinary):
            if assignment.parent_task_id in loop.pool.entries:
                entry = loop.pool.entries[assignment.parent_task_id]
                parent = loop.pool.task(entry)
                failures = [t for t in entry.recent_failures if _is_task_failure(t)]
                prompt = ordinary_prompt(parent, assignment, cfg.mode, failures, self.config)
                work.append((assignment, 0, parent, prompt, None))

        async def run():
            sem = asyncio.Semaphore(int(self.config.get("concurrency", 16)))

            async def guarded(item):
                async with sem:
                    try:
                        return await self._one(loop, client, step, *item)
                    except Exception as exc:  # keep the other assignments; this one is retried later
                        print(f"[propose] {item[0].assignment_id}: {type(exc).__name__}: {exc}", flush=True)
                        return None

            async with self.client_factory() as client:
                gathered = await asyncio.gather(*(guarded(item) for item in work))
            return [res for res in gathered if res is not None]

        return asyncio.create_task(run())

    async def _one(self, loop, client, step, assignment, sample, parent, prompt, bottleneck_id):
        feedback, total_cost, produced = "", 0.0, None
        for revision in range(self.config["max_revisions"] + 1):
            key = f"{assignment.assignment_id}:{sample}:{revision}"
            chosen = seed_for(loop.cfg.seed, key)
            task_id = f"toolcall/generated-{chosen:010}"
            saved = self.saved.get(key)
            if saved is None:
                with loop.ledger.measure("propose"):
                    answer = await client.complete([{"role": "user", "content": prompt + feedback}],
                                                   max_tokens=self.config["max_tokens"], temperature=1.0,
                                                   seed=chosen)
                saved = {"key": key, **asdict(answer)}
                append_jsonl(self.attempts, saved, fsync=True)
                self.saved[key] = saved
                loop.ledger.record(BudgetEvent(
                    timestamp=time(), exp_name=loop.ledger.exp_name, phase="propose", rollouts=1,
                    api_prompt_tokens=answer.prompt_tokens, api_completion_tokens=answer.completion_tokens,
                    api_cost_usd=answer.cost_usd,
                ))
            total_cost += saved["cost_usd"]
            error = ""
            try:
                with loop.ledger.measure("validate"):
                    produced = validate(parse_proposal(saved["text"]), task_id=task_id, parent=parent,
                                        pool=loop.pool, assignment=assignment, config=self.config,
                                        out=self.out, holdout=self.holdout)
            except Rejected as exc:
                error = str(exc)
            append_jsonl(self.audit, {
                "assignment_id": assignment.assignment_id, "sample": sample, "revision": revision,
                "step": step, "task_id": task_id, "n_steps": produced.n_steps if produced else None,
                "api_cost_usd": saved["cost_usd"], "failure": error or None, "bottleneck_id": bottleneck_id,
            }, fsync=True)
            if not error:
                break
            feedback = f"\n\nPrevious submission:\n{saved['text'][-20000:]}\n\nRevise it: {error}"
        return assignment, sample, bottleneck_id, produced, total_cost


def _check_in_child(path: Path) -> None:
    request = json.loads(path.read_text(encoding="utf-8"))
    library = ToolLibrary(request["tools"])
    library.extra_paths = request["extra"]
    for server in library.extra_paths:  # every module the parent process is about to import
        library.load(server)
    build_task(library, request["spec"])


if __name__ == "__main__":
    _check_in_child(Path(sys.argv[1]))
