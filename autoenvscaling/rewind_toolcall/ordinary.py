"""Ordinary synthesis as AutoEnvScaling does it: look at the Solver's results first, try the task before
admitting it.

The background Generator drew parents the Solver had never tried and admitted every valid task. Here
1. a parent must have been tried, and the Proposer sees its success rate and failed attempts;
2. with `[proposer] audit = true`, a new task first passes the pool audit (audit.py), and is otherwise sent back;
3. a new task is tried `group_size` times from step 0. Above 75% it goes back to the Proposer as too easy.
   Below 25% it is kept and gets a later start, like any hard task under REWIND (too hard under b1);
4. new tasks get their own share of the seats that retiring tasks leave (ToolCallPool.promote).
"""

import asyncio
from dataclasses import asdict, dataclass, field
from pathlib import Path
from random import Random
from time import time

from autoenvscaling.pool import RESERVE, RETIRED
from autoenvscaling.rewind.runtime import append_jsonl
from autoenvscaling.rewind.schemas import BudgetEvent
from autoenvscaling.rewind_pddl.rewind.calibrate import Calibration
from autoenvscaling.rewind_pddl.runtime import seed_for
from autoenvscaling.trajectories.schema import Assignment

from .audit import audit, audit_reason
from .oracle import build_task
from .proposer import (
    DEFAULTS,
    Rejected,
    _is_task_failure,
    ordinary_prompt,
    parse_proposal,
    validate,
)

EASY, HARD = 0.75, 0.25


@dataclass(frozen=True)
class SynthesisConfig:
    try_first: bool = False   # False keeps the background Generator
    new_task_share: float = 0.5  # of the seats left by retired tasks; the waiting initial tasks get the rest


async def ask(loop, calls: Path, config: dict, client, prompt: str, key: str, parse):
    """The parsed reply, or None after three unreadable ones. Failed requests are retried at once; if
    all three fail, ConnectionError tells the caller to ask again at the next training step."""
    error, replies = "", 0
    for attempt in range(3):
        try:
            with loop.ledger.measure("propose"):
                answer = await client.complete([{"role": "user", "content": prompt + error}],
                                               max_tokens=config["max_tokens"], temperature=1.0,
                                               seed=seed_for(loop.cfg.seed, key, attempt))
        except Exception as exc:  # endpoint trouble: the next attempt starts immediately
            append_jsonl(calls, {"key": key, "attempt": attempt, "error": repr(exc)[:500]}, fsync=True)
            continue
        replies += 1
        append_jsonl(calls, {"key": key, "attempt": attempt, "text": answer.text}, fsync=True)
        loop.ledger.record(BudgetEvent(
            timestamp=time(), exp_name=loop.ledger.exp_name, phase="propose", rollouts=1,
            api_prompt_tokens=answer.prompt_tokens, api_completion_tokens=answer.completion_tokens,
            api_cost_usd=answer.cost_usd))
        try:
            return parse(answer.text)
        except Rejected as exc:
            error = f"\n\nYour previous reply was rejected: {exc}"
    if not replies:
        raise ConnectionError(f"The Proposer endpoint failed for {key}")
    return None


@dataclass
class Proposal:
    id: str
    parent: str
    rate: float                  # the parent's success from step 0 when it was chosen
    direction: str
    attempts: list[dict]         # failed attempts on the parent
    feedback: list[str] = field(default_factory=list)
    spec: dict | None = None     # valid and waiting to be tried


class OrdinarySynthesis:
    def __init__(self, cfg: SynthesisConfig, loop, proposer_config: dict, client_factory, *, holdout=None):
        self.cfg, self.loop, self.client_factory, self.holdout = cfg, loop, client_factory, holdout
        self.config = DEFAULTS | proposer_config
        self.open: dict[str, Proposal] = {}
        self.last_round = 0
        self.jobs: dict[str, asyncio.Task] = {}
        self.gate = asyncio.Semaphore(int(self.config.get("concurrency", 16)))  # requests at the same time
        self.calls = loop.out / "ordinary_calls.jsonl"
        self.audit = loop.out / "generated_task_audit.jsonl"
        if loop.pool.synthesis:
            self.last_round = loop.pool.synthesis["last_round"]
            self.open = {row["id"]: Proposal(**row) for row in loop.pool.synthesis["open"]}

    def dump(self) -> dict:
        return {"last_round": self.last_round, "open": [asdict(p) for p in self.open.values()]}

    def log(self, proposal: Proposal, **data) -> None:
        append_jsonl(self.audit, {"assignment_id": proposal.id, "sample": 0, "revision": len(proposal.feedback),
                                  "step": self.loop.step, "parent": proposal.parent, "parent_rate": proposal.rate,
                                  "bottleneck_id": None, **data}, fsync=True)

    async def step(self, client) -> None:
        for proposal_id, job in list(self.jobs.items()):
            if job.done():
                del self.jobs[proposal_id]
                self.finish(self.open[proposal_id], job)
        await asyncio.gather(*(self.try_out(p, client) for p in list(self.open.values()) if p.spec))
        step = self.loop.step
        if step >= self.loop.cfg.total_steps - 1:
            return await self.close()
        if step % self.loop.cfg.generation_interval == 0 and step != self.last_round:
            self.last_round = step
            self.choose_parents()
        for proposal in self.open.values():
            if proposal.spec is None and proposal.id not in self.jobs:
                self.jobs[proposal.id] = asyncio.create_task(self.write(proposal))

    def choose_parents(self) -> None:
        pool, step = self.loop.pool, self.loop.step
        tried = [e for e in pool.active() if e.calibrated]
        rng = Random(seed_for(self.loop.cfg.seed, "ordinary", step))
        for index in range(pool.seats_for_new() - len(self.open) if tried else 0):
            entry = rng.choice(tried)
            direction = "simpler" if entry.k0_rate < HARD else "harder" if entry.k0_rate > EASY else "auto"
            proposal = Proposal(f"ordinary-{step}-{index}", entry.task_id, entry.k0_rate, direction,
                                [row for row in entry.recent_failures if _is_task_failure(row)])
            self.open[proposal.id] = proposal

    async def write(self, proposal: Proposal):
        parent = self.loop.pool.task(self.loop.pool.entries[proposal.parent])
        assignment = Assignment(proposal.id, proposal.parent, proposal.rate, direction=proposal.direction,
                                domain="toolcall")
        prompt = ordinary_prompt(parent, assignment, self.loop.cfg.mode, proposal.attempts, self.config)
        prompt += (f"\n\nThe agent solves the parent task from the beginning in {proposal.rate:.0%} of its attempts."
                   "\nYour task will be tried by the same agent and is sent back if it solves more than 75%.")
        if proposal.feedback:
            prompt += "\nEarlier proposals were rejected:" + "".join(f"\n- {reason}" for reason in proposal.feedback)
        number = len(proposal.feedback)
        task_id = f"toolcall/generated-{seed_for(self.loop.cfg.seed, proposal.id, number):010}"

        def parse(text):
            with self.loop.ledger.measure("validate"):
                return validate(parse_proposal(text), task_id=task_id, parent=parent, pool=self.loop.pool,
                                assignment=assignment, config=self.config, out=self.loop.out,
                                holdout=self.holdout)
        key = f"{proposal.id}:{number}"
        async with self.gate, self.client_factory() as client:
            task = await ask(self.loop, self.calls, self.config, client, prompt, key, parse)
            if task is None or not self.config.get("audit"):
                return task and task.spec()
            result = await audit(self.loop, self.calls, client, task, key)
            return task.spec() if result["verdict"] == "keep" else {"audit": result, "task_id": task.task_id}

    def finish(self, proposal: Proposal, job: asyncio.Task) -> None:
        if job.exception():  # asked again in this same step
            print(f"[ordinary] {proposal.id}: {job.exception()!r}", flush=True)
        elif job.result() is None:
            self.reject(proposal, "no valid task after three replies")
        elif "audit" in job.result():
            self.reject(proposal, audit_reason(job.result()["audit"]), task_id=job.result()["task_id"])
        else:
            proposal.spec = job.result()

    def reject(self, proposal: Proposal, reason: str, **data) -> None:
        self.log(proposal, failure=reason, **data)
        proposal.feedback.append(reason)
        proposal.spec = None
        if len(proposal.feedback) > self.config["max_revisions"]:
            del self.open[proposal.id]

    async def try_out(self, proposal: Proposal, client) -> None:
        loop, task = self.loop, build_task(self.loop.pool.data, proposal.spec)
        trials = await loop.rollouts.draw(task, 0, loop.cfg.group_size, client, loop.cfg.episode, phase="calibrate",
                                          seed=loop.cfg.seed, scope=f"try-{loop.step}")
        scored = [t.reward for t in trials if t.reward is not None]
        if not scored:
            return  # endpoint failure: tried again at the next step
        mean = sum(scored) / len(scored)
        data = {"task_id": task.task_id, "n_steps": task.n_steps, "k0_mean": mean}
        if mean > EASY:
            return self.reject(proposal, f"too easy: the agent solved it {sum(scored):g}/{len(scored)} times", **data)
        later = [k for k in task.startable_k if k > 0]
        if mean < HARD and (loop.cfg.mode == "b1" or not later):
            return self.reject(proposal, f"too hard: the agent solved it {sum(scored):g}/{len(scored)} times", **data)
        in_band = mean >= HARD
        start = 0 if in_band else later[len(later) // 2]
        result = Calibration(start, "in_band" if in_band else "searching_k", in_band,
                             [{"k": 0, "mean": mean}], list(trials), loop.step)
        entry = loop.pool.admit(task, result, assignment=Assignment(proposal.id, proposal.parent, proposal.rate))
        entry.searching_k = not in_band
        del self.open[proposal.id]
        self.log(proposal, failure=None, verdict=result.verdict, **data)

    async def close(self) -> None:
        for job in self.jobs.values():
            job.cancel()
        await asyncio.gather(*self.jobs.values(), return_exceptions=True)
        self.jobs.clear()


def seats_for_new(pool) -> int:
    """Open seats that belong to new tasks: their share of all seats left so far, minus those they took,
    and never more than that share of the pool, so a slow Proposer cannot empty it. Once no initial task is
    waiting, every open seat is theirs."""
    entries = pool.entries.values()
    if not any(e.status == RESERVE for e in entries):
        return pool.open_slots()
    left = sum(e.status == RETIRED for e in entries)
    taken = sum(e.assignment_id is not None for e in entries)
    share = pool.new_task_share
    return min(pool.open_slots(), int(share * pool.capacity), max(0, int(share * left) - taken))
