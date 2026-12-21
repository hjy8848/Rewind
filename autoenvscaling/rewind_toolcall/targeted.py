"""Targeted practice (arm `targeted`): build a step where REWIND meets a cliff.

REWIND needs a start from which the Solver sometimes succeeds. Some tasks have none: from one start it almost
always fails, from the next it almost always succeeds, and neither gives RL right and wrong attempts to
compare. An exercise is the missing step in between: the same difficulty, solved some of the time.

    scan      every `scan_interval` steps, hard tasks are tried from every legal start. "Stuck" means the
              Solver succeeds when started after some step and fails when started just before it.
              Scanned tasks that are not stuck go on from the earliest start that works.
    diagnose  one Proposer call compares failed and successful attempts and names one cause and a reminder.
    hint      the Solver tries the stuck step again with that reminder. Only if it then succeeds is the cause
              accepted; otherwise the Proposer is told so and guesses once more.
    author    a second call writes exercises from that diagnosis.
    check     an exercise is kept only if the Solver alone solves it sometimes, and clearly more often once
              its stuck step is done.
    practise  exercises get reserved batch slots and always start from step 0.
    retest    the parent, which is out of training from discovery to this point, is tried again. These
              attempts are recorded and never trained on. A task that stays stuck leaves the pool: from
              neither side of its cliff is there anything left to learn.

A random share of stuck tasks gets no exercises and is retested once, at the same time as the practised tasks
found by the same scan (the control group).
State lives in the pool snapshot, so a restart resumes with the training step it belongs to.
"""

import asyncio
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from random import Random
from statistics import median
from time import time

from autoenvscaling.pool import ACTIVE
from autoenvscaling.rewind.runtime import append_jsonl
from autoenvscaling.rewind_pddl.runtime import seed_for
from autoenvscaling.trajectories.schema import Assignment

from .audit import audit, audit_reason
from .oracle import build_task
from .ordinary import ask
from .proposer import (
    DEFAULTS,
    Rejected,
    _clip,
    _is_task_failure,
    _rules,
    _task_block,
    parse_proposal,
    validate,
)

ON_HOLD = "on_hold"  # the parent's pool status: not sampled, not reviewed, not retired
OPEN = ("diagnosing", "hinting", "authoring", "queued", "practising")


@dataclass(frozen=True)
class TargetedConfig:
    enabled: bool = False
    scan_start: int = 20
    scan_interval: int = 10
    scan_tasks: int = 8
    max_open: int = 16            # no new scan results beyond this many unfinished tasks
    hard_k0_rate: float = 0.25    # only tasks at or below this rate from step 0 are scanned
    fail_rate: float = 0.25       # "fails" / "succeeds" in the scan
    solve_rate: float = 0.75      # also for an exercise with its stuck step done
    exercise_max_rate: float = 0.5   # an exercise alone: at least one success and at most this rate,
    exercise_min_gain: float = 0.375  # and its stuck step has to add at least this much
    diagnoses: int = 2            # causes tried per stuck task
    hint_rate: float = 0.5        # a cause is accepted if its reminder lifts the Solver to this rate
    hint_min_gain: float = 0.375  # and by at least this much
    control_share: float = 0.25
    exercises: int = 3
    author_tries: int = 3         # per exercise: the first proposal and its revisions
    slots_per_batch: int = 2
    max_practising: int = 4       # stuck tasks practised at the same time
    groups_per_round: int = 16    # trained exercise groups before a retest
    max_round_steps: int = 48     # a round ends after this many steps in any case
    control_steps: int = 32       # a control task without a practised task from its scan waits this long
    retest_pass_rate: float = 0.5
    rounds: int = 2               # of practice; control tasks are retested once
    dead_groups: int = 2          # groups in a row without one success retire an exercise


@dataclass
class Exercise:
    task_id: str
    spec: dict
    stuck: list[int]              # its own stuck reference steps, 1-based and inclusive
    alone: int                    # successes from step 0 at the check
    helped: int                   # successes with the stuck step done
    recent: list[int] = field(default_factory=list)  # successes of its latest practice groups
    trained: int = 0
    status: str = "active"        # active | mastered | dead


@dataclass
class Stuck:
    id: str
    task_id: str
    k_b: int                      # fails when started here
    k_star: int                   # succeeds when started here
    found_step: int
    before: int                   # successes at k_b over `tries`
    tries: int
    failures: list[list[dict]]    # generated turns of failed attempts from k_b
    successes: list[list[dict]]   # generated turns of successful attempts from k_star
    group: str = ""               # treated | control, drawn once the cause is known
    status: str = "diagnosing"    # OPEN states, then passed | failed | task_issue | cause_unknown |
                                  # diagnosis_failed
    diagnosis: dict | None = None
    hints: list[dict] = field(default_factory=list)  # every tried cause with its reminder and result
    candidates: list[dict] = field(default_factory=list)     # valid specs waiting for the Solver check
    feedback: dict[str, list[str]] = field(default_factory=dict)  # sample -> reasons of rejected tries
    closed_samples: list[int] = field(default_factory=list)
    exercises: list[Exercise] = field(default_factory=list)
    round: int = 0
    round_step: int = 0
    round_trained: int = 0
    retests: list[dict] = field(default_factory=list)


_DIAGNOSIS = re.compile(r"<diagnosis>((?:(?!<diagnosis>).)*?)</diagnosis>", re.DOTALL)


def diagnosis_prompt(task, stuck: Stuck) -> str:
    tried = "".join(f"\n- {h['cause']} (reminder: {h['hint']})" for h in stuck.hints)
    return f"""An agent was tested on one tool-use task from different starting points. When reference steps
1-{stuck.k_star} are done for it, it succeeds. When only steps 1-{stuck.k_b} are done, it succeeds in {stuck.before} of
{stuck.tries} attempts. So it is stuck on reference steps {stuck.k_b + 1}-{stuck.k_star}. This was measured; do not question it.
Find out WHY. Do not write a new task yet.

{_task_block(task)}

Stuck steps {stuck.k_b + 1}-{stuck.k_star}:
{_clip(task.calls[stuck.k_b:stuck.k_star])}

Failed attempts (steps 1-{stuck.k_b} done for the agent):
{_clip(stuck.failures, 12000)}

Successful attempts (steps 1-{stuck.k_star} done for the agent):
{_clip(stuck.successes, 6000)}
{"These causes were wrong, because their reminder did not help. Name a different one:" + tried if tried else ""}

Compare them and reply with EXACTLY ONE <diagnosis>...</diagnosis> block holding one JSON object:
{{"did": "what the agent actually does at the stuck step",
 "should": "what it has to do there",
 "cause": "the most likely reason",
 "trigger": "what a different task must contain to provoke the same mistake",
 "hint": "one sentence that would help the agent if, and only if, this cause is right",
 "task_issue": false,
 "task_issue_reason": ""}}
The agent will try the task again with your hint, to test the cause. The hint says what to pay attention to, in
general words. It must not say what to do here: no tool names and no argument values of the stuck steps.
Set "task_issue" to true if the attempts already do everything the user asked for and fail only because the
reference contains a step the user neither asked for nor needs."""


def _texts(value) -> list[str]:
    if isinstance(value, dict):
        return [text for item in value.values() for text in _texts(item)]
    if isinstance(value, list):
        return [text for item in value for text in _texts(item)]
    return [value] if isinstance(value, str) else []


def parse_diagnosis(text: str, stuck_calls=()) -> dict:
    blocks = _DIAGNOSIS.findall(text.rsplit("</think>", 1)[-1])
    if len(blocks) != 1:
        raise Rejected("Return exactly one <diagnosis> block")
    try:
        data = json.loads(blocks[0].strip())
        result = {key: str(data.get(key) or "").strip() for key in
                  ("did", "should", "cause", "trigger", "hint", "task_issue_reason")}
        result["task_issue"] = data.get("task_issue") is True
    except (ValueError, AttributeError) as exc:
        raise Rejected(f"Unreadable diagnosis: {type(exc).__name__}: {exc}") from exc
    if result["task_issue"]:
        return result
    if missing := [key for key in ("did", "should", "cause", "trigger", "hint") if not result[key]]:
        raise Rejected(f"Fill in {missing}")
    for call in stuck_calls:
        names = [call["name"], call["name"].split("-", 1)[-1]]
        secrets = [n for n in names if "_" in n or "-" in n] + [v for v in _texts(call["arguments"]) if len(v) > 2]
        if any(secret.lower() in result["hint"].lower() for secret in secrets):
            raise Rejected("The hint gives the stuck step away: leave out tool names and argument values")
    return result


def with_hint(task, hint: str):
    """The same task with a reminder under the user's request."""
    *before, request = task.instruction
    return replace(task, instruction=[*before, {**request, "content": f"{request['content']}\n\nReminder: {hint}"}])


def author_prompt(task, stuck: Stuck, feedback: list[str], config: dict, cfg: TargetedConfig,
                  tries: int) -> str:
    previous = "".join(f"\n- {reason}" for reason in feedback)
    return f"""Write ONE new tool-use task that makes an agent practise the one thing it gets wrong.

Task it is stuck on:
{_task_block(task)}

It is stuck on reference steps {stuck.k_b + 1}-{stuck.k_star}.
What it does there: {stuck.diagnosis["did"]}
What it should do: {stuck.diagnosis["should"]}
Cause: {stuck.diagnosis["cause"]}
What provokes the mistake: {stuck.diagnosis["trigger"]}

Your task will be tried by the same agent and is kept only if
1. working alone from the start, it succeeds sometimes: at least once in {tries} attempts and in at most
   {cfg.exercise_max_rate:.0%}. The failures must come from this same mistake. A task it never solves teaches it nothing, so make
   the needed step easier to notice than in the task above, but do not say it outright;
2. once your stuck step is done for it, it succeeds in at least {cfg.solve_rate:.0%}. Everything else must be easy.
Change the data, objects and goal, so that repeating the calls above does not solve your task. The user's request
must make the needed step clear: do not require a call the user neither asks for nor needs.
Add "stuck_steps": [first, last] to the JSON: the 1-based positions in your `calls` of the step(s) that provoke the
mistake. At least one call must follow them.
{"Earlier proposals were rejected:" + previous if previous else ""}

{_rules(config)}"""


class TargetedPractice:
    def __init__(self, cfg: TargetedConfig, loop, proposer_config: dict, client_factory, *, holdout=None):
        if cfg.slots_per_batch >= loop.cfg.envs_per_batch:
            raise ValueError("Targeted practice must leave room for ordinary groups")
        self.cfg, self.loop, self.client_factory, self.holdout = cfg, loop, client_factory, holdout
        # The stuck step need not use an earlier result, so that rule of ordinary synthesis is off here.
        self.config = DEFAULTS | proposer_config | {"min_calls": 2, "min_dependent": 0}
        self.records: dict[str, Stuck] = {}
        self.last_scan = 0
        self.jobs: dict[str, asyncio.Task] = {}
        self.tasks: dict[str, object] = {}   # built exercises, rebuilt from their specs after a restart
        self.practised: dict[str, str] = {}  # exercise -> stuck id, for groups in the pending batch
        self.events = loop.out / "targeted_events.jsonl"
        self.calls = loop.out / "targeted_calls.jsonl"
        if loop.pool.targeted:
            self.load(loop.pool.targeted)

    # State -----------------------------------------------------------------------------------------

    def dump(self) -> dict:
        return {"records": [asdict(r) for r in self.records.values()], "last_scan": self.last_scan}

    def load(self, state: dict) -> None:
        self.last_scan = state["last_scan"]
        for row in state["records"]:
            record = Stuck(**{**row, "exercises": [Exercise(**e) for e in row["exercises"]]})
            self.records[record.id] = record
            for exercise in record.exercises:
                self.tasks[exercise.task_id] = build_task(self.loop.pool.data, exercise.spec)
                self.practised[exercise.task_id] = record.id

    def log(self, event: str, record: Stuck | None = None, **data) -> None:
        row = {"event": event, "step": self.loop.step, "time": time(), **data}
        if record is not None:
            row |= {"id": record.id, "task_id": record.task_id, "group": record.group, "status": record.status}
        append_jsonl(self.events, row, fsync=True)

    def parent(self, record: Stuck):
        return self.loop.pool.task(self.loop.pool.entries[record.task_id])

    def open(self) -> list[Stuck]:
        return [r for r in self.records.values() if r.status in OPEN]

    async def draw(self, task, k, n, client, scope):
        trials = await self.loop.rollouts.draw(task, k, n, client, self.loop.cfg.episode, phase="calibrate",
                                               seed=self.loop.cfg.seed, scope=f"{scope}-{self.loop.step}")
        return [t for t in trials if t.reward is not None]

    @staticmethod
    def wins(trials) -> int:
        return sum(t.reward >= 1 for t in trials)

    def rate(self, trials) -> float | None:
        return self.wins(trials) / len(trials) if trials else None

    # Scan ------------------------------------------------------------------------------------------

    def scan_due(self) -> bool:
        step = self.loop.step
        return (step >= self.cfg.scan_start and (step - self.cfg.scan_start) % self.cfg.scan_interval == 0
                and step != self.last_scan and step < self.loop.cfg.total_steps - 1
                and len(self.open()) < self.cfg.max_open)

    async def scan(self, client) -> None:
        pool, step = self.loop.pool, self.loop.step
        self.last_scan = step
        seen = {r.task_id for r in self.records.values()}
        hard = sorted(e.task_id for e in pool.active()
                      if e.calibrated and e.k0_rate <= self.cfg.hard_k0_rate and e.task_id not in seen
                      and len(pool.task(e).startable_k) > 1)
        rng = Random(seed_for(self.loop.cfg.seed, "targeted-scan", step))
        chosen = rng.sample(hard, min(self.cfg.scan_tasks, len(hard)))
        results = await asyncio.gather(*(self.locate(task_id, client) for task_id in chosen))
        found = [record for record, _ in results if record]
        kept = found[:self.cfg.max_open - len(self.open())]
        for record in kept:
            self.records[record.id] = record
            pool.entries[record.task_id].status = ON_HOLD
            self.log("found", record, k_b=record.k_b, k_star=record.k_star, before=record.before, tries=record.tries)
        moved = Counter()
        for task_id, (_, rates) in zip(chosen, results, strict=True):
            if rates and pool.entries[task_id].status != ON_HOLD:
                moved[self.use_rates(task_id, rates)] += 1
        self.log("scan", eligible=len(hard), scanned=len(chosen), stuck=len(found), kept=len(kept), starts=moved,
                 rates={task_id: rates for task_id, (_, rates) in zip(chosen, results, strict=True)})

    def use_rates(self, task_id: str, rates: dict[int, float]) -> str:
        """A scanned task that is not held goes on from its earliest start with at least 25% success."""
        entry, state = self.loop.pool.entries[task_id], self.loop.pool.staircase[task_id]
        entry.k0_rate = rates[0]
        start = next((k for k in sorted(rates) if rates[k] >= self.cfg.hard_k0_rate and rates[k] > 0), None)
        if start is None:
            return "no start works"
        old = state.k_star
        self.set_start(task_id, start)
        return "earlier" if start < old else "later" if start > old else "same"

    async def locate(self, task_id: str, client) -> tuple[Stuck | None, dict[int, float]]:
        pool, n, cfg = self.loop.pool, self.loop.cfg.group_size, self.cfg
        task = pool.task(pool.entries[task_id])
        starts = task.startable_k
        trials = dict(zip(starts, await asyncio.gather(
            *(self.draw(task, k, n, client, "scan") for k in starts)), strict=True))
        if not all(trials.values()):
            return None, {}
        rates = {k: self.rate(t) for k, t in trials.items()}
        # The latest such pair: everything after it is already mastered.
        pairs = [(a, b) for a, b in zip(starts, starts[1:])
                 if rates[a] <= cfg.fail_rate and rates[b] >= cfg.solve_rate]
        if not pairs:
            return None, rates
        k_b, k_star = pairs[-1]
        again = await asyncio.gather(*(self.draw(task, k, n, client, "scan-confirm") for k in (k_b, k_star)))
        low, high = trials[k_b] + again[0], trials[k_star] + again[1]
        rates |= {k_b: self.rate(low), k_star: self.rate(high)}
        if rates[k_b] > cfg.fail_rate or rates[k_star] < cfg.solve_rate:
            return None, rates

        def turns(trial):
            return trial.messages[trial.prompt_messages:][-12:]
        failures = [t for t in low if _is_task_failure(asdict(t))] or [t for t in low if t.reward < 1]
        return Stuck(f"stuck-{task_id}-{k_b}", task_id, k_b, k_star, self.loop.step, self.wins(low), len(low),
                     [turns(t) for t in failures[:4]], [turns(t) for t in high if t.reward >= 1][:2]), rates

    # Proposer jobs: one per stuck task, in the background; they hold no slot -------------------------

    async def ask(self, client, prompt: str, key: str, parse):
        return await ask(self.loop, self.calls, self.config, client, prompt, key, parse)

    async def diagnose(self, record: Stuck):
        async with self.client_factory() as client:
            task = self.parent(record)
            return await self.ask(client, diagnosis_prompt(task, record), f"{record.id}:diagnosis:{len(record.hints)}",
                                  lambda text: parse_diagnosis(text, task.calls[record.k_b:record.k_star]))

    def missing(self, record: Stuck) -> list[int]:
        """Samples that have neither an exercise, a waiting candidate, nor used up their tries."""
        busy = {c["sample"] for c in record.candidates} | set(record.closed_samples)
        return [i for i in range(self.cfg.exercises) if i not in busy]

    async def author(self, record: Stuck):
        parent = self.parent(record)
        async with self.client_factory() as client:
            async def one(sample):
                tried = list(record.feedback.get(str(sample), []))
                number = len(tried)

                def parse(text):
                    return self.read_exercise(text, record, parent, sample, number)
                prompt = author_prompt(parent, record, tried, self.config, self.cfg, self.loop.cfg.group_size)
                key = f"{record.id}:exercise:{sample}:{number}"
                spec = await self.ask(client, prompt, key, parse)
                if spec and self.config.get("audit"):
                    result = await audit(self.loop, self.calls, client, build_task(self.loop.pool.data, spec["spec"]),
                                         key)
                    if result["verdict"] == "drop":
                        return sample, {"sample": sample, "audit": result}
                return sample, spec and {"sample": sample, **spec}
            results = await asyncio.gather(*(one(s) for s in self.missing(record)), return_exceptions=True)
        for result in results:
            if isinstance(result, Exception) and not isinstance(result, ConnectionError):
                raise result
        return [result for result in results if not isinstance(result, ConnectionError)]

    def read_exercise(self, text, record, parent, sample, number) -> dict:
        proposal = parse_proposal(text)
        try:
            raw = json.loads(re.search(r"<task>(.*)</task>", text.rsplit("</think>", 1)[-1], re.DOTALL)[1])
            first, last = (int(x) for x in raw["stuck_steps"])
        except (KeyError, TypeError, ValueError) as exc:
            raise Rejected('Add "stuck_steps": [first, last]') from exc
        assignment = Assignment(record.id, record.task_id, record.before / record.tries, direction="targeted",
                                domain="toolcall", extra={"bottleneck_id": record.id, "k_b": record.k_b,
                                                          "k_star": record.k_star})
        chosen = seed_for(self.loop.cfg.seed, record.id, sample, number)
        with self.loop.ledger.measure("validate"):
            task = validate(proposal, task_id=f"toolcall/targeted-{chosen:010}", parent=parent, pool=self.loop.pool,
                            assignment=assignment, config=self.config, out=self.loop.out, holdout=self.holdout)
        if not 1 <= first <= last < task.n_steps:
            raise Rejected("`stuck_steps` must name calls of this task and leave at least one call after them")
        if last not in task.startable_k:
            raise Rejected(f"The task cannot be started after call {last}: do not repeat an identical call")
        return {"spec": task.spec(), "stuck": [first, last]}

    def collect_jobs(self) -> None:
        for record_id, job in list(self.jobs.items()):
            if not job.done():
                continue
            del self.jobs[record_id]
            record = self.records[record_id]
            if job.exception():  # asked again by start_jobs
                print(f"[targeted] {record_id}: {job.exception()!r}", flush=True)
                continue
            result = job.result()
            if record.status == "diagnosing":
                self.after_diagnosis(record, result)
            elif record.status == "authoring":
                for sample, candidate in result:
                    if candidate is None:
                        self.reject(record, sample, "no valid task after three replies")
                    elif "audit" in candidate:
                        self.reject(record, sample, audit_reason(candidate["audit"]))
                    else:
                        record.candidates.append(candidate)

    def after_diagnosis(self, record: Stuck, diagnosis: dict | None) -> None:
        record.diagnosis = diagnosis
        record.status = ("diagnosis_failed" if diagnosis is None else "task_issue" if diagnosis["task_issue"]
                         else "hinting")
        self.log("diagnosed", record, diagnosis=diagnosis)
        if record.status != "hinting":
            self.loop.pool.retire(record.task_id)

    async def try_hint(self, record: Stuck, client) -> None:
        """Is the named cause right? Then a reminder of it has to help at the stuck step."""
        cfg, number = self.cfg, len(record.hints)
        trials = await self.draw(with_hint(self.parent(record), record.diagnosis["hint"]), record.k_b,
                                 self.loop.cfg.group_size, client, f"hint{number}")
        if not trials:
            return  # endpoint failure: tried again at the next step
        wins, rate = self.wins(trials), self.rate(trials)
        helped = rate >= cfg.hint_rate and rate - record.before / record.tries >= cfg.hint_min_gain
        record.hints.append({"cause": record.diagnosis["cause"], "hint": record.diagnosis["hint"], "wins": wins,
                             "tries": len(trials), "helped": helped})
        if helped:
            # Drawn after the cause is known and before authoring: both groups hold the same kind of tasks,
            # and treated tasks whose exercises all fail the check still count as treated.
            draw = Random(seed_for(self.loop.cfg.seed, "targeted-group", record.id)).random()
            record.group = "control" if draw < cfg.control_share else "treated"
            record.status = "queued" if record.group == "control" else "authoring"
        else:
            record.status = "diagnosing" if len(record.hints) < cfg.diagnoses else "cause_unknown"
        self.log("hint_tried", record, before=record.before, before_tries=record.tries, **record.hints[-1])
        if record.status == "cause_unknown":
            self.loop.pool.retire(record.task_id)

    def start_jobs(self) -> None:
        for record in self.open():
            if record.id in self.jobs:
                continue
            if record.status == "diagnosing":
                self.jobs[record.id] = asyncio.create_task(self.diagnose(record))
            elif record.status == "authoring" and self.missing(record):
                self.jobs[record.id] = asyncio.create_task(self.author(record))

    # Exercise check --------------------------------------------------------------------------------

    def reject(self, record: Stuck, sample: int, reason: str) -> None:
        tried = record.feedback.setdefault(str(sample), [])
        tried.append(reason)
        if len(tried) >= self.cfg.author_tries:
            record.closed_samples.append(sample)
        self.log("exercise_rejected", record, sample=sample, reason=reason)

    async def check(self, record: Stuck, candidate: dict, client) -> None:
        n, cfg, sample = self.loop.cfg.group_size, self.cfg, candidate["sample"]
        task = build_task(self.loop.pool.data, candidate["spec"])
        first, last = candidate["stuck"]
        alone, helped = await asyncio.gather(self.draw(task, 0, n, client, "check"),
                                             self.draw(task, last, n, client, "check"))
        if not alone or not helped:
            return  # endpoint failure: the candidate waits for the next step
        record.candidates.remove(candidate)
        a, h = self.wins(alone), self.wins(helped)
        self.log("exercise_checked", record, sample=sample, exercise=task.task_id,
                 alone=a, helped=h, tries=n)
        if not a:
            return self.reject(record, sample, f"too hard: the agent alone never succeeded in {len(alone)} attempts. "
                                               "Keep the same difficulty but make the needed step easier to notice")
        if a / len(alone) > cfg.exercise_max_rate:
            return self.reject(record, sample, f"too easy: the agent alone succeeded {a}/{len(alone)} times, so your "
                                               "task does not provoke the mistake often enough")
        if h / len(helped) < cfg.solve_rate or h / len(helped) - a / len(alone) < cfg.exercise_min_gain:
            return self.reject(record, sample, f"wrong difficulty: the agent succeeded {a}/{len(alone)} times alone and "
                                               f"{h}/{len(helped)} with your stuck step done, so something else is hard")
        record.exercises.append(Exercise(task.task_id, candidate["spec"], [first, last], a, h))
        record.closed_samples.append(sample)
        self.tasks[task.task_id], self.practised[task.task_id] = task, record.id

    # Practice --------------------------------------------------------------------------------------

    def start_rounds(self) -> None:
        for record in self.open():
            if record.status == "authoring" and not self.missing(record) and not record.candidates \
                    and record.id not in self.jobs:
                record.status = "queued"
                self.log("ready", record, exercises=len(record.exercises))
        busy = sum(r.status == "practising" and r.group == "treated" and bool(r.exercises) for r in self.open())
        for record in self.open():
            if record.status != "queued":
                continue
            takes_slot = record.group == "treated" and bool(record.exercises)
            if takes_slot and busy >= self.cfg.max_practising:
                continue
            busy += takes_slot
            self.begin_round(record)

    def begin_round(self, record: Stuck) -> None:
        record.status, record.round = "practising", record.round + 1
        record.round_step, record.round_trained = self.loop.step, 0
        self.log("round_started", record, round=record.round)

    def choose(self) -> list[tuple[Stuck, Exercise]]:
        """Least trained first, one exercise per stuck task before a second one of the same task."""
        order = []
        for record in self.open():
            if record.status == "practising" and record.group == "treated":
                active = sorted((e for e in record.exercises if e.status == "active"), key=lambda e: e.trained)
                order += [(position, record.round_trained, record.id, record, e) for position, e in enumerate(active)]
        order.sort(key=lambda row: row[:3])
        return [(record, exercise) for *_, record, exercise in order[:self.cfg.slots_per_batch]]

    async def practise(self, client, step: int) -> list:
        async def one(record, exercise):
            trials = await self.loop.rollouts.draw(
                self.tasks[exercise.task_id], 0, self.loop.cfg.group_size, client,
                self.loop.cfg.episode, phase="train", seed=self.loop.cfg.seed, scope=f"practice-{step}")
            scored = [t for t in trials if t.reward is not None]
            if not scored:
                return None
            wins = self.wins(scored)
            exercise.recent = (exercise.recent + [wins / len(scored)])[-max(2, self.cfg.dead_groups):]
            if len(exercise.recent) >= 2 and min(exercise.recent[-2:]) >= self.cfg.solve_rate:
                exercise.status = "mastered"
            elif len(exercise.recent) >= self.cfg.dead_groups and not any(exercise.recent[-self.cfg.dead_groups:]):
                exercise.status = "dead"
            if exercise.status != "active":
                self.log("exercise_" + exercise.status, record, exercise=exercise.task_id, trained=exercise.trained)
            # Without one success the group would only compare amounts of partial credit.
            return self.loop.make_group(exercise.task_id, 0, step, trials) if wins else None
        return [g for g in await asyncio.gather(*(one(*pair) for pair in self.choose())) if g]

    def credit(self, task_ids: list[str]) -> None:
        for task_id in task_ids:
            if task_id in self.practised:
                record = self.records[self.practised[task_id]]
                record.round_trained += 1
                next(e for e in record.exercises if e.task_id == task_id).trained += 1

    # Retest ----------------------------------------------------------------------------------------

    def retest_due(self, record: Stuck) -> bool:
        if record.status != "practising":
            return False
        waited = self.loop.step - record.round_step
        if record.group == "treated" and record.exercises:
            return (record.round_trained >= self.cfg.groups_per_round or waited >= self.cfg.max_round_steps
                    or (waited > 0 and not any(e.status == "active" for e in record.exercises)))
        # The Solver improves with every step, also while practised tasks wait for a slot. A control task is
        # therefore retested together with the practised tasks of its own scan: once half of them were.
        practised = [r for r in self.records.values() if r.found_step == record.found_step
                     and r.group == "treated" and (r.exercises or r.status == "authoring")]
        if practised:
            return 2 * sum(bool(r.retests) for r in practised) >= len(practised)
        return self.loop.step - record.found_step >= self.cfg.control_steps

    async def retest(self, record: Stuck, client, *, final: bool = False) -> None:
        trials = await self.draw(self.parent(record), record.k_b, self.loop.cfg.group_size, client,
                                 f"retest{record.round}")
        if not trials:
            return
        waited, wins = self.loop.step - record.round_step, self.wins(trials)
        passed = wins / len(trials) >= self.cfg.retest_pass_rate
        result = {"round": record.round, "step": self.loop.step, "waited": waited,
                  "since_found": self.loop.step - record.found_step, "wins": wins, "tries": len(trials),
                  "passed": passed, "trained": record.round_trained, "exercises": len(record.exercises), "final": final}
        record.retests.append(result)
        more = record.round < self.cfg.rounds and any(e.status == "active" for e in record.exercises)
        if not passed and more and not final:
            self.begin_round(record)
        else:
            record.status = "passed" if passed else "failed"
            if passed:
                self.loop.pool.entries[record.task_id].status = ACTIVE
                self.set_start(record.task_id, record.k_b)
            else:
                self.loop.pool.retire(record.task_id)
        self.log("retest", record, before=record.before, before_tries=record.tries, **result)

    def set_start(self, task_id: str, k: int) -> None:
        self.loop.pool.entries[task_id].searching_k = False
        state = self.loop.pool.staircase[task_id]
        state.k_star, state.pending_probe_k = k, None
        state.consecutive_high = state.consecutive_low = state.rewind_cooldown = 0

    # One call per training step --------------------------------------------------------------------

    async def step(self, client) -> None:
        self.collect_jobs()
        # Everything that needs the Solver runs side by side; training waits for the slowest one only.
        await asyncio.gather(
            *(self.check(r, c, client) for r in self.open() for c in list(r.candidates)),
            *(self.try_hint(r, client) for r in self.open() if r.status == "hinting"),
            *(self.retest(r, client) for r in self.open() if r.exercises and self.retest_due(r)))
        # Controls follow the practised tasks of their scan.
        await asyncio.gather(*(self.retest(r, client) for r in self.open() if not r.exercises and self.retest_due(r)))
        if self.loop.step >= self.loop.cfg.total_steps - 1:
            await asyncio.gather(*(self.retest(r, client, final=True) for r in self.open()
                                   if r.status == "practising" and r.round_step < self.loop.step))
            await self.close()
        else:
            if self.scan_due():
                await self.scan(client)
            self.start_jobs()
            self.start_rounds()
        self.summarize()

    async def close(self) -> None:
        for job in self.jobs.values():
            job.cancel()
        await asyncio.gather(*self.jobs.values(), return_exceptions=True)
        self.jobs.clear()

    def summarize(self) -> None:
        def arm(records):
            first = [r.retests[0] for r in records if r.retests]
            best = [r for r in records if r.retests]
            return {"tasks": len(records), "retested": len(first),
                    "before": sum(r.before for r in best) / max(1, sum(r.tries for r in best)),
                    "first_retest": sum(t["wins"] for t in first) / max(1, sum(t["tries"] for t in first)),
                    "steps_since_found": median(t["since_found"] for t in first) if first else None,
                    "passed_first": sum(t["passed"] for t in first),
                    "passed_later": sum(any(t["passed"] for t in r.retests[1:]) for r in best),
                    "groups_trained": sum(e.trained for r in records for e in r.exercises)}
        records = list(self.records.values())
        tried = Counter(reason.split(":")[0] for r in records for rs in r.feedback.values() for reason in rs)
        hints = [h for r in records for h in r.hints]
        summary = {"step": self.loop.step, "status": Counter(r.status for r in records),
                   "hints": {"tried": len(hints), "helped": sum(h["helped"] for h in hints)},
                   "treated": arm([r for r in records if r.group == "treated"]),
                   "control": arm([r for r in records if r.group == "control"]),
                   "exercises": {"accepted": sum(len(r.exercises) for r in records), "rejected": tried}}
        (self.loop.out / "targeted_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
