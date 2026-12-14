"""Generate normal tasks and targeted exercises in the same PDDL domain."""

import json
import re
from dataclasses import asdict
from os import environ
from time import time

from autoenvscaling.rewind.runtime import append_jsonl, load_jsonl_rows
from autoenvscaling.rewind.schemas import BudgetEvent
from autoenvscaling.rewind.training.bottleneck import discard_partial_line
from autoenvscaling.trajectories.schema import Assignment

from ..data import manifest
from ..runtime import seed_for
from ..solver.client import Client
from .exercises import exercise_prompt, segment_solves
from .validate import Rejected, Validation

_BLOCK = re.compile(r"<problem>((?:(?!<problem>).)*?)</problem>", re.DOTALL | re.IGNORECASE)


def admission_instruction(mode):
    if mode == "b1":
        return "We test the Solver from the beginning and admit tasks with a 25%–75% success rate."
    return ("We first test the original task. If it is too hard, we search validated intermediate "
            "states of the reference plan and admit the task if a start has a 25%–75% success rate.")


def ordinary_prompt(parent, assignment, mode, attempts, *, plan_len_min: int = 5, plan_len_max: int = 80):
    trimmed = [trial["turns"][-4:] for trial in attempts[-2:]]
    target_min = max(plan_len_min, 6)
    target_max = min(plan_len_max, 25)
    return f"""Write ONE new valid PDDL planning problem for the same domain.

Requirements:
- Make the problem non-trivial: its shortest valid plan MUST have between {plan_len_min} and {plan_len_max} actions (aim for {target_min}–{target_max} actions; do NOT create trivial 2–4 step problems).
- Change objects, initial layout, or goals so it does not duplicate the parent problem.
- Output EXACTLY ONE `<problem>...</problem>` block containing ONLY the raw PDDL `(define (problem ...) ...)` text (no markdown code fences inside, no second `<problem>` tag anywhere in your response).

Domain:
{parent.model.source}

Parent problem:
{parent.problem_path.read_text()}

Direction: {assignment.direction}
Recent failed Solver attempts:
{json.dumps(trimmed, ensure_ascii=False)}

Admission:
{admission_instruction(mode)}"""


class Generator:
    def __init__(self, data, out, config, endpoint):
        self.data, self.out, self.config, self.endpoint = data, out, config, endpoint
        self.validation = Validation(data, config)
        self.attempts = out / "proposer_attempts.jsonl"
        self.audit = out / "generated_task_audit.jsonl"
        self.schedule = out / "generation_schedule.jsonl"
        for path in (self.attempts, self.audit, self.schedule):
            discard_partial_line(path)
        self.saved = {row["key"]: row for row in load_jsonl_rows(self.attempts)}
        self.logged = {(row["assignment_id"], row["sample"], row["revision"])
                       for row in load_jsonl_rows(self.audit)}
        self.scheduled = {row["key"]: row["assignments"] for row in load_jsonl_rows(self.schedule)}

    def _assignments(self, step, kind, build):
        key = f"{step}:{kind}"
        if key not in self.scheduled:
            rows = [asdict(assignment) for assignment in build()]
            append_jsonl(self.schedule, {"key": key, "assignments": rows}, fsync=True)
            self.scheduled[key] = rows
        return [Assignment(**row) for row in self.scheduled[key]]

    async def __call__(self, loop, solver):
        cfg = loop.cfg
        if not self.config["model"]:
            raise ValueError("Set proposer.model for periodic PDDL generation")
        endpoint = self.endpoint or environ["AES_PROPOSER_BASE_URL"]
        rng_seed = seed_for(cfg.seed, "propose", loop.step)
        from random import Random

        rng = Random(rng_seed)
        with manifest.process_mode("generate"):
            async with Client(endpoint, self.config["model"], key_env="AES_PROPOSER_API_KEY", timeout=120) as proposer:
                if loop.bottleneck is not None:
                    pending = self._assignments(
                        loop.step, "bottleneck",
                        lambda: loop.bottleneck.take_pending(cfg.bottleneck.max_new_per_round),
                    )
                    # A crash between writing the schedule and saving the pool can roll
                    # back the generation_started events. Restore just this round's selection.
                    if any(loop.bottleneck.records[a.assignment_id].status == "pending" for a in pending):
                        resumed = loop.bottleneck.take_pending(cfg.bottleneck.max_new_per_round)
                        if [a.assignment_id for a in resumed] != [a.assignment_id for a in pending]:
                            raise RuntimeError("Recovered bottleneck schedule differs from saved assignments")
                    loop.save()
                    for assignment in pending:
                        record_id = assignment.extra["bottleneck_id"]
                        for sample in range(cfg.bottleneck.exercises_per_bottleneck):
                            if sample in loop.bottleneck.completed_samples.get(record_id, set()):
                                continue
                            task, cost = await self._one(loop, solver, proposer, assignment, sample)
                            loop.bottleneck.on_exercise_result(record_id, task.task_id if task else None,
                                                               task is not None, sample=sample,
                                                               step=loop.step, api_cost_usd=cost)
                            loop.save()
                def ordinary():
                    active = loop.pool.active()
                    if not active:
                        return
                    for index in range(loop.pool.open_slots()):
                        entry = rng.choice(active)
                        rate = entry.k0_rate
                        direction = "simpler" if rate < 0.25 else "harder" if rate > 0.75 else "auto"
                        yield Assignment(f"ordinary-{loop.step}-{index}", entry.task_id, rate,
                                         direction=direction, domain="pddl")

                for assignment in self._assignments(loop.step, "ordinary", ordinary):
                    await self._one(loop, solver, proposer, assignment, 0)

    async def _one(self, loop, solver, proposer, assignment, sample):
        pool = loop.pool
        parent_entry = pool.entries[assignment.parent_task_id]
        parent = pool.task(parent_entry)
        bottleneck_id = assignment.extra.get("bottleneck_id")
        if bottleneck_id:
            groups = loop.bottleneck.probe_rollouts[parent.task_id, assignment.extra["k_b"]]
            attempts = [trial["turns"][-12:] for group in groups for trial in
                        [item for item in group if item["reward"] == 0][:2]]
            prompt = exercise_prompt(parent, assignment, attempts,
                                     plan_len_min=self.config.get("plan_len_min", 5),
                                     plan_len_max=self.config.get("plan_len_max", 80))
        else:
            prompt = ordinary_prompt(parent, assignment, loop.cfg.mode, parent_entry.recent_failures,
                                     plan_len_min=self.config.get("plan_len_min", 5),
                                     plan_len_max=self.config.get("plan_len_max", 80))
        feedback = ""
        total_cost = 0.0
        for revision in range(self.config["max_revisions"] + 1):
            key = f"{assignment.assignment_id}:{sample}:{revision}"
            chosen = seed_for(loop.cfg.seed, key)
            task_id = f"{parent.domain}/generated-{chosen:010}"
            if task_id in pool.entries:
                return pool.task(pool.entries[task_id]), total_cost
            saved = self.saved.get(key)
            if saved is None:
                messages = [{"role": "user", "content": prompt + feedback}]
                with loop.ledger.measure("propose"):
                    answer = await proposer.complete(messages, max_tokens=4096, temperature=1.0,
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
            matches = _BLOCK.findall(saved["text"])
            result = task = None
            error = ""
            try:
                if len(matches) != 1:
                    raise Rejected("Return exactly one <problem> block")
                path = self.out / "problems" / f"{chosen:010}.pddl"
                with loop.ledger.measure("validate"):
                    task = await self.validation.check(
                        matches[0].strip(), parent, pool, task_id=task_id, output=path,
                        depth=int(bool(bottleneck_id)), parent_id=bottleneck_id,
                    )
                    if bottleneck_id and segment_solves(task, parent, assignment):
                        raise Rejected("The original parent segment solves the proposed exercise")
                if loop.cfg.online_calibration:
                    result = loop.online_admission(task)
                else:
                    result = await loop.calibrate_candidate(task, solver, scope=key)
                    if not result.admitted:
                        raise Rejected(f"Solver calibration: {result.verdict}, probes={result.probes}")
            except Rejected as exc:
                error = str(exc)
            identity = (assignment.assignment_id, sample, revision)
            if identity not in self.logged:
                append_jsonl(self.audit, {"assignment_id": assignment.assignment_id, "sample": sample,
                                          "revision": revision, "step": loop.step, "task_id": task_id,
                                          "would_b1_admit": result.would_b1_admit if result else None,
                                          "k_star": result.k_star if result else None,
                                          "n_steps": task.n_steps if task else None,
                                          "api_cost_usd": saved["cost_usd"], "failure": error or None,
                                          "bottleneck_id": bottleneck_id}, fsync=True)
                self.logged.add(identity)
            if not error:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(matches[0].strip() + "\n")
                pool.admit(task, result, assignment=assignment, calibrated=not loop.cfg.online_calibration)
                if not bottleneck_id:
                    loop.save()
                return task, total_cost
            feedback = f"\n\nPrevious submission:\n{saved['text']}\n\nRevise the problem: {error}"
        return None, total_cost

    def start_background(self, loop):
        """Snapshot assignments on the main loop and run API+CPU generation/validation in background."""
        import asyncio
        from random import Random

        cfg = loop.cfg
        if not self.config["model"]:
            raise ValueError("Set proposer.model for periodic PDDL generation")
        endpoint = self.endpoint or environ["AES_PROPOSER_BASE_URL"]
        step = loop.step
        rng = Random(seed_for(cfg.seed, "propose", step))
        work = []
        if loop.bottleneck is not None:
            pending = self._assignments(
                step, "bottleneck",
                lambda: loop.bottleneck.take_pending(cfg.bottleneck.max_new_per_round),
            )
            if any(loop.bottleneck.records[a.assignment_id].status == "pending" for a in pending):
                resumed = loop.bottleneck.take_pending(cfg.bottleneck.max_new_per_round)
                if [a.assignment_id for a in resumed] != [a.assignment_id for a in pending]:
                    raise RuntimeError("Recovered bottleneck schedule differs from saved assignments")
            loop.save()
            for assignment in pending:
                record_id = assignment.extra["bottleneck_id"]
                parent_entry = loop.pool.entries[assignment.parent_task_id]
                parent = loop.pool.task(parent_entry)
                groups = loop.bottleneck.probe_rollouts[parent.task_id, assignment.extra["k_b"]]
                attempts = [trial["turns"][-12:] for group in groups for trial in
                            [item for item in group if item["reward"] == 0][:2]]
                prompt = exercise_prompt(parent, assignment, attempts,
                                         plan_len_min=self.config.get("plan_len_min", 5),
                                         plan_len_max=self.config.get("plan_len_max", 80))
                for sample in range(cfg.bottleneck.exercises_per_bottleneck):
                    if sample in loop.bottleneck.completed_samples.get(record_id, set()):
                        continue
                    work.append((assignment, sample, parent, prompt, record_id))

        def ordinary():
            active = loop.pool.active()
            if not active:
                return
            for index in range(loop.pool.open_slots()):
                entry = rng.choice(active)
                rate = entry.k0_rate
                direction = "simpler" if rate < 0.25 else "harder" if rate > 75 / 100 else "auto"
                yield Assignment(f"ordinary-{step}-{index}", entry.task_id, rate,
                                 direction=direction, domain="pddl")

        for assignment in self._assignments(step, "ordinary", ordinary):
            if assignment.parent_task_id not in loop.pool.entries:
                continue
            parent_entry = loop.pool.entries[assignment.parent_task_id]
            parent = loop.pool.task(parent_entry)
            prompt = ordinary_prompt(parent, assignment, cfg.mode, parent_entry.recent_failures,
                                     plan_len_min=self.config.get("plan_len_min", 5),
                                     plan_len_max=self.config.get("plan_len_max", 80))
            work.append((assignment, 0, parent, prompt, None))

        async def _run():
            results = []
            with manifest.process_mode("generate"):
                async with Client(endpoint, self.config["model"], key_env="AES_PROPOSER_API_KEY", timeout=120) as proposer:
                    for assignment, sample, parent, prompt, bottleneck_id in work:
                        feedback = ""
                        total_cost = 0.0
                        produced = None
                        for revision in range(self.config["max_revisions"] + 1):
                            key = f"{assignment.assignment_id}:{sample}:{revision}"
                            chosen = seed_for(cfg.seed, key)
                            task_id = f"{parent.domain}/generated-{chosen:010}"
                            saved = self.saved.get(key)
                            if saved is None:
                                messages = [{"role": "user", "content": prompt + feedback}]
                                with loop.ledger.measure("propose"):
                                    answer = await proposer.complete(messages, max_tokens=4096,
                                                                     temperature=1.0, seed=chosen)
                                saved = {"key": key, **asdict(answer)}
                                append_jsonl(self.attempts, saved, fsync=True)
                                self.saved[key] = saved
                                loop.ledger.record(BudgetEvent(
                                    timestamp=time(), exp_name=loop.ledger.exp_name, phase="propose", rollouts=1,
                                    api_prompt_tokens=answer.prompt_tokens,
                                    api_completion_tokens=answer.completion_tokens,
                                    api_cost_usd=answer.cost_usd,
                                ))
                            total_cost += saved["cost_usd"]
                            matches = _BLOCK.findall(saved["text"])
                            task = None
                            error = ""
                            try:
                                if len(matches) != 1:
                                    raise Rejected("Return exactly one <problem> block")
                                path = self.out / "problems" / f"{chosen:010}.pddl"
                                with loop.ledger.measure("validate"):
                                    task = await self.validation.check(
                                        matches[0].strip(), parent, loop.pool, task_id=task_id, output=path,
                                        depth=int(bool(bottleneck_id)), parent_id=bottleneck_id,
                                    )
                                    if bottleneck_id and segment_solves(task, parent, assignment):
                                        raise Rejected("The original parent segment solves the proposed exercise")
                            except Rejected as exc:
                                error = str(exc)
                            identity = (assignment.assignment_id, sample, revision)
                            if identity not in self.logged:
                                append_jsonl(self.audit, {
                                    "assignment_id": assignment.assignment_id, "sample": sample,
                                    "revision": revision, "step": step, "task_id": task_id,
                                    "would_b1_admit": None, "k_star": 0 if not error else None,
                                    "n_steps": task.n_steps if task else None,
                                    "api_cost_usd": saved["cost_usd"], "failure": error or None,
                                    "bottleneck_id": bottleneck_id,
                                }, fsync=True)
                                self.logged.add(identity)
                            if not error:
                                path.parent.mkdir(parents=True, exist_ok=True)
                                path.write_text(matches[0].strip() + "\n")
                                produced = task
                                break
                            feedback = f"\n\nPrevious submission:\n{saved['text']}\n\nRevise the problem: {error}"
                        results.append((assignment, sample, bottleneck_id, produced, total_cost))
            return results

        return asyncio.create_task(_run())
