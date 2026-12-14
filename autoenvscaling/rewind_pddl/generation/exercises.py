"""Bottleneck assignment and exercise-specific validation for PDDL."""

import json

from autoenvscaling.trajectories.schema import Assignment

from ..pddl.executor import Executor
from ..pddl.render import atom, facts
from ..planner import problem_source


def assignment_builder(record, _parent_dir):
    return Assignment(record.bottleneck_id, record.task_id,
                      record.probe_full_successes / record.probe_rollouts,
                      direction="bottleneck", domain="pddl",
                      extra={"bottleneck_id": record.bottleneck_id, "k_b": record.k_b,
                             "k_star": record.k_star, "k_b_full_successes": record.probe_full_successes,
                             "k_star_full_success_rate": record.k_star_full_success_rate})


def exercise_prompt(parent, assignment, attempts, *, plan_len_min: int = 5, plan_len_max: int = 80):
    k_b, k_star = assignment.extra["k_b"], assignment.extra["k_star"]
    before, after = parent.state_at(k_b), parent.state_at(k_star)
    actions = "\n".join(atom(action) for action in parent.plan[k_b:k_star])
    target_min = max(plan_len_min, 6)
    target_max = min(plan_len_max, 20)
    return f"""Domain:
{parent.model.source}

Parent problem at the bottleneck:
{problem_source(parent.problem, before)}

Oracle actions:
{actions}

Added facts:
{facts(after - before)}

Deleted facts:
{facts(before - after)}

Failed attempts:
{json.dumps(attempts, ensure_ascii=False)}

Full successes at the bottleneck: {assignment.extra["k_b_full_successes"]}
Success rate at the easier start: {assignment.extra["k_star_full_success_rate"]}

Write ONE new valid PDDL problem for the same domain that trains the capability needed for these actions.
Requirements:
- Start from a modification of the given state: change objects, positions, counts or the goal so that the given action sequence does not solve your problem.
- Keep it focused on this capability, but ensure its shortest valid plan has between {plan_len_min} and {plan_len_max} actions (aim for {target_min}–{target_max} actions; do NOT create trivial 2–4 step problems).
- Output EXACTLY ONE `<problem>...</problem>` block containing ONLY the raw PDDL `(define (problem ...) ...)` text (no markdown code fences inside, no second `<problem>` tag anywhere in your response)."""


def segment_solves(candidate, parent, assignment):
    start, stop = assignment.extra["k_b"], assignment.extra["k_star"]
    executor = Executor(candidate.model, candidate.problem)
    state = candidate.problem.init
    for action in parent.plan[start:stop]:
        if executor.check(state, action) is not None:
            return False
        state = executor.apply(state, action)
    return executor.goal_reached(state)
