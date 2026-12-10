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


def exercise_prompt(parent, assignment, attempts):
    k_b, k_star = assignment.extra["k_b"], assignment.extra["k_star"]
    before, after = parent.state_at(k_b), parent.state_at(k_star)
    actions = "\n".join(atom(action) for action in parent.plan[k_b:k_star])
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

Write ONE new problem for the same domain that trains the capability needed for these actions.
Start from a modification of the given state: change objects, positions, counts or the goal so that
the given action sequence does not solve your problem. Keep it focused on this capability; do not
include the rest of the parent problem. Output the problem inside <problem></problem>."""


def segment_solves(candidate, parent, assignment):
    start, stop = assignment.extra["k_b"], assignment.extra["k_star"]
    executor = Executor(candidate.model, candidate.problem)
    state = candidate.problem.init
    for action in parent.plan[start:stop]:
        if executor.check(state, action) is not None:
            return False
        state = executor.apply(state, action)
    return executor.goal_reached(state)
