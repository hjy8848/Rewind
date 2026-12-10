"""Stateless Solver prompt for one planning turn."""

from ..pddl.model import Problem, State
from ..pddl.render import facts


def system_prompt(action_rules: str, max_actions: int) -> str:
    return f"""You are a planning agent. You act in a world described in PDDL.
Rules (action schemas):
{action_rules}
Each turn you see the current state and the goal. Reply with your next action(s)
inside <actions></actions>, one action per line in the form (name arg1 arg2 ...).
You may give at most {max_actions} action(s) per turn. Actions are executed in order;
execution stops at the first illegal action."""


def user_prompt(problem: Problem, state: State, recent: list[str], budget_left: int) -> str:
    history = "\n".join(recent[-3:]) or "none"
    return f"""Goal:
{facts(problem.goal_pos, problem.goal_neg)}

Current state:
{facts(state)}

Recent actions (oldest first):
{history}
Remaining action budget: {budget_left}"""
