"""Run PDDL actions through AutoPlanBench's raw PDDL environment."""

import atexit
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from ..planner import problem_source
from .render import atom

_CONSTRUCTOR_LOCK = Lock()


@contextmanager
def open_environment(domain, problem, state):
    from llm_planning.raw_pddl_input import raw_pddl_env

    val = Path(os.environ["VAL"])
    if not (val / "validate").is_file():
        raise FileNotFoundError(f"Set VAL to the directory containing AutoPlanBench's validate binary: {val}")
    with TemporaryDirectory(prefix="rewind-apb-") as path:
        directory = Path(path)
        domain_file = directory / "domain.pddl"
        instance_file = directory / "instance.pddl"
        domain_file.write_text(domain.source, encoding="utf-8")
        instance_file.write_text(problem_source(problem, state), encoding="utf-8")
        # AutoPlanBench stores its configured scratch paths on the instance at construction.
        with _CONSTRUCTOR_LOCK:
            previous = raw_pddl_env.TEMP_DIR
            raw_pddl_env.TEMP_DIR = path
            try:
                env = raw_pddl_env.RawPDDLEnvironment(str(instance_file), str(domain_file))
            finally:
                raw_pddl_env.TEMP_DIR = previous
        try:
            yield env
        finally:
            atexit.unregister(env.remove_temp_files)


def step(env, state, action):
    feedback, executed, reached = env.step(atom(action))
    if not executed:
        return state, feedback, reached
    next_state = frozenset(tuple(fact.strip()[1:-1].split()) for fact in env.facts_current_state)
    return next_state, None, reached
