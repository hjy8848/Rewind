"""Run Fast Downward in a temporary directory and distinguish search outcomes."""

import math
import os
import re
import shutil
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from .pddl.model import Domain, GroundAction, Problem, State

type PlanStatus = Literal["solved", "unsolvable", "timeout", "out_of_memory", "incomplete"]


@dataclass(frozen=True)
class PlanResult:
    status: PlanStatus
    plan: list[GroundAction] | None = None


def _run(domain: Path, problem: Path, work: Path, *, timeout_s: float,
         config: str, memory_mb: int | None) -> PlanResult:
    executable = shutil.which(os.environ.get("FAST_DOWNWARD", "fast-downward.py"))
    if executable is None:
        raise FileNotFoundError("Set FAST_DOWNWARD to the installed fast-downward.py driver")
    command = [executable, "--alias", config, "--overall-time-limit", f"{math.ceil(timeout_s)}s"]
    if memory_mb is not None:
        command.extend(("--overall-memory-limit", f"{memory_mb}M"))
    command.extend((str(domain.resolve()), str(problem.resolve())))
    with (work / "planner.log").open("w+") as log:
        with subprocess.Popen(command, cwd=work, stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=True) as process:
            try:
                code = process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                code = 23
        plans = sorted(work.glob("sas_plan*"), key=lambda p: int(p.suffix[1:] or 0))
        if plans:
            plan = []
            for line in plans[-1].read_text().splitlines():
                action = line.split(";", 1)[0].strip().lower()
                if not action:
                    continue
                if not re.fullmatch(r"\([^()]+\)", action):
                    raise ValueError(f"Invalid Fast Downward plan line: {line}")
                plan.append(tuple(action[1:-1].split()))
            return PlanResult("solved", plan)
        match code:
            case 10 | 11:
                return PlanResult("unsolvable")
            case 21 | 23:
                return PlanResult("timeout")
            case 20 | 22 | 24:
                return PlanResult("out_of_memory")
            case 12:
                return PlanResult("incomplete")
            case _:
                log.seek(0)
                raise RuntimeError(f"Fast Downward exited with {code}: {log.read()[-2000:]}")


def solve(domain_path: Path, problem_path: Path, *, timeout_s: float = 60,
          config: str = "lama-first", memory_mb: int | None = 2048) -> list[GroundAction] | None:
    with TemporaryDirectory(prefix="rewind-pddl-") as work:
        return _run(domain_path, problem_path, Path(work), timeout_s=timeout_s,
                    config=config, memory_mb=memory_mb).plan


def _fact(fact) -> str:
    return f"({' '.join(fact)})"


def problem_source(problem: Problem, state: State) -> str:
    objects = " ".join(f"{name} - {kind}" for name, kind in sorted(problem.objects.items()))
    init = " ".join(_fact(fact) for fact in sorted(state))
    goal = " ".join([*map(_fact, sorted(problem.goal_pos)),
                     *(f"(not {_fact(fact)})" for fact in sorted(problem.goal_neg))])
    return (f"(define (problem {problem.name}) (:domain {problem.domain_name})\n"
            f" (:objects {objects})\n (:init {init})\n (:goal (and {goal})))\n")


def solve_from_state(domain: Domain, problem: Problem, state: State, *,
                     timeout_s: float = 2, memory_mb: int | None = 2048) -> PlanResult:
    if domain.name != problem.domain_name:
        raise ValueError(f"Problem refers to {problem.domain_name}, expected {domain.name}")
    with TemporaryDirectory(prefix="rewind-pddl-") as work:
        directory = Path(work)
        task = directory / "problem.pddl"
        domain_path = directory / "domain.pddl"
        domain_path.write_text(domain.source, encoding="utf-8")
        task.write_text(problem_source(problem, state), encoding="utf-8")
        return _run(domain_path, task, directory, timeout_s=timeout_s,
                    config="lama-first", memory_mb=memory_mb)
