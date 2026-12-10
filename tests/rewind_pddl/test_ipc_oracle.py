"""Run the P0 acceptance check on a seeded sample of official training problems."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

import pytest

pytest.importorskip("pddl")

from autoenvscaling.rewind_pddl.data.ipc import CORE, verify_source
from autoenvscaling.rewind_pddl.pddl.executor import Executor
from autoenvscaling.rewind_pddl.pddl.parser import parse_domain, parse_problem
from autoenvscaling.rewind_pddl.planner import solve


@pytest.mark.parametrize("name", CORE)
def test_ipc_plans_agree_with_unified_planning(name):
    if "REWIND_IPC2023" not in os.environ:
        pytest.skip("Set REWIND_IPC2023 to validate against IPC 2023")
    pytest.importorskip("unified_planning")
    from unified_planning.engines.plan_validator import SequentialPlanValidator
    from unified_planning.engines.results import ValidationResultStatus
    from unified_planning.io import PDDLReader

    source = Path(os.environ["REWIND_IPC2023"]).resolve()
    verify_source(source)
    domain_path = source / name / "domain.pddl"
    domain = parse_domain(domain_path)
    paths = sorted((source / name / "training").glob("*/*.pddl"))
    Random(0).shuffle(paths)
    # The Fast Downward driver cannot apply a memory cap on macOS.
    memory = int(os.environ.get("REWIND_IPC_TEST_MEMORY_MB", "2048")) or None

    def plan_for(path):
        return solve(domain_path, path, memory_mb=memory)

    reader = PDDLReader()
    validator = SequentialPlanValidator()
    validated = attempted = 0
    for offset in range(0, len(paths), 6):
        block = paths[offset:offset + 6]
        with ThreadPoolExecutor(max_workers=6) as workers:
            for path, plan in zip(block, workers.map(plan_for, block), strict=True):
                attempted += 1
                if plan is None:
                    continue
                problem = parse_problem(path, domain)
                executor = Executor(domain, problem)
                ours = executor.goal_reached(executor.run(problem.init, plan))
                up_problem = reader.parse_problem(str(domain_path), str(path))
                plan_text = "\n".join(f"({' '.join(action)})" for action in plan)
                up_plan = reader.parse_plan_string(up_problem, plan_text)
                theirs = validator.validate(up_problem, up_plan).status == ValidationResultStatus.VALID
                assert ours and theirs, f"{name}/{path.name}: executor={ours}, validator={theirs}"
                validated += 1
                if validated == 50:
                    print(f"{name}: 50 agreements from {attempted} seeded candidates")
                    return
    pytest.fail(f"{name}: {validated} solvable instances from {attempted} seeded candidates")
