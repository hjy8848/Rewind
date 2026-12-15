"""Run the official compiled reference in a private AppWorld Python session."""

import ast
from contextlib import contextmanager
from hashlib import sha256

from .world import application_state, evaluation, open_world, train_ids


class OracleError(RuntimeError):
    """A trusted reference could not be stepped or replayed."""


def instrument_reference(source: str) -> str:
    """Insert checkpoints between complete statements, keeping the original function scope."""
    module = ast.parse(source)
    functions = [node for node in module.body
                 if isinstance(node, ast.FunctionDef) and node.name == "solution"]
    if len(functions) != 1:
        raise OracleError("Expected one compiled solution function")
    solution, = functions
    if any(isinstance(node, (ast.Yield, ast.YieldFrom)) for node in ast.walk(solution)):
        raise OracleError("Expected the SDK's synchronous compiled solution")
    body = []
    for index, statement in enumerate(solution.body, 1):
        body.append(statement)
        body.append(ast.Expr(value=ast.Yield(value=ast.Constant(index))))
    solution.body = body
    ast.fix_missing_locations(module)
    return ast.unparse(module)


@contextmanager
def private_shell(world):
    """Share the World APIs and database while keeping reference inputs out of the Solver REPL."""
    original = world.shell
    private = type(original)(config=original.config)
    private.user_ns.update({
        name: original.user_ns[name] for name in (
            "apis", "requester", "Date", "DateTime", "Time", "pendulum",
        )
    })
    original_log = list(world.environment_io)
    original_count = world.num_interactions
    original_requests = list(world.requester.requests)
    world.shell = private
    try:
        yield
    finally:
        world.shell = original
        world.environment_io[:] = original_log
        world.num_interactions = original_count
        world.requester.requests[:] = original_requests
        world.requester.reset_request_count()
        world.save_logs()


class OracleReplay:
    """A per-world reference reconstructed from the official solution on demand."""

    def __init__(self, world):
        self.world = world
        ground_truth = world.task.ground_truth
        if ground_truth is None or not ground_truth.compiled_solution_code:
            raise OracleError("No compiled reference in the official training task")
        self.source = ground_truth.compiled_solution_code
        self.source_hash = sha256(self.source.encode()).hexdigest()
        self.calls = 0
        self.statement = 0

    def _execute(self, code):
        before = len(self.world.requester.requests)
        observation = self.world.execute(code)
        self.calls += len(self.world.requester.requests) - before
        if observation.startswith(("Execution failed.", "No code available")):
            raise OracleError(observation.strip().splitlines()[-1][:300])
        return observation

    def initialize(self):
        self._execute(instrument_reference(self.source) + "\nrewind_reference = solution(apis, requester)")

    def advance(self) -> int:
        observation = self._execute('print("rewind_checkpoint:", next(rewind_reference, 0))')
        label, separator, index = observation.strip().splitlines()[-1].partition(":")
        if label != "rewind_checkpoint" or not separator or not index.strip().isdigit():
            raise OracleError("No checkpoint returned by compiled reference")
        self.statement = int(index)
        return self.statement

    def reach(self, statement: int):
        while self.statement != statement:
            if not self.advance() or self.statement > statement:
                raise OracleError(f"Reference exited before statement {statement}")


def replay_for_solver(world, *, statement: int, source_hash: str, state_hash: str) -> None:
    """Materialize a validated prefix and hand off only its persisted app database state."""
    if statement == 0:
        if application_state(world) != state_hash:
            raise OracleError("The initial state differs from the validated state")
        return
    with private_shell(world):
        oracle = OracleReplay(world)
        if oracle.source_hash != source_hash:
            raise OracleError("The task's compiled solution differs from the validated reference")
        oracle.initialize()
        oracle.reach(statement)
        if application_state(world) != state_hash:
            raise OracleError("The replayed app state differs from the validated prefix")
        if world.task_completed():
            raise OracleError("The reference prefix has already finished the task")


def verify_task(task_id: str, *, experiment: str, seed: int, timeout: int) -> dict:
    if task_id not in train_ids():
        raise ValueError(f"Task {task_id} is outside the official train split")

    def fresh(label):
        return open_world(task_id, experiment=f"{experiment}/{label}", seed=seed, timeout=timeout)

    with fresh("reference") as world:
        with private_shell(world):
            oracle = OracleReplay(world)
            metadata = world.task.ground_truth.metadata
            row = {"task_id": task_id, "difficulty": metadata["difficulty"],
                   "official_api_calls": metadata.get("num_api_calls"),
                   "official_solution_lines": metadata.get("num_solution_code_lines"),
                   "compiled_lines": len(oracle.source.splitlines()),
                   "source_sha256": oracle.source_hash}
            oracle.initialize()
            previous = application_state(world)
            boundaries = []
            statements = 0
            while index := oracle.advance():
                statements += 1
                state = application_state(world)
                if state != previous and not world.task_completed():
                    boundaries.append((index, state))
                previous = state
            full = evaluation(world)
            row.update(replayed=full["success"], replay_api_calls=oracle.calls,
                       replay_statements=statements, full=full)

    if not row["replayed"]:
        return {**row, "starts": [], "probes": []}

    with fresh("initial") as world:
        initial_state = application_state(world)
        baseline = evaluation(world)
    row["initial"] = baseline
    if baseline["success"] or baseline["completed"]:
        return {**row, "starts": [], "probes": []}

    starts = [{"k": 0, "statement": 0, "state_sha256": initial_state}]
    probes = []
    for statement, expected_state in boundaries:
        with fresh(f"prefix-{statement}") as world:
            with private_shell(world):
                oracle = OracleReplay(world)
                oracle.initialize()
                oracle.reach(statement)
                prefix_matches = application_state(world) == expected_state
                prefix = evaluation(world)
        probe = {"statement": statement, "prefix": prefix, "prefix_matches": prefix_matches}
        probes.append(probe)
        if not prefix_matches or prefix["success"] or prefix["completed"]:
            continue
        with fresh(f"suffix-{statement}") as world:
            with private_shell(world):
                oracle = OracleReplay(world)
                oracle.initialize()
                oracle.reach(statement)
                suffix_matches = application_state(world) == expected_state
                while oracle.advance():
                    pass
                suffix = evaluation(world)
        probe.update(suffix=suffix, suffix_prefix_matches=suffix_matches)
        if suffix_matches and suffix["success"]:
            starts.append({"k": len(starts), "statement": statement, "state_sha256": expected_state})

    return {**row, "starts": starts, "probes": probes,
            "expert_steps": len(boundaries) + 1}
