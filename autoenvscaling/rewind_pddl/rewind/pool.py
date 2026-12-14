"""A small independent pool using the interfaces required by the staircase."""

from dataclasses import asdict, dataclass, field
from pathlib import Path

from autoenvscaling.pool import ACTIVE, RESERVE, RETIRED
from autoenvscaling.rewind.schemas import StaircaseState

from ..pddl.parser import parse_domain, parse_problem
from ..solver.episode import PDDLTrajectory
from .task import PDDLTask


@dataclass
class Entry:
    task_id: str
    status: str
    exposures: int = 0
    assignment_id: str | None = None
    trajectory_id: str | None = None
    recent_failures: list[dict] = field(default_factory=list)
    k0_rate: float = 0.5
    calibrated: bool = True
    would_b1_admit: bool | None = None
    searching_k: bool = False
    search_groups: int = 0


class PDDLPool:
    def __init__(self, capacity: int, data: Path, *, held_out=(), extra_capacity=0):
        self.capacity, self.data = capacity, data
        self.extra_capacity = extra_capacity
        self.entries: dict[str, Entry] = {}
        self.staircase: dict[str, StaircaseState] = {}
        self.held_out = set(held_out)
        self._tasks: dict[str, PDDLTask] = {}
        self.cached: dict[str, tuple[int, list[PDDLTrajectory]]] = {}

    def task(self, entry: Entry) -> PDDLTask:
        return self._tasks[entry.task_id]

    def active(self) -> list[Entry]:
        return [entry for entry in self.entries.values() if entry.status == ACTIVE]

    def open_slots(self) -> int:
        return max(0, self.capacity - len(self.active()))

    def admit(self, task, result, *, assignment=None, calibrated: bool = True) -> Entry:
        if task.task_id in self.held_out or not result.admitted:
            raise ValueError(f"Cannot admit {task.task_id}")
        if task.task_id in self.entries:
            return self.entries[task.task_id]
        active = self.active()
        exercises = sum(self._tasks[entry.task_id].depth > 0 for entry in active)
        status = ACTIVE if self.open_slots() or (task.depth and exercises < self.extra_capacity) else RESERVE
        entry = Entry(task.task_id, status, assignment_id=assignment.assignment_id if assignment else None,
                      trajectory_id=task.task_id,
                      k0_rate=next((probe["mean"] for probe in result.probes if probe["k"] == 0), 0.5),
                      calibrated=calibrated,
                      would_b1_admit=result.would_b1_admit if calibrated else None)
        self.entries[task.task_id], self._tasks[task.task_id] = entry, task
        self.staircase[task.task_id] = StaircaseState(
            task_id=task.task_id, n_steps=task.n_steps, startable_k=task.startable_k,
            k_star=result.k_star, initial_k_star=result.k_star, depth=task.depth,
            parent_bottleneck_id=task.parent_bottleneck_id,
        )
        self.cached[task.task_id] = result.policy_version, result.first_group
        return entry

    def sample(self, n, rng, *, priority=None, slots=0, exclude=()):
        available = {e.task_id for e in self.active()} - set(exclude)
        selected = list(priority(available, min(n, slots))) if priority and slots else []
        candidates = sorted(available - set(selected))
        while candidates and len(selected) < n:
            weights = [self.staircase[task_id].sampling_weight for task_id in candidates]
            if not any(weights):
                break
            selected.append(candidates.pop(rng.choices(range(len(candidates)), weights)[0]))
        return [self.entries[task_id] for task_id in selected]

    def snapshot(self) -> dict:
        return {
            "entries": [asdict(e) for e in self.entries.values()],
            "tasks": {tid: {"path": str(t.problem_path), "domain": t.domain, "plan": t.plan,
                            "depth": t.depth, "parent_bottleneck_id": t.parent_bottleneck_id}
                      for tid, t in self._tasks.items()},
            "staircase": {tid: state.model_dump(mode="json") for tid, state in self.staircase.items()},
            "cached": {tid: [version, [asdict(t) for t in trials]]
                       for tid, (version, trials) in self.cached.items()},
        }

    def restore(self, snapshot):
        self.entries = {row["task_id"]: Entry(**row) for row in snapshot["entries"]}
        self.staircase = {tid: StaircaseState.model_validate(row) for tid, row in snapshot["staircase"].items()}
        self.cached = {tid: (version, [PDDLTrajectory(**t) for t in trials])
                       for tid, (version, trials) in snapshot["cached"].items()}
        domains = {}
        self._tasks.clear()
        for tid, row in snapshot["tasks"].items():
            name = row["domain"]
            path = Path(row["path"])
            if "test" in path.resolve().parts or "testing" in path.resolve().parts:
                raise AssertionError(f"Official test task in training snapshot: {path}")
            if name not in domains:
                domains[name] = parse_domain(self.data / name / "domain.pddl")
            domain = domains[name]
            self._tasks[tid] = PDDLTask(tid, name, path, domain, parse_problem(path, domain),
                                        [tuple(a) for a in row["plan"]], row["depth"],
                                        row["parent_bottleneck_id"])

    def promote(self):
        for entry in self.entries.values():
            if not self.open_slots():
                break
            if entry.status == RESERVE:
                entry.status = ACTIVE

    def retire(self, task_id):
        self.entries[task_id].status = RETIRED
        self.cached.pop(task_id, None)
