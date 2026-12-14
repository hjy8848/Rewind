"""B1 filtering and REWIND's ordered search over validated starts."""

from dataclasses import dataclass
from statistics import fmean, pstdev

from ..solver.episode import PDDLTrajectory

LOW, HIGH, MIN_STD, MARGIN = 0.25, 0.75, 0.1, 0.15


def coarse_grid(starts: list[int], n_steps: int) -> list[int]:
    if len(starts) <= 4:
        return starts
    grid = {min(starts, key=lambda k: abs(k - n_steps * fraction))
            for fraction in (0.25, 0.5, 0.75)}
    return sorted(grid | {starts[-1]})


@dataclass
class Calibration:
    k_star: int | None
    verdict: str
    would_b1_admit: bool
    probes: list[dict]
    first_group: list[PDDLTrajectory]
    policy_version: int

    @property
    def admitted(self) -> bool:
        return self.k_star is not None


async def calibrate(task, draw, *, mode: str, policy_version: int) -> Calibration:
    records: dict[int, dict] = {}
    trials: dict[int, list[PDDLTrajectory]] = {}

    async def probe(k, n):
        current = trials.setdefault(k, [])
        n_existing = len(current)
        if n_existing < n:
            current.extend(await draw(k, n - n_existing, "initial" if not n_existing else "confirm"))
        scores = [t.reward for t in current if t.reward is not None]
        if len(scores) < n:
            current.extend(await draw(k, n - len(scores), f"repair-{n}"))
            scores = [t.reward for t in current if t.reward is not None]
        if len(scores) < n:
            raise RuntimeError(f"{task.task_id} at k={k}: received {len(scores)}/{n} scored trials")
        records[k] = {"k": k, "n": len(scores), "mean": fmean(scores), "std": pstdev(scores)}
        return records[k]

    def decision(row):
        if row["mean"] < LOW:
            return "too_hard"
        if row["mean"] > HIGH:
            return "too_easy"
        return "admitted" if row["std"] >= MIN_STD else "zero_variance"

    def result(k, verdict, would_b1=False):
        return Calibration(k, verdict, would_b1, list(records.values()),
                           trials[k] if k is not None else [], policy_version)

    zero = await probe(0, 4)
    if min(abs(zero["mean"] - LOW), abs(zero["mean"] - HIGH)) <= MARGIN + 1e-12:
        zero = await probe(0, 8)
    verdict = decision(zero)
    if verdict == "admitted":
        return result(0, verdict, True)
    if mode == "b1" or verdict != "too_hard":
        return result(None, verdict)
    lower, upper = 0, None
    for k in coarse_grid(task.startable_k[1:], task.n_steps):
        if (await probe(k, 4))["mean"] >= LOW:
            upper = k
            break
        lower = k
    if upper is None:
        return result(None, "unrecoverable")
    chosen = None
    for k in task.startable_k:
        if lower < k < upper and LOW <= (await probe(k, 4))["mean"] <= HIGH:
            chosen = k
            break
    if chosen is None and records[upper]["mean"] <= HIGH:
        chosen = upper
    if chosen is None:
        return result(None, "unrecoverable")
    verdict = decision(await probe(chosen, 8))
    return result(chosen, "admitted") if verdict == "admitted" else result(None, verdict)
