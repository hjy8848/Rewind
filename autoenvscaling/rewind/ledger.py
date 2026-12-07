"""Append-only experiment budget accounting."""

from __future__ import annotations

import math
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, time

from autoenvscaling.rewind.schemas import BudgetEvent, BudgetPhase, read_jsonl


@dataclass(frozen=True)
class BudgetTotals:
    gpu_seconds: float
    rollouts: int
    api_prompt_tokens: int
    api_completion_tokens: int
    api_cost_usd: float


class BudgetLedger:
    def __init__(self, path: Path, exp_name: str, gpu_hours_total: float, *, gpus: int = 0):
        if not math.isfinite(gpu_hours_total) or gpu_hours_total < 0:
            raise ValueError("gpu_hours_total must be finite and nonnegative")
        self.path = Path(path)
        self.exp_name = exp_name
        self.gpu_hours_total = gpu_hours_total
        if type(gpus) is not int or gpus < 0:
            raise ValueError("gpus must be a nonnegative integer")
        self.gpus = gpus
        self._active: Counter[BudgetPhase] = Counter()
        self._since = monotonic()

    def _elapsed(self, now: float) -> dict[BudgetPhase, float]:
        # A training window includes review and generation. Charge their wall time
        # to their own phases, and split concurrent phase time once per allocation.
        phases = [phase for phase in self._active if phase != "train"] or list(self._active)
        return {phase: (now - self._since) * self.gpus / len(phases) for phase in phases}

    def _checkpoint(self) -> None:
        now = monotonic()
        for phase, elapsed in self._elapsed(now).items():
            if elapsed > 0:
                self.record(BudgetEvent(timestamp=time(), exp_name=self.exp_name,
                                        phase=phase, gpu_seconds=elapsed))
        self._since = now

    @contextmanager
    def measure(self, phase: BudgetPhase):
        self._checkpoint()
        self._active[phase] += 1
        try:
            yield
        finally:
            self._checkpoint()
            self._active[phase] -= 1
            if not self._active[phase]:
                del self._active[phase]

    def record(self, event: BudgetEvent) -> None:
        if event.exp_name != self.exp_name:
            raise ValueError("event exp_name must match the ledger experiment")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(event.to_json() + "\n")

    def totals(self, *, phase: BudgetPhase | None = None) -> BudgetTotals:
        records = read_jsonl(self.path, BudgetEvent) if self.path.exists() else ()
        events = [event for event in records
                  if event.exp_name == self.exp_name and (phase is None or event.phase == phase)]
        return BudgetTotals(
            gpu_seconds=(math.fsum(event.gpu_seconds for event in events)
                         + sum(seconds for key, seconds in self._elapsed(monotonic()).items()
                               if phase is None or key == phase)),
            rollouts=sum(event.rollouts for event in events),
            api_prompt_tokens=sum(event.api_prompt_tokens for event in events),
            api_completion_tokens=sum(event.api_completion_tokens for event in events),
            api_cost_usd=math.fsum(event.api_cost_usd for event in events),
        )

    def should_stop(self) -> bool:
        return self.totals().gpu_seconds >= self.gpu_hours_total * 3600
