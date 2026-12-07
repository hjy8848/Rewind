"""Append-only experiment budget accounting."""

from __future__ import annotations

import math
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, time

from pydantic import ValidationError

from autoenvscaling.rewind.schemas import BudgetEvent, BudgetPhase


@dataclass
class _PhaseAccum:
    gpu_seconds: float = 0.0
    rollouts: int = 0
    api_prompt_tokens: int = 0
    api_completion_tokens: int = 0
    api_cost_usd: float = 0.0

    def add(self, event: BudgetEvent) -> None:
        self.gpu_seconds += event.gpu_seconds
        self.rollouts += event.rollouts
        self.api_prompt_tokens += event.api_prompt_tokens
        self.api_completion_tokens += event.api_completion_tokens
        self.api_cost_usd += event.api_cost_usd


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
        self._synced_offset = 0
        self._synced_lines = 0
        self._by_phase: dict[BudgetPhase, _PhaseAccum] = {}

    def _reset_cache(self) -> None:
        self._synced_offset = 0
        self._synced_lines = 0
        self._by_phase.clear()

    def _sync_from_disk(self) -> None:
        if not self.path.exists():
            self._reset_cache()
            return
        size = self.path.stat().st_size
        if size < self._synced_offset:
            self._reset_cache()
        if size == self._synced_offset:
            return
        with self.path.open("rb") as stream:
            stream.seek(self._synced_offset)
            while True:
                raw = stream.readline()
                if not raw:
                    break
                self._synced_lines += 1
                try:
                    event = BudgetEvent.model_validate_json(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValidationError) as error:
                    raise ValueError(
                        f"Invalid BudgetEvent at {self.path}:{self._synced_lines}"
                    ) from error
                if event.exp_name == self.exp_name:
                    accum = self._by_phase.setdefault(event.phase, _PhaseAccum())
                    accum.add(event)
                self._synced_offset = stream.tell()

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
        self._sync_from_disk()
        accums = (
            [self._by_phase[phase]] if phase is not None and phase in self._by_phase
            else [] if phase is not None
            else list(self._by_phase.values())
        )
        return BudgetTotals(
            gpu_seconds=(math.fsum(a.gpu_seconds for a in accums)
                         + sum(seconds for key, seconds in self._elapsed(monotonic()).items()
                               if phase is None or key == phase)),
            rollouts=sum(a.rollouts for a in accums),
            api_prompt_tokens=sum(a.api_prompt_tokens for a in accums),
            api_completion_tokens=sum(a.api_completion_tokens for a in accums),
            api_cost_usd=math.fsum(a.api_cost_usd for a in accums),
        )

    def should_stop(self) -> bool:
        return self.totals().gpu_seconds >= self.gpu_hours_total * 3600
