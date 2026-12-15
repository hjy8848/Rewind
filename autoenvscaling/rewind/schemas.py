"""Validated JSON records for REWIND tasks, calibration, training, and budgets."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal, NotRequired

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from typing_extensions import TypedDict

NonNegativeInt = Annotated[int, Field(ge=0)]
NonNegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Reward = Annotated[float, Field(ge=0, le=1)]
CalibrationMode = Literal["filter_only", "rewind", "text_hint"]
BudgetPhase = Literal["propose", "validate", "calibrate", "sft_collect", "train", "eval"]


class JsonRecord(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    def to_json(self) -> str:
        return self.model_dump_json()


def read_jsonl[T: JsonRecord](path: Path, record_type: type[T]) -> Iterator[T]:
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            try:
                yield record_type.model_validate_json(line)
            except ValidationError as error:
                raise ValueError(f"Invalid {record_type.__name__} at {path}:{number}") from error


def _validate_startable(n_steps: int, startable: list[int]) -> None:
    if not startable or startable[0] != 0 or startable != sorted(set(startable)):
        raise ValueError("startable_k must be strictly increasing and begin at 0")
    if startable[-1] >= max(1, n_steps):
        raise ValueError("startable_k must leave at least one step when k is positive")


def progress_score(reward: float, baseline: float) -> float:
    """Normalize a raw test-pass reward by the remaining headroom above baseline e_k."""
    if baseline <= 0.0:
        return reward
    if baseline >= 1.0:
        return 0.0
    return max(0.0, min(1.0, (reward - baseline) / (1.0 - baseline)))


class OracleStep(JsonRecord):
    index: Annotated[int, Field(ge=1)]
    title: str
    script: str
    starts_daemon: bool = False


class ParsedTask(JsonRecord):
    task_id: str
    task_dir: str
    instruction_path: str
    dockerfile_path: str
    test_cmd: str
    preamble: str = ""
    steps: list[OracleStep]
    n_steps: NonNegativeInt
    startable_k: list[NonNegativeInt] = Field(default_factory=lambda: [0])
    sliceable: bool
    task_category: Literal[
        "multi_stage_build",
        "root_cause_debug",
        "forensics_extract",
        "atomic_algorithm",
        "coupled_refactor",
        "ephemeral_state",
        "unknown",
    ] = "unknown"
    validated_3x: bool = False
    empty_sol_score: Reward = 0.0
    prefix_empty_scores: dict[NonNegativeInt, Reward] = Field(default_factory=dict)
    checked_k: list[NonNegativeInt] = Field(default_factory=list)

    @field_validator("prefix_empty_scores", mode="before")
    @classmethod
    def coerce_prefix_score_keys(cls, value: object) -> object:
        if isinstance(value, dict):
            return {int(k) if isinstance(k, str) and k.isdigit() else k: v for k, v in value.items()}
        return value

    def baseline_score(self, k: int) -> float:
        if k == 0:
            return self.empty_sol_score
        if k not in self.prefix_empty_scores:
            raise ValueError(f"Baseline for task {self.task_id} at k={k} has not been measured")
        return self.prefix_empty_scores[k]

    @model_validator(mode="after")
    def validate_steps(self) -> ParsedTask:
        if self.n_steps != len(self.steps):
            raise ValueError("n_steps must match the number of steps")
        if any(step.index != index for index, step in enumerate(self.steps, start=1)):
            raise ValueError("step indexes must be consecutive and begin at 1")
        _validate_startable(self.n_steps, self.startable_k)
        self.checked_k = sorted(set(self.checked_k) | set(self.startable_k))
        _validate_startable(self.n_steps, self.checked_k)
        if self.sliceable != (self.n_steps >= 3 and len(self.startable_k) > 1):
            raise ValueError("sliceable requires at least three steps and a positive startable k")
        return self


class CalibrationProbe(JsonRecord):
    k: NonNegativeInt
    n_rollouts: NonNegativeInt
    rewards: list[Reward]
    mean_reward: Reward
    variance: NonNegativeFloat

    @model_validator(mode="after")
    def validate_rollouts(self) -> CalibrationProbe:
        if len(self.rewards) > self.n_rollouts:
            raise ValueError("rewards cannot outnumber rollouts")
        return self


class CalibrationResult(JsonRecord):
    task_id: str
    mode: CalibrationMode
    admitted: bool
    k_star: NonNegativeInt | None = None
    p0_mean: Reward
    probes: list[CalibrationProbe]
    total_cal_rollouts: NonNegativeInt
    reject_reason: str | None = None
    policy_version: NonNegativeInt | None = None
    would_b1_admit: bool | None = None
    api_cost_usd: NonNegativeFloat = 0.0

    @model_validator(mode="after")
    def validate_admission(self) -> CalibrationResult:
        if self.admitted != (self.k_star is not None):
            raise ValueError("k_star is required exactly when the task is admitted")
        if self.mode == "filter_only" and self.k_star not in (0, None):
            raise ValueError("filter_only can only admit k=0")
        return self


class StaircaseGroup(TypedDict):
    global_step: NonNegativeInt
    k_used: NonNegativeInt
    is_primary_k: bool
    mean: Reward
    var: NonNegativeFloat
    full_success_rate: NotRequired[Reward]


class ProbeStat(JsonRecord):
    groups: NonNegativeInt = 0
    rollouts: NonNegativeInt = 0
    full_successes: NonNegativeInt = 0


class StaircaseState(JsonRecord):
    task_id: str
    n_steps: NonNegativeInt
    startable_k: list[NonNegativeInt]
    k_star: NonNegativeInt
    initial_k_star: NonNegativeInt
    consecutive_high: NonNegativeInt = 0
    consecutive_low: NonNegativeInt = 0
    pending_probe_k: NonNegativeInt | None = None
    rewind_cooldown: NonNegativeInt = 0
    mastered_zero: bool = False
    sampling_weight: NonNegativeFloat = 1.0
    history: list[StaircaseGroup] = Field(default_factory=list)
    probe_stats: dict[NonNegativeInt, ProbeStat] = Field(default_factory=dict)
    bottleneck_id: str | None = None
    depth: NonNegativeInt = 0
    parent_bottleneck_id: str | None = None
    online_pending: bool = False
    online_k0_mean: Reward | None = None
    online_search_groups: NonNegativeInt | None = None
    online_reject_reason: str | None = None

    @field_validator("probe_stats", mode="before")
    @classmethod
    def coerce_probe_keys(cls, value: object) -> object:
        if isinstance(value, dict):
            return {int(k) if isinstance(k, str) and k.isdigit() else k: v for k, v in value.items()}
        return value

    @model_validator(mode="after")
    def validate_starts(self) -> StaircaseState:
        _validate_startable(self.n_steps, self.startable_k)
        if self.k_star not in self.startable_k or self.initial_k_star not in self.startable_k:
            raise ValueError("k_star and initial_k_star must be in startable_k")
        if self.pending_probe_k is not None and self.pending_probe_k not in self.startable_k:
            raise ValueError("pending_probe_k must be in startable_k")
        return self


class BottleneckRecord(JsonRecord):
    bottleneck_id: str
    task_id: str
    k_b: NonNegativeInt
    k_star: NonNegativeInt
    segment_steps: list[int]
    triggered_step: NonNegativeInt
    probe_groups: NonNegativeInt
    probe_rollouts: NonNegativeInt
    probe_full_successes: NonNegativeInt
    k_star_full_success_rate: Reward
    status: Literal[
        "pending", "generating", "training", "retesting", "unlocked", "unresolved",
        "generation_failed",
    ] = "pending"
    exercise_task_ids: list[str] = Field(default_factory=list)
    exercise_groups_trained: NonNegativeInt = 0
    phase_started_step: NonNegativeInt = 0
    last_training_update: NonNegativeInt | None = None
    unresolved_reason: str | None = None
    retests: NonNegativeInt = 0
    retest_results: list[dict] = Field(default_factory=list)
    api_cost_usd: NonNegativeFloat = 0.0


class BudgetEvent(JsonRecord):
    model_config = ConfigDict(frozen=True)

    timestamp: NonNegativeFloat
    exp_name: Annotated[str, Field(min_length=1)]
    phase: BudgetPhase
    gpu_seconds: NonNegativeFloat = 0.0
    solver_tool_gpu_seconds: NonNegativeFloat = 0.0
    rollouts: NonNegativeInt = 0
    api_prompt_tokens: NonNegativeInt = 0
    api_completion_tokens: NonNegativeInt = 0
    api_cost_usd: NonNegativeFloat = 0.0
