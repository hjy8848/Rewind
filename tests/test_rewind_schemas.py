import pytest
from pydantic import ValidationError

from autoenvscaling.rewind.schemas import (
    BudgetEvent,
    CalibrationProbe,
    CalibrationResult,
    OracleStep,
    ParsedTask,
    StaircaseState,
)


@pytest.fixture
def task_fields():
    return {
        "task_id": "task",
        "task_dir": "tasks/task",
        "instruction_path": "instruction.md",
        "dockerfile_path": "environment/Dockerfile",
        "test_cmd": "bash /tests/test.sh",
        "steps": [OracleStep(index=i, title=f"step {i}", script=f"touch file-{i}\n")
                  for i in range(1, 4)],
        "n_steps": 3,
        "startable_k": [0, 2],
        "sliceable": True,
    }


def test_json_roundtrip_preserves_nested_schemas_and_unicode(task_fields):
    task_fields["steps"][0].title = "创建输出"
    task = ParsedTask(**task_fields)
    probe = CalibrationProbe(k=2, n_rollouts=2, rewards=[0.0, 1.0], mean_reward=0.5, variance=0.25)
    result = CalibrationResult(task_id="task", mode="rewind", admitted=True, k_star=2,
                               p0_mean=0.0, probes=[probe], total_cal_rollouts=6)
    state = StaircaseState(task_id="task", n_steps=3, startable_k=[0, 2], k_star=2,
                           initial_k_star=2, history=[{"global_step": 1, "k_used": 2,
                           "is_primary_k": True, "mean": 0.5, "var": 0.25}])
    for row in (task, result, state, BudgetEvent(timestamp=1.0, exp_name="实验", phase="eval")):
        assert type(row).model_validate_json(row.to_json()) == row


@pytest.mark.parametrize("changes", [
    {"startable_k": [2]}, {"startable_k": [0, 2, 1]}, {"startable_k": [0, 2, 2]},
    {"startable_k": [0, 3]}, {"startable_k": [0]}, {"n_steps": 2}, {"n_steps": "3"},
    {"sliceable": False}, {"unknown_field": 1},
])
def test_parsed_task_rejects_inconsistent_fields(task_fields, changes):
    with pytest.raises(ValidationError):
        ParsedTask(**(task_fields | changes))


def test_invalid_k_and_nonfinite_usage_are_rejected():
    with pytest.raises(ValidationError, match="filter_only"):
        CalibrationResult(task_id="task", mode="filter_only", admitted=True, k_star=1,
                          p0_mean=0.0, probes=[], total_cal_rollouts=0)
    with pytest.raises(ValidationError, match="startable_k"):
        StaircaseState(task_id="task", n_steps=3, startable_k=[0, 2], k_star=1, initial_k_star=2)
    with pytest.raises(ValidationError, match="gpu_seconds"):
        BudgetEvent(timestamp=1.0, exp_name="rewind", phase="train", gpu_seconds=float("nan"))
