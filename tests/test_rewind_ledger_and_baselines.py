import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from autoenvscaling.rewind.ledger import BudgetLedger, BudgetTotals
from autoenvscaling.rewind.schemas import BudgetEvent


def event(phase, *, exp_name="rewind", **usage):
    return BudgetEvent(timestamp=1.0, exp_name=exp_name, phase=phase, **usage)


def test_budget_threshold_combines_phases_and_resumes_from_disk(tmp_path):
    path = tmp_path / "exp" / "budget_ledger.jsonl"
    ledger = BudgetLedger(path, "rewind", gpu_hours_total=1.0)
    assert ledger.totals() == BudgetTotals(0.0, 0, 0, 0, 0.0)
    assert not ledger.should_stop()
    ledger.record(event("validate", rollouts=3))
    ledger.record(event("calibrate", gpu_seconds=800.0, rollouts=8))
    ledger.record(event("sft_collect", gpu_seconds=1200.0, rollouts=7,
                        api_prompt_tokens=200, api_completion_tokens=100, api_cost_usd=0.5))
    ledger.record(event("train", gpu_seconds=1599.0, rollouts=32))
    assert not ledger.should_stop()

    resumed = BudgetLedger(path, "rewind", gpu_hours_total=1.0)
    assert resumed.totals() == BudgetTotals(3599.0, 50, 200, 100, 0.5)
    resumed.record(event("train", gpu_seconds=1.0, rollouts=4))
    assert resumed.should_stop()
    assert resumed.totals(phase="train") == BudgetTotals(1600.0, 36, 0, 0, 0.0)


def test_ledger_can_share_a_file_without_mixing_experiment_budgets(tmp_path):
    path = tmp_path / "budget_ledger.jsonl"
    rewind = BudgetLedger(path, "rewind", gpu_hours_total=1.0)
    b1 = BudgetLedger(path, "b1", gpu_hours_total=1.0)
    b1.record(event("calibrate", exp_name="b1", gpu_seconds=3600.0, rollouts=4))
    assert b1.should_stop()
    assert not rewind.should_stop()
    with pytest.raises(ValueError, match="exp_name"):
        rewind.record(event("train", exp_name="b1"))


def test_invalid_jsonl_record_reports_its_location(tmp_path):
    path = tmp_path / "budget_ledger.jsonl"
    path.write_text(event("calibrate").to_json() + '\n{"gpu_seconds": "300"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"budget_ledger\.jsonl:2") as error:
        BudgetLedger(path, "rewind", gpu_hours_total=1.0).should_stop()
    assert isinstance(error.value.__cause__, ValidationError)


def test_baseline_templates_declare_their_calibration_modes():
    configs = Path(__file__).resolve().parents[1] / "cmd" / "rewind"
    modes = {"exp_b1_filter": "filter_only", "exp_b2_sft_rl": "filter_only",
             "exp_b3_text_hint": "text_hint", "exp_rewind": "rewind"}
    for name, mode in modes.items():
        config = tomllib.loads((configs / f"{name}.toml").read_text(encoding="utf-8"))
        assert config["calibrator"]["mode"] == mode
    stopgo = tomllib.loads((configs / "week1_stopgo.toml").read_text(encoding="utf-8"))
    assert stopgo["full_sweep"]["k0_rollouts"] == 8
