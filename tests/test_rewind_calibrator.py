import pytest

from autoenvscaling.calibration import band
from autoenvscaling.calibration.solver import SolverEndpoint
from autoenvscaling.config import Settings
from autoenvscaling.rewind.calibration.calibrator import calibrate_at_zero
from autoenvscaling.tasks import HarborTask
from autoenvscaling.trajectories.schema import SolverTrajectory


@pytest.mark.parametrize("batch, expected_mean, expected_calls", [
    ([0.25, 0.75, 0.5, 0.5], 0.50, [4]),
    ([0.15, 0.55, 0.15, 0.55], 0.35, [4, 4]),
], ids=["mean-0.50-four", "mean-0.35-eight"])
async def test_k_zero_matches_upstream_and_b1_without_extra_rollouts(
    tmp_path, monkeypatch, batch, expected_mean, expected_calls,
):
    task = HarborTask(tmp_path / "task")
    task.path.mkdir()
    endpoint = SolverEndpoint(base_url="http://solver.test/v1", model="fake-solver")
    calls = []

    async def fake_solve(task, solver, *, n, harbor_env, hints, runner):
        assert hints is None
        calls.append(n)
        return [SolverTrajectory(trajectory_id=str(index), task_id=task.task_id,
                                 model=solver.model, reward=reward)
                for index, reward in enumerate(batch[:n])]

    monkeypatch.setattr(band, "run_solver", fake_solve)
    upstream = await band.calibrate(task, endpoint, Settings(work_dir=tmp_path / "upstream"))
    assert calls == expected_calls
    assert upstream.mean == pytest.approx(expected_mean)
    assert upstream.passed
    for mode in ("filter_only", "rewind"):
        calls.clear()
        settings = Settings(work_dir=tmp_path / mode)
        report = await calibrate_at_zero(task, endpoint, settings, mode=mode)
        assert calls == expected_calls
        assert report.to_dict() == upstream.to_dict()
        assert settings.calibration.hint_probe_below_band
