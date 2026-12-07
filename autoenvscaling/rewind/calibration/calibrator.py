"""Delegate calibration at the original start to the upstream rule."""

from __future__ import annotations

from dataclasses import replace

from autoenvscaling.calibration import band
from autoenvscaling.calibration.solver import SolverEndpoint
from autoenvscaling.config import Settings
from autoenvscaling.results import CalibrationReport
from autoenvscaling.rewind.schemas import CalibrationMode
from autoenvscaling.tasks import HarborTask
from autoenvscaling.validation.harbor_runner import TrialRunner


async def calibrate_at_zero(task: HarborTask, solver: SolverEndpoint, settings: Settings, *,
                            mode: CalibrationMode, runner: TrialRunner | None = None
                            ) -> CalibrationReport:
    if mode in ("rewind", "text_hint"):
        settings = replace(settings, calibration=replace(
            settings.calibration, hint_probe_below_band=False
        ))
    return await band.calibrate(task, solver, settings, runner=runner)
