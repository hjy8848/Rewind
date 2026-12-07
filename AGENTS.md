# Agent instructions

This repository is a fork of MSR-Orchard/autoenvscaling with an Apptainer/Singularity sandbox backend.
We are adding REWIND (oracle start-state calibration) as the subpackage `autoenvscaling/rewind/`.

- Follow `REWIND_AGENT_SPEC.md` exactly. Work one Phase at a time and stop for review after each Phase.
- Do not modify upstream files unless the spec says so; list any such change in your report.
- Training, calibration rules, rewards and DPPO must stay identical to upstream (spec invariant 11).
- Run `pytest -q` before reporting; upstream tests must keep passing.
- Report in the format of spec section 6, item 5.
