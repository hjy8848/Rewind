# Agent instructions

This repository is a fork of MSR-Orchard/autoenvscaling with an Apptainer/Singularity sandbox backend.
We are adding REWIND (oracle start-state calibration) as the subpackage `autoenvscaling/rewind/`.

- Follow `REWIND_AGENT_SPEC.md` exactly. Work one Phase at a time and stop for review after each Phase.
- Do not modify upstream files unless the spec says so; list any such change in your report.
- Training, calibration rules, rewards and DPPO must stay identical to upstream (spec invariant 11).
- Run `pytest -q` before reporting; upstream tests must keep passing.
- Report in the format of spec section 6, item 5.

## Cross-agent handoff (`docs/handoff/`)

Multiple agents (e.g., Gemini/Antigravity, Codex) collaborate on this repository. To avoid losing machine-specific or operational context across sessions:

- **Before starting** any task involving remote servers, experiments, or continuing another agent's work, read `docs/handoff/ENVIRONMENT.md` and the latest entries in `docs/handoff/LOG.md`.
- **Before every `git push`**, append a short entry to `docs/handoff/LOG.md` (date, agent, commit/branch, summary of changes, test status, gotchas, next step) and update `docs/handoff/ENVIRONMENT.md` whenever you discover or resolve a server/tooling quirk.
- **Never commit secrets**: never write API keys, tokens, passwords, or raw `.env` contents into `docs/handoff/` or any tracked file.
