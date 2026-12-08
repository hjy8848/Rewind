# Agent Handoff Log

Append-only log. Add a new entry at the bottom before every `git push`. **No secrets.**

---

## 2026-12-08 16:20 — Gemini (`499b6b2`..`57ba95c`, later fast-forwarded to `99e921c` from Codex)
- **What changed**:
  - Prefix baseline freeloading fix (`9d79e3e`): `prefix_empty_scores`, `progress_score(r, e_k)`, raw RL rewards preserved.
  - Lazy split validation (`validate_task(..., lazy_splits=True)` + `validate_split_k` in exact order: prefix → measure $e_k < 0.5$ → suffix == 1.0), ascending early-stop coarse grid search, calibration confirmation group reuse (B1 & REWIND), probe-rewind staircase + 2-group cooldown + preserved 75/25 ablation (`499b6b2`).
  - `proposer.persist_state = false` + `docs/rewind-deviations.md`, removed `3–10` step-count prompt requirement, 13-gram dedup against TB 2.1 + frozen holdout, `RewindPool.held_out` parent guard, prefix `tests/` + test-dependency integrity check, holdout `sliceable`/`non_sliceable` tagging & grouped eval, 10,000-resample paired bootstrap 95% CI, and B1 pilot configs/runner (`57ba95c`).
  - Pulled Codex commit `99e921c` (`Fix REWIND pilot tool accounting and calibration reuse`).
- **Tests**: `.venv/bin/ruff check` clean; `.venv/bin/pytest -q` passed (`426 passed, 19 skipped` at `57ba95c`).
- **Gotchas / Current Blocker on `a3`**:
  - `a3` (`120.46.13.24`) has no `docker0` bridge: Harbor solver (`docker compose`) works, but Proposer `DockerSandbox` (`docker run` default bridge) fails, and the default Proposer image is not yet built on `a3`.
  - Model smoke on `a3` passed (`DeepSeek-V4.1-Flash` proposer, `local/qwen3.8-27b` solver, both HTTP 200).
  - Chosen seed dataset: `LiteCoder-Terminal-RL` (freeze `k=0` mean `< 0.25` as holdout; sample 10 shared parent tasks with `seed 0`).
- **Next step**:
  - Unblock Docker networking on `a3` (restore `docker0` if host permits, or configure network mode), build default Proposer image, prepare LiteCoder holdout + 10 parent tasks, and run the 10+10 B1 proposer pilot (`pilot_b1_solver_off.toml` vs `pilot_b1_solver_on.toml`).
