# Environment & Ops Knowledge Base

Shared operational notes across agents. **Never commit API keys or secrets here.**

## 1. Huawei Cloud CPU Server `a3` (`120.46.13.24`)
- **Repo path**: `/root/hejingyu/Rewind` (branch `rewind-phase-2-3`).
- **OS / Python**: Ubuntu 18.04 (glibc 2.27), `.venv` at `/root/hejingyu/Rewind/.venv` (Python 3.12.11), Harbor `0.23.0`.
- **Secrets / Env**: `/root/hejingyu/Rewind/.env` (`chmod 600`, gitignored). Load with `set -a && source /root/hejingyu/Rewind/.env && set +a`. Never print values.
- **Docker networking quirk (IMPORTANT)**:
  - `a3` currently has **no `docker0` default bridge**.
  - `docker build` fails on default network → use `docker build --network=host`.
  - Harbor solver trials use `docker compose` (creates project-scoped networks), so Harbor solver runs work even without `docker0`.
  - Upstream `DockerSandbox` (used by Proposer episodes) invokes `docker run` with the default `bridge` (`docker0`) → fails until `docker0` is restored on `a3` or network mode is configured.
  - `docker compose v2.29.7` is installed at `/root/hejingyu/.docker/cli-plugins/docker-compose`.
- **Prebuilt images on `a3`**:
  - `rewind-py312-pi:latest` is built with `@earendil-works/pi-coding-agent@0.80.6` (note: older `@mariozechner/pi-coding-agent@0.73.1` failed to expand `$OPENAI_API_KEY`).
  - Default Proposer image has **not** yet been built on `a3`.
- **Rust / `litellm` build note**:
  - Ubuntu 18.04 lacks prebuilt wheels for some `litellm>=1.92.0` deps; isolated Rust toolchain is installed at `/root/hejingyu/{.rustup,.cargo}` (built with Tsinghua crates mirror and `CARGO_PROFILE_RELEASE_LTO=off`).
- **GitHub connectivity**:
  - Direct TLS pulls from `github.com` on `a3` may fail; sync via local `git bundle` pushed over SSH or a proxy.

## 2. Local macOS Workspace (`/Users/spring/Desktop/compound/Rewind`)
- **Python**: `.venv` (Python 3.12.16 via `uv`). Run lint/tests with `.venv/bin/ruff check autoenvscaling/rewind tests/test_rewind*.py` and `.venv/bin/pytest -q`.
- **Rewind Viewer frontend**: Vite 6 CLI hangs on Node v26.8.2 when loading config files. Always build via `node viewer/scripts/build.mjs` (programmatic `build({ configFile: false, ... })`, ~1.8s).
- **Secrets**: `~/.config/rewind/litellm.env` and `/Users/spring/Desktop/compound/Rewind/.env` (both `chmod 600`, gitignored).

## 3. Lab GPU / NPU Notes
- **`npu-29` vLLM (`127.0.0.1:18529`, `Qwen/Qwen3.5-9B`)**: Returned `400 "auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser` unless vLLM is launched with auto tool choice enabled.

## 4. Training & Inference Architecture Notes
- **Miles `bridge` mode token-level data**: The Harbor/Pi inference path (`run_solver` → `SolverTrajectory`) does not return inference-time token IDs or rollout logprobs. Upstream `autoenvscaling/training/miles/rollout.py` re-tokenizes `SolverTrajectory.turns` (`messages` + `tools`) via `MultiTurnLossMaskGenerator` and computes behaviour logprobs on the actor side. Therefore, reusing confirmed `list[SolverTrajectory]` from calibration as the first training group is format-identical to normal training rollouts.
- **Known concurrency detail in `proposer_pilot.py`**: `--concurrency` limits validation/calibration trials, while `GenerationPipeline` defaults to `max_concurrent_chains=16` (watch CPU/RAM on `a3`).
