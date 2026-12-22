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

---

## 2026-12-08 19:40 — Gemini (`DockerTaskService` + `a3` prep complete)
- **What changed**:
  - Added host-side `DockerTaskService` (`autoenvscaling/rewind/training/docker_task_service.py`) and wired it into `SharedEpisodeRunner` (`generation.py`) alongside `NetworkedDockerBackend` (`REWIND_DOCKER_NETWORK`) and `max_concurrent_chains=concurrency`.
  - Inside Docker proposer containers, `aes-validate` and `solver_model` now route via `AES_APPTAINER_TASK_SERVICE=http://<rewind-net-gateway>:<port>` to the host Docker daemon without needing Docker CLI or `/var/run/docker.sock` inside the container.
- **On `a3` (already completed)**:
  - Built `ghcr.io/msr-orchard/autoenvscaling-proposer:latest` and `litecoder-base:latest` (with Node 22 + Pi 0.80.6).
  - Validated 22 LiteCoder tasks and completed 22-task `k=0` scan with `dashscope/qwen3.5-35b-a3b`: 12 `< 0.25` frozen in `/root/hejingyu/runs/litecoder-k0-scan/holdout.json`, 10 `>= 0.25` exported in `/root/hejingyu/runs/litecoder-k0-scan/prepared_tasks_10.jsonl` (0 overlap).
- **Next step**:
  - Sync this commit to `a3`, verify `aes-validate` + `solver_model` work from inside a Proposer container via `DockerTaskService`, and launch the 10+10 B1 proposer pilot (`pilot_b1_solver_off.toml` vs `pilot_b1_solver_on.toml`) with `DeepSeek-V4.1-Flash` + `dashscope/qwen3.5-35b-a3b`.

---

## 2026-12-08 19:52 — Gemini (Research simplicity rule + minimal server-side cap)
- **What changed**:
  - Added "Research simplicity principle" to `AGENTS.md`: prioritize clean, minimal research code and fast experimental results; do not add speculative production-grade auth/security scanners unless explicitly requested.
  - Added minimal 6-line `max_solve_calls` / `max_solve_n` enforcement in `DockerTaskService.handle_solve` (wired from `proposer_cfg`), keeping it simple with zero auth/AST bloat.
- **Next step**:
  - Sync to `a3`, run 1 quick `aes-validate` + `solver_model` smoke check, and immediately launch the 10+10 B1 proposer pilot (`pilot_b1_solver_off.toml` vs `pilot_b1_solver_on.toml`).

---

## 2026-12-08 21:27 — Gemini (Fix `rubric_review` check name & `DockerTaskService` `--only`)
- **What changed**:
  - Fixed `generation.py` passing `"rubric"` instead of `RUBRIC` (`"rubric_review"`) to `validate(...)`, which was raising `ValueError: unknown checks: ['rubric']` right after build/reference/empty passed.
  - Fixed `DockerTaskService.run_validate` to always run `EXECUTION_CHECKS` together (matching upstream `validate()` requirement) and filter the response when `--only reference|empty` is requested.
  - Also fixed Harbor Docker `public_network=True` via `DockerPublicNetworkRunner` (`67bc75a`).
- **Next step**:
  - Sync this commit to `a3` and re-score the already-generated tasks (or cleanly restart the 10+10 pilot) so all episodes proceed through contamination + `rubric_review` + calibration to `pilot_summary.json`.

---

## 2026-12-09 — Codex, rewind-phase-2-3

- Based on `674ca30`. REWIND uses progress rewards for pool review, protects mastered anchors, and keeps raw rewards in the rollout archive. B1 and REWIND now reuse calibration groups only at the same policy version.
- To compare oversampling schedules, set top-level `adaptive_oversampling = true` in the training TOML. It uses the last eight batches' usable groups per attempted environment, restores that history from `metrics.jsonl`, and caps the extra environments at the existing fixed allowance. Keep the setting matched across experimental arms.
- The proposer trajectory now records `usage.proposer_prompt_sha256` for the actual episode prompt. The run metadata hash covers the shared template. Self-play still uses the condition's admission paragraph.
- Fixed-band calibration and periodic review remain the experimental defaults. The dry-run checks cover reward preservation, anchors, stale cache rejection, and sampling after resume. Full pytest passed with 452 tests and 4 live skips. Ruff passed for the changed Python files. No live training was started.

---

## 2026-12-09 — Codex, rewind-phase-2-3

- The `Add bottleneck-driven generation to REWIND` commit builds on `368b910`. It generates targeted practice from stalled rewind probes, stages parent material, checks for copies, and schedules parent retests after practice groups. Bottleneck events and finished proposer episodes support resume.
- Full pytest passed with 467 tests and 19 skips. Targeted dry-runs and fixtures passed all 10 checks. Ruff and `git diff --check` passed.
- `bottleneck.enabled` defaults to false. `cmd/rewind/bottleneck.toml` enables it and requires a configured proposer model. A live Harbor smoke test is pending.

---

## 2026-12-09 — Codex, rewind-phase-2-3

- `Count confirmed REWIND practice and bound bottleneck waits` builds on `90fa4f6`. The updated Miles patch confirms practice after batch trimming, actor training, and weight publication. A parent is released when no active exercise remains or a training or retest wait reaches its step limit.
- Full pytest passed with 471 tests and 19 skips. The local Docker round-trip and a `dashscope/qwen3.5-35b-a3b` authoring smoke passed. The candidate's verifier rejected the empty state and the parent's segment, and accepted its own reference solution.
- Apply the current Miles patch before enabling bottleneck mode on the worker. Run the live RL smoke once a training allocation is available.

---

## 2026-12-09 21:18 — Gemini (10+10 B1 proposer pilot + no-rubric B1 calibration complete)
- **What changed**:
  - Updated `docs/handoff/ENVIRONMENT.md` with `a3` offline Harbor `.venv` patches (`check-task-template/task.toml`, `pi.py` offline `/root/hejingyu/cache/node-pi.tar.gz` upload, `docker-compose-prebuilt.yaml`, local TB 2.1 contamination dataset) and `a2` (`120.46.85.130`) SSH/hardware notes.
- **Completed 10+10 B1 Proposer Pilot on `a3`** (`DeepSeek-V4.1-Flash` proposer, `dashscope/qwen3.5-35b-a3b` solver, `persist_state=false`, `seed=0`, logs `a3:/root/hejingyu/runs/b1-pilot-clean-20261209_010405/{off,on}.log`):
  - **Full pipeline (with `rubric_review`)** (`a3:/root/hejingyu/runs/pilot_b1_solver_{off,on}/pilot_summary.json`):
    - **Group A (`solver_off`)**: 10 episodes (18 attempts), `admitted = 0/10`, `timeouts = 4/10 (40%)`, wall-time median `2315.5s` / mean `2690.1s`, API tokens `2,889,472` (`1,925,386` prompt + `964,086` completion), `solver_tool = 0`, ledger `6.29 GPU-h / 96 rollouts`. 1/10 passed full validation (`pcap-exfil-recovery`) → calibration `mean=0.000` (`too_hard`). Attempt failures: `rubric_review` criteria `10`, `rewind_shared_validation` `3`, `rubric_review` infra (`ApiRateLimitError`/missing file/1800s timeout) `3`, `task_files` `1`.
    - **Group B (`solver_on`)**: 10 episodes (17 attempts), `admitted = 0/10`, `timeouts = 3/10 (30%)`, wall-time median `4620.3s` / mean `3947.6s`, API tokens `3,898,142` (`2,472,634` prompt + `1,425,508` completion), `solver_tool = 34 calls / 125 rollouts / 14,078.9s`, ledger `7.97 GPU-h / 226 rollouts`. 1/10 passed full validation (`recover-crashed-store`) → calibration `mean=0.219` (`too_hard`). Attempt failures: `rubric_review` criteria `11`, `rubric_review` infra `3`, `task_files` `1`, no validation `1`.
  - **Post-hoc B1 calibration (`mode="filter_only"`) on the 10+10 hard-validated tasks (skipping `rubric_review`)** (`a3:/root/hejingyu/runs/pilot-b1-norubric-cal/results.jsonl`):
    - **Group A (`solver_off`)**: **4 / 10 admitted (40.0%)** (`c-build-release-pipeline` 0.591, `ssh-bastion-policy-engine` 0.490, `nginx-secure-proxy` 0.346, `mini-vm-debug` 0.450); `too_hard = 5/10`; `too_easy = 1/10`; mean solver score across 10 tasks = `0.291`.
    - **Group B (`solver_on`)**: **2 / 10 admitted (20.0%)** (`png-lsb-cipher-recovery` 0.318, `debug-cron-scheduler` 0.592); `too_hard = 1/10`; `too_easy = 7/10`; mean solver score across 10 tasks = `0.709`.
- **Next step**:
  - Decide proposer/rubric configuration (`disable_solver_tool`, `rubric_review`) and move to NPU (8× Ascend 910B3 DP=8 `Qwen3.5-9B`) + `a3`/`a2` high-concurrency RL runs.

---

## 2026-12-09 — Codex, rewind-phase-2-3

- `Prioritize REWIND bottlenecks and support rollout practice counts` reserves two solver-batch slots by default. Retesting parents go first, followed by active exercises rotated across bottlenecks. The existing weighted sampler fills the rest of the batch.
- Trainers can provide an update receipt. For a trainer without one, scored rollout groups with reward variance earn practice credit, marked `rollout_variance` in the journal. Admission events include the exercise's initial `k_star` and `n_steps`.
- Full pytest passed with 474 tests and 19 skips. The 256-task, 16-groups-per-step fixture unlocked the parent at step 3. Run the live RL smoke when a training allocation is available.

---

## 2026-12-09 — Codex, rewind-phase-2-3

- `Add Ascend veRL worker for Rewind` makes veRL 0.9.1 the default in `cmd/rewind/bottleneck.toml`. The single-node FSDP2 worker uses the precomputed group-centered advantages and Rewind's binary-TV DPPO loss. It confirms the trained groups after checkpointing and publishing weights.
- Local pytest passed with 479 tests and 19 skips. The DPPO gradient check passed with PyTorch. SSH to `npu-29` timed out, so the real single-step Ascend run remains pending.
- Worker and controller commands are in `cmd/rewind/VERL.md`. Use a shared bridge path and a fresh checkpoint directory for the first smoke.

---

## 2026-12-09 — Claude, rewind-phase-2-3

- `Redesign Rewind Viewer around the experimenter's questions` rewrites the frontend (`viewer/`) as six views: Overview (KPIs, p0-vs-current landscape, k* distribution, valid-group curve, budget, sortable task table), Calibration (k-ladder with verdict banner, probe inspector, k* staircase over training), Task files (oracle step chips jump to the script line), Trace (rollouts grouped by k, error jump, playback), Evolution (lineage, rationale, line diff) and Compare (two runs at equal budget, signal per GPU-hour, PNG/CSV export). Route state lives in the URL hash, so a copied link reopens the same view.
- Monaco, the CDN and Google Fonts are gone; code uses highlight.js and the page works offline. Light and dark themes share CSS-variable tokens. Narrow screens swap the task sidebar for a dropdown.
- Backend: `GET /api/runs/{id}/metrics` (`RunStore.get_metrics`) returns the per-step valid-group curve, cumulative budget, k* counts, admission counts and evolved-task deltas; `_parse_run` now also returns `ledger_timeline`. Upstream files are untouched.
- `pytest tests/test_rewind_viewer.py` passes and `tsc --noEmit` plus `node viewer/scripts/build.mjs` are clean. The full suite does not run on the local Windows venv: `harbor` is not installed and some verifier tests need POSIX paths, so 56 tests fail and 10 modules fail to collect there; none of them touch the viewer. Re-run `pytest -q` on a server before relying on a full-suite result.
- Checked visually only on the seeded demo runs (two runs with near-identical rewards), so the Compare charts have not been seen with a real B1 vs REWIND pair. Next step: point `--runs-dir` at a real run pair.

---

## 2026-12-10 01:13 — Gemini (Fix intra-job rollout serialization in `BoundedRunner`)
- **What changed**:
  - Updated `BoundedRunner` (`autoenvscaling/rewind/runner.py`) to reserve `min(n_attempts, concurrency)` slots via `asyncio.Condition` and updated `HarborRunner(..., max_concurrent=concurrency)` in `train.py`, `proposer_pilot.py`, and `full_sweep.py` (was `max_concurrent=1`, which serialized a task's 4–8 rollouts even when global slots were idle).
  - Added `test_bounded_runner_reserves_attempt_slots_within_limit` in `tests/test_rewind_phase1.py`.
- **Verification**: `ruff check` clean; `pytest -q tests/test_rewind*.py` passed (`144 passed`).
- **Next step**:
  - Sync to `a3` and run live verification of REWIND `k*>0` split rescue and bottleneck-driven generation before moving to NPU veRL RL smoke.

---

## 2026-12-10 02:02 — Gemini (Fix `solution/` helper-file staging in REWIND prefix/suffix execution)
- **What changed**:
  - Caught a critical live bug during Test A (`Qwen/Qwen3-14B` on `npu30971` via `a3` 24 concurrency): 5/5 tasks scoring `< 0.25` at `k=0` failed `validate_split_k` because their `solve.sh` referenced helper files in `solution/` via `DIR="$(dirname "${BASH_SOURCE[0]}")"` (e.g. `analyze_pcap.py`, `nginx.conf`, `engine.py`, `etl.py`, `fixed/`), while `execute_script` previously piped only `solve.sh` text into `bash -s` without staging `solution/` helpers.
  - Updated `execute_script` (`prefix_pi.py`), `OracleSplitAgent` (`oracle_split.py`), `validate_split_k` (`validator.py`), and `RewindRunner` (`runner.py`) to tar helper files from `solution/` (excluding `solve.sh`), upload to `/tmp/.rewind_sol_<rand>/`, run `bash /tmp/.rewind_sol_<rand>/solve.sh`, and unconditionally `rm -rf /tmp/.rewind_sol_<rand>` in `finally` before workspace anti-cheat checks and solver startup.
  - Added unit test `test_execute_script_stages_solution_helpers_without_solve_sh_and_cleans_up` (`tests/test_rewind_phase1.py`).
- **Verification**: `ruff check` clean; `pytest -q tests/test_rewind*.py` passed (`145 passed`).
- **Next step**:
  - Sync to `a3` and re-run Test A on the 5 `k=0 < 0.25` tasks to verify real `k*>0` REWIND split rescues, then run live Test B (bottleneck-driven generation).

---

## 2026-12-10 — Codex, rewind-phase-2-3

- `f7b5da6` adds the vLLM replica router and veRL worker failure reporting, and removes the default aggregate token cap. Harbor shares a limit across individual trials and reuses builds for simple Dockerfile tasks. REWIND restores validated starts and can recover first-group calibration samples for the same policy version.
- Full pytest passed with 485 tests and 19 skips. The local Docker smoke scored four trials across two Harbor jobs with one Compose build. Simulated veRL tests exercised eight streaming replica endpoints and a 256-trajectory batch.
- Next step: on the allocated 8×910B and a3, follow `cmd/rewind/VERL.md` to run one full vLLM/FSDP2 update with 24 Harbor trial slots. Confirm receipt and checkpoint recovery, then record Docker setup and checkpoint timings before launching the three-arm comparison.

## 2026-12-10 — Codex, rewind-phase-2-3

- `d2ca15e` removes `rubric_review` from the shared B1, REWIND, and Bottleneck generation path and its proposer instructions. Oracle execution and stability checks, held-out contamination checks, solver calibration, and the Bottleneck copy check still run.
- Full pytest passed with 487 tests and 19 skips. Use this admission policy across all three arms and keep the earlier rubric-enabled pilot results separate. The next step is the full-batch Ascend smoke on a3 and the allocated 910B devices.

---

## 2026-12-10 16:20 — Gemini (Live 1-step veRL 0.9.1 DPPO smoke on 8× A800 + `a3` Docker & 3 fixes)
- **What changed**:
  - `autoenvscaling/training/verl/__main__.py`: added `--device {auto,cuda,npu}` (default `auto` detects CUDA vs NPU instead of hardcoding `npu`).
  - `autoenvscaling/training/verl/worker.py`: passed `"temperature"` in `DataProto.meta_info` required by veRL 0.9.1 `FSDPEngine.prepare_model_inputs`.
  - `autoenvscaling/rewind/agents/prefix_pi.py`: added POSIX `find`/`sha256sum` fallback (`_test_integrity_posix`) when minimal pure-C/Alpine containers lack `python3` (exit 127).
- **Live 1-step veRL smoke (`a800` 8× NVIDIA A800-SXM4-80GB `Qwen3.5-9B`, `rift-gpu-train` `verl 0.9.1` + `vllm 0.19.1` TP=1 DP=8 ↔ `a3` 24 Docker trial slots + 0-MB `/opt/rewind-node` bind-mount)**:
  - Verified full end-to-end loop: `a3` Harbor rollouts (`mini-vm-debug` admitted at `mean=0.5625`, 16-rollout Step 1 batch = `2.83 MB`) → cross-host `bridge` → 8× A800 FSDP2 `rewind_dppo_tv` update → checkpoint save → weight publish → `confirmed_update_000000.jsonl` receipt → clean GPU release (`0 MiB`).
  - Measured Step 1 timings (`rows=16`, `tokens=235,694`, peak VRAM `60 GB / 80 GB`): `prepare_s=3.36s`, `log_prob_s=15.56s`, `actor_s=177.82s` (includes first `torch.compile`), `checkpoint_s=17.38s` (`106 GB` FSDP2 ckpt on NVMe), `publish_s=5.78s`.
  - Operational requirements locked for full RL: pass `--max-tokens 49152 --set actor_rollout_ref.rollout.prompt_length=32768 --set actor_rollout_ref.rollout.response_length=16384` (prevents veRL's default `512`-token truncation of Qwen3.5 thinking turns) and `--set trainer.max_actor_ckpt_to_keep=1` (`a800:/data` has ~220 GB free).
- **Next step**:
  - Batch step-label & validate 60–80 seed tasks from `a3:/root/hejingyu/datasets/litecoder-staged-fast`, export `prepared_tasks.jsonl` + frozen `holdout.json`, and launch full RL training on 8× A800 + `a3`.

---

## 2026-12-10 23:18 — Gemini (Dual-host `a3+a2` 64-slot pooling, 94-task seed pool, & Live `REWIND+Bottleneck` Step 1 timing breakdown)
- **What changed**:
  - `autoenvscaling/rewind/remote_runner.py` + `train.py` (`ec7dec5`): added `RemoteHarborRunner` + `MultiHostRunner` (`concurrency.remote_workers`) to pool `a3` (32 slots) + `a2` (32 slots, dedicated 724 GB SSD `/dev/sdf1 -> /root/hejingyu`, `rewind-net` `172.20.0.1`) into **64 concurrent Docker slots**. Verified live dual-host execution (`29.0s`, `rewards=[1.0, 1.0]`).
  - `autoenvscaling/rewind/training/train.py`, `miles/bridge.py`, `verl/bridge.py` (`ec1eeb8` + current): wired `harness.solver_timeout_s` and `[selfplay]`/`[calibration]` TOML overrides into `Settings`; raised `VerlBridgeTrainer` update-receipt timeout `1800s -> 3600s`.
  - `autoenvscaling/training/verl/worker.py`: added optional SwanLab step logger triggered via `REWIND_SWANLAB_PROJECT` / `REWIND_SWANLAB_EXP_NAME` (renamed from `SWANLAB_PROJECT` to avoid SwanLab 0.10.7's internal env-settings parser conflict).
- **Paper-grade Seed Pool Expansion (`a3:/root/hejingyu/datasets/rewind-seed-pool/manifests/`)**:
  - Step-labeled 340 LiteCoder tasks (`litecoder-staged-fast` 120 + `litecoder-terminal-rl-v2` 220; stripped redundant OpenHands/uv/nvm Dockerfile boilerplate, `paraliine/*` `docker_image` lines, and `test.sh` `curl` installs so every task builds locally from `litecoder-base:latest`), then ran 64-slot dual-host `validated_3x` (`reference 1x + empty < 0.5 + 3x stability = [1,1,1]`) + strict Harbor `TaskConfig` validation.
  - Exported **94 clean tasks**: `prepared_tasks.jsonl` = **73 train tasks** (removed `mini-vm-debug` whose Debian `tests/Dockerfile` hung on `deb.debian.org`), `holdout.json` = **20 frozen holdout tasks** (zero overlap, SHA `25ed0479dfee`, `steps_min=2 / median=5 / max=10`).
- **Live `REWIND + Bottleneck` Production Run (`a800` 4× A800 GPUs 4–7 `Qwen3.5-9B` + `a3+a2` 64 Docker slots, `a3:/root/hejingyu/runs/rewind-bottleneck-v1/`)**:
  - **73-task initial calibration (~87 min on 64 slots, `solver_timeout_s=600`, thinking enabled)**:
    - `admitted = 33 / 73` (`would_b1 = 26`, **`rewind_rescued_k>0 = 7 / 25 = 28.0%`** of B1-failed hard tasks, expanding the active pool by **+26.9%** over B1).
    - Rejects: `too_easy = 22`, `unrecoverable = 17`, `zero_variance = 1`.
    - All 7 REWIND-rescued tasks (`p0 = 0.000` under B1):
      - `containerize-legacy-php-lamp` (`k*=3`, probes `[(0, 0.0), (2, 0.0), (3, 0.25)]`)
      - `stickynotes-k8s-three-tier` (`k*=1`, probes `[(0, 0.0), (1, 0.5)]`)
      - `build-lldb-python-scripts` (`k*=4`, probes `[(0, 0.0), (1, 0.0), (3, 0.0), (4, 0.25)]`)
      - `embedded-rust-build-setup` (`k*=2`, probes `[(0, 0.0), (1, 0.0), (2, 0.375)]`)
      - `ssh-mfa-google-authenticator` (`k*=1`, probes `[(0, 0.0), (1, 0.5)]`)
      - `crack-zip-password-recovery` (`k*=1`, probes `[(0, 0.0), (1, 0.25)]`)
      - `setup-squid-proxy-restrictions` (`k*=3`, probes `[(0, 0.0), (2, 0.0), (3, 0.375)]`)
  - **Step 1 full-batch empirical breakdown (`16 groups × 8 rollouts = 128 rows`, `mean_reward = 0.430`, `2,174,443 tokens` total, 4× A800)**:
    - **Rollout phase (`a3+a2` 64 slots)**: **~14 min** (2 waves).
    - **Trajectory length distribution (`batch_000000.jsonl`, 7.6 MB)**: `messages_count`: `min=3, p50=55, p90=133, max=232`; `chars_per_row`: `min=3,660, p50=54,802, p90=109,583, max=229,370` (avg **~17,000 tokens/row** with thinking enabled; **62× min-to-max spread**).
    - **4× A800 FSDP2 update phase (`use_remove_padding=False`, `ppo_micro_batch_size_per_gpu=1`, `max_tokens=49152`)**:
      - `prepare_s = 10.15s`
      - `log_prob_s = 239.15s` (**4.0 min**)
      - `actor_s = 2648.16s` (**44.1 min** — dominant bottleneck due to 2.17M tokens + no `use_remove_padding` + first `torch.compile`)
      - `checkpoint_s = 36.96s` (`106 GB` `global_step_1` on NVMe; `/data` now 77 GB free)
      - `publish_s = 4.48s`
      - `confirmed_update_000000.jsonl` written cleanly; `a3` controller timed out at the old `1800s` limit; all 4× A800 GPUs released cleanly (`0 MiB`).
- **Key Bottleneck Analysis & Next Levers (for Claude review)**:
  - Rollout is NO LONGER the main bottleneck on 64 dual-host slots (`14 min` for 128 rollouts; `~7 min` for `8×8 = 64` rollouts).
  - The actual Step 1 bottleneck was **`actor_s = 44.1 min`** driven by (1) `2.17M` tokens/step from `16×8` × ~17k-token thinking trajectories and (2) `use_remove_padding=False` padding every row up to the longest trajectory in the batch (62× length variance).
  - Recommended combined levers to bring total step time from **~63 min → ~4–12 min** without leaving Terminal-Bench: (a) `actor_rollout_ref.model.use_remove_padding=True`, (b) `solver_envs_per_batch=8` (`8×8 = 64` rows/step, matching Proposition 1), (c) cap/disable thinking or lower `--max-tokens` (`8192–16384`) to cut avg trajectory length from 17k → 4k–6k, and (d) resume from existing `calibration.jsonl` + `global_step_1` after deciding the exact shared protocol across all 3 arms.

---

## 2026-12-11 — Codex, rewind-phase-2-3 (PDDL migration)

- `019a32e` adds PDDL data preparation, Solver episodes, scanning, B1/REWIND/Bottleneck training, task generation and checkpoint evaluation. The only change to terminal code is the optional `assignment_builder` parameter on `BottleneckManager`. PDDL-specific dependencies are opt-in extras.
- Local validation passed with 510 tests and 24 skips. The official generators produced two sample tasks in each of the five core domains. Sokoban reached 50 agreements between the local executor and unified-planning. Fake-client tests exercised training, receipt recovery and bottleneck retesting.
- Next step: finish P0 dataset and planner acceptance for the remaining four domains, then run a small frozen-Solver scan before a veRL smoke update. Full data and live model runs are pending. See `cmd/rewind_pddl/README.md`.

## 2026-12-11 — Codex, rewind-phase-2-3 (AutoPlanBench and PDDL pilot)

- The PDDL scan and shared B1/REWIND/Bottleneck configuration use AutoPlanBench `RawPDDLEnvironment` with VAL for online action execution and goal checks. The shared configuration uses a 9192-token cap with thinking enabled. The native executor is available for reproducing earlier runs. See `cmd/rewind_pddl/README.md` for the pinned sources and setup.
- `pytest -q` passed with 511 tests and 24 skips. AutoPlanBench agreed with the native executor on 494 oracle action transitions from 80 sampled starts across five domains.
- The separate frozen-Solver pilot used Qwen3-8B with thinking disabled and a 4096-token cap. The npu30971 controller ran the same 20 IPC training tasks, four starts per task and four repeats, at concurrency 64. All 320 rollouts scored in 208.3 s. Success was 22/320, with 0/80 at `k=0`. Six of 20 hard tasks had a later start in the 25%–75% band and seven had any later success. The executor rejected 3,532/4,674 action attempts. The pilot performed no RL and used the training split.
- Pilot artifacts are in `npu30971:~/runs/pddl-apb-4096-off-pPwRvB/`. Confirm the shared thinking setting and token cap for all three conditions before starting a live veRL smoke update.

---

## 2026-12-15 02:00 — Gemini, rewind-phase-2-3 (Ascend veRL fixes, PDDL 80-step findings & online calibration)

- **veRL & proxy improvements**:
  - `autoenvscaling/training/verl/{__main__.py,worker.py,router.py}` and `autoenvscaling/sandbox/model_proxy.py`: Added `--save-freq` (default 1; saves every N steps + final step), `--disable-thinking` (injects `chat_template_kwargs.enable_thinking=false` on rollout and `enable_thinking=False` in training chat template), and `--max-turns` hard assistant-turn cap in `ModelProxy`.
  - Defaulted `actor_rollout_ref.actor.use_torch_compile=False` and `actor_rollout_ref.rollout.enforce_eager=True` when `device == "npu"` (unless explicitly overridden via `--set`) to prevent Ascend 910B3 `torch._inductor` / HCCL hangs under `use_dynamic_bsz=True`.
- **PDDL runtime, proposer & online calibration**:
  - `autoenvscaling/rewind_pddl/{evaluate.py,rewind/calibrate.py}`: Removed top-level transitive `harbor` imports so PDDL evaluation and training run cleanly on NPU environments without `harbor`.
  - `autoenvscaling/rewind_pddl/generation/{proposer.py,exercises.py}`: Tightened `ordinary_prompt` and `exercise_prompt` to enforce a single `<problem>...</problem>` block and `plan_len_min..plan_len_max` plan lengths (addressing 441/666 proposer rejections in the 80-step run: 161 tag errors + 280 trivial 2–4 step plans).
  - `autoenvscaling/rewind_pddl/rewind/loop.py`: Parallelized `initialize()` with a rolling `Semaphore(32)` + per-task error skip, and added opt-in `online_calibration: bool = False` (when `true`, skips offline calibration rollouts on seed and generated tasks, admits at `k=0` for B1 or `k=L//2` for REWIND/Bottleneck, adapts `k*` forward online on `0/8` groups, and retries empty variance draws up to 4×).
- **80-step PDDL Bottleneck run summary (`npu30971:~/runs/pddl-bottleneck-continue-T1S56Y/`)**:
  - Completed 80 steps on 8× Ascend 910B3 (`Qwen/Qwen3-8B`, thinking off, 4096 cap, `--save-freq 20`, `use_remove_padding=True`, `use_dynamic_bsz=True`); per-step NPU update ~20–38s (`log_prob` 4–8s, `actor` 12–27s, `publish` 3.6s).
  - Budget breakdown (244.9 GPU-h ≈ 30.6h wall): `calibrate` 51.2% (15.7h), `train` 33.4% (10.2h), `propose` 9.7% (3.0h), `validate` 5.7% (1.8h).
  - Eval results: 20-task pilot `k=0` `0/80 -> 21/80 (26.3%)`, all starts `22/320 -> 109/320 (34.1%)`; frozen 50-task holdout (`pddl-holdout80-TPSjm7`, 4096 cap) `0.5% -> 4.5%` (8 wins / 0 losses, 95% CI `[+1.5, +6.5] pp`, goal progress `2.8% -> 13.0%`, 189/200 hit 4096 output cap).
- **Tests**: Local `pytest tests/ -k "verl or model_proxy"` 10 passed, 3 skipped; `npu30971` verified clean imports for updated PDDL modules.
- **Next step**: Run matched B1 / REWIND / Bottleneck PDDL arms with `online_calibration = true`, higher output token cap (e.g. 12288), and the tightened proposer prompts.

---

## 2026-12-15 02:15 — Gemini, rewind-phase-2-3 (Fair first-group k=0 online calibration & async background PDDL generation)

- Refined `online_calibration = true` across `autoenvscaling/rewind_pddl/rewind/{pool.py,loop.py}` and `autoenvscaling/rewind_pddl/generation/proposer.py` so all three arms (`b1`, `rewind`, `bottleneck`) remain apples-to-apples fair while eliminating offline calibration overhead:
  - **Fair first-group `k=0` calibration**: Uncalibrated tasks enter the pool at `k_star = 0` (`Entry.calibrated = False`), with overflow seed tasks held in `RESERVE`. On their first training group at `k=0`, `Entry.would_b1_admit` is recorded (`0.25 <= mean <= 0.75`), and any group with variance is trained immediately: `>75%` retires (and promotes from `RESERVE`); `<25%` retires under `b1` (preserving original filtering semantics) and shifts `k_star` to the midpoint under `rewind`/`bottleneck` (adapting further forward on `0/8` and walking back toward `0` on `>=75%`).
  - **Background async API+CPU task generation**: Added `Generator.start_background(loop)` + `PDDLLoop._drain_bg_generation()` so DeepSeek API calls and Fast Downward validation run asynchronously alongside NPU training and drain deterministically at step boundaries.
- **Verification**: Local `pytest tests/ -k "verl or model_proxy or staircase"` passed (`23 passed, 3 skipped`); synced to `npu30971:~/Rewind`.

---

## 2026-12-15 02:25 — Gemini, rewind-phase-2-3 (Bounded `searching_k` start-finding, `would_b1_admit` logging, solver `stop`/`finish_reason`, & unit tests)

- **Bounded online start-finding (`autoenvscaling/rewind_pddl/rewind/{pool.py,loop.py}`)**:
  - Added `Entry.searching_k` and `Entry.search_groups`. The "0/8 → jump halfway forward" rule now activates **only** during the start-finding phase (from the first `k=0` `<25%` judgment until the first group with any success `max(scored) > 0`), then exits permanently and hands full control to the original staircase.
  - Added `unrecoverable` retirement + `RESERVE` promotion if the last startable `k` scores `0/8` or 4 search groups have zero success.
  - Logged `would_b1_admit` (`task_id`, `k0_mean`, `mode`, `verdict`, `retired`) immediately on first `k=0` judgment to both `out/online_calibration.jsonl` and (for generated tasks) `out/generated_task_audit.jsonl`, preserving the record after retirement.
- **Solver stop-sequence & `finish_reason` (`autoenvscaling/rewind_pddl/solver/{client.py,episode.py}`)**:
  - Added `EpisodeConfig.stop: tuple[str, ...] = ()` (TOML list converted to tuple in `load_config`), passed `"stop"` in `Client.complete()`, recorded `finish_reason` on `Completion` and each trajectory turn, and re-attached `"</actions>"` when stripped by vLLM on stop match.
- **Tests (`tests/rewind_pddl/test_online_calibration.py`)**:
  - Added 5 unit tests covering identical `k=0` first group across `b1`/`rewind`/`bottleneck`, B1 retirement & `RESERVE` promotion, REWIND 4-group start-finding & `unrecoverable` retirement, no post-search auto-jump on `0/8`, and `Client` `stop`/`finish_reason` handling.
  - Verification: local `.venv/bin/pytest tests/rewind_pddl/` passed (`28 passed, 6 skipped`); `npu30971` `pytest tests/rewind_pddl/` passed (`14 passed, 20 skipped`, covering AutoPlanBench/VAL/Fast Downward); local full `.venv/bin/pytest tests/ -q` reported `514 passed, 25 skipped, 1 failed` (the 1 failure is pre-existing macOS `tests/test_proposer_episode.py::test_rewind_episode_caps_solver_tool_and_accounts_recovered_logs`).
- **Next step**: Launch fresh 200-step PDDL Bottleneck RL on `npu30971` with `thinking=false`, `stop=["</actions>"]`, `max_tokens_per_turn=1024`, and `online_calibration=true`.

## 2026-12-09 15:10 UTC — Claude, rewind-phase-2-3 (veRL Ascend smoke on `vir-0001`, not passed)

- Ran the `767e951` veRL worker on `vir-0001` (container `npu30971`, CANN 8.5.0) with `Qwen3.5-0.8B` on 2 NPUs, env `verl-v091-cann91-py312`, `--rollout vllm` (no env has SGLang). A stand-in controller sampled on-policy answers from the worker's rollout API and wrote one bridge batch. Source copy: `~/projects/Rewind-767e951`, scripts and logs in `_smoke/` there.
- **Rewind side passed what it reached**: CPU rehearsal of `encode_row`/`training_batch` with the real Qwen3.5 tokenizer trains only assistant spans and masks tool output (rendered as `<|im_start|>user\n<tool_response>`). The FSDP2 actor loaded `Qwen3_5ForConditionalGeneration` (853M params) on 2 ranks.
- **Blocked by the environment, not Rewind**: `verl-v091-cann91-py312` was built for CANN 9.1. On this container's CANN 8.5.0, vllm-ascend's `_C_ascend` / `libvllm_ascend_kernels.so` fail to load (`undefined symbol: rtFunctionGetMetaInfoSize`). Effects in order: (1) veRL's IPC probe wants `ascend_toolkit_install.info`, which this CANN lacks (worked around with a smoke-only `sitecustomize` shim); (2) vLLM sleep mode (camem) fails, so `enable_sleep_mode=False` + `free_cache_engine=False` were needed; (3) Qwen3.5's `npu_gemma_rms_norm` is missing, so the vLLM engine dies in its first forward and the worker hangs in `init_workers`. No ready file, no update, no receipt.
- Observation for the real run: the Qwen3.5 chat template inserts an empty `<think>\n\n</think>\n\n` into every re-rendered assistant turn, so trained tokens can differ from sampled tokens when the solver ran with thinking. Check this against how solver trajectories are recorded.
- **Next step**: rerun on a host with CANN 9.1 (`npu30929` served Qwen3.5-9B with this env; it is currently occupied by another user's 8-card veRL job; `npu30001` refused SSH at the handshake on 12-09). The shim and sleep-mode overrides should then be unnecessary; drop them first. All smoke processes were stopped and all 8 NPUs on `vir-0001` are free.

## 2026-12-15 07:00 UTC — Claude, rewind-phase-2-3 (short-task table, parallel collect, budget cap)

- **Why**: online bottleneck run (`pddl-bottleneck-online-v1`, ~step 18) spent ~85% of turns on trajectories whose remaining reference plan was >20 steps (0 successes there; successful ones used <=13 actions), and `collect()` ran waves serially. Pool order also depended on planner completion order, so arms could start from different pools.
- **Changes** (`autoenvscaling/rewind_pddl/`):
  - `runtime.py`: `load_task_table`, `make_task_from_row` (stored reference plan, train-split + sha256 checked, plan re-validated by `PDDLTask`); `Rollouts` key gets `:cap<N>` when `budget_cap` is set.
  - `rewind/loop.py`: `LoopConfig.task_table` (JSONL; entries shuffled by `seed`) and `parallel_collect` (sample `max_envs_tried` envs at once, settle in sampling order, drop surplus after `envs_per_batch` groups without touching state or cached first groups; off = old wave behaviour). `initialize()` now admits strictly in entry order (chunked concurrency), so active/reserve membership is reproducible.
  - `solver/episode.py`: `EpisodeConfig.budget_cap` + `episode_budget()` (cap only lowers `max(10, factor*remaining)`).
  - `cmd/rewind_pddl/base.toml`: `parallel_collect = true`, `budget_cap = 64`, `plan_len_max = 30`, commented `task_table` line. The online run's own `base.toml` on the server is still different (3 actions/turn, deadend off, stop, 1024 tok); copy it for the three-arm run (not done here).
- **Table**: `~/runs/pddl-shortlist-20261215/short_8_30.jsonl` on `vir-0001` (copy in local `C:\reallab\short_tasks\`, not in git). 311 easy-train tasks with reference plan 8-30 steps (min of lama-first and 15 s seq-sat-lama-2011), deduped by canonical hash: spanner 121, sokoban 74, childsnack 65, blocksworld 39, floortile 12 (89 floortile unsolved). All 311 re-checked on the server (sha, train split, plan reaches goal). Built by `short_tasks/shortlist.py` (resumable; run it with `setsid nohup`, a plain background job died with the session).
- **Tests**: `tests/rewind_pddl/test_short_tasks.py` (5 new) + `test_online_calibration.py`: 10 passed locally (Windows, `.venv`, `pip install pddl==0.4.4`). `test_pddl.py` has 6 Windows-only failures (file locks, planner) that also fail on the clean tree. Not run: full `pytest tests/`, any NPU run.
- **Gotchas**: parallel collect always rolls out all 24 envs, so GPU work per step is higher than serial waves even though wall time should drop; measure with a 2-step trial. B1 will still retire almost every task at the first k=0 group (0/8 is the common outcome), decide that before the three-arm run. Floortile contributes few tasks, spanner dominates (39%).
- **Next step**: set `task_table` to the same file for all arms, use the online run's episode settings, trial 2 steps to confirm step time, then launch. Not yet done: fixed eval set (item 12), deadend check, infra_error investigation.

## 2026-12-15 — Claude, rewind-phase-2-3 (parallel collect settles every env)

- **Why**: with `parallel_collect` the first version rolled out up to 24 envs, kept the first 8 usable groups and threw the rest away (no training, no state update), so those tasks had to be re-run when drawn again.
- **Changes** (`autoenvscaling/rewind_pddl/rewind/loop.py`): every env that was rolled out is now settled (online calibration, k*, probes, retire/promote). `max_groups_per_batch` (default 0 = `envs_per_batch`) caps how many usable groups are trained, taken in sampling order. `adaptive_wave` (default off) sizes the wave as `ceil(1.25 * needed / recent_usable_rate)` over the last 5 collects (rate floor 0.05, never above what is left; whole budget until something has been observed). Defaults keep the old training volume; setting `max_groups_per_batch` > 8 or `adaptive_wave` changes per-step volume, so it must be identical for all arms.
- **Tests**: `tests/rewind_pddl/test_short_tasks.py` now covers settle-all, the group cap and wave sizing; 11 passed together with `test_online_calibration.py`.
- **Not done on purpose**: turning on `deadend_check`. A replay of 300 failed trajectories from `pddl-bottleneck-online-v1` (1229 checks, 60 per domain) found no provable dead end (about 370 solvable, 70 timeouts, 28 `incomplete`), so it would have saved no turns; likely failures are mostly illegal-action loops. Note for later: `planner.solve_from_state` defaults to 2 s, which is shorter than translation on big tasks; Fast Downward then exits with 232 and `run_episode` does not catch the `RuntimeError`, so enabling dead-end checks as-is can crash rollouts (6 s did not).
- **Next step**: decide `max_groups_per_batch` / `adaptive_wave` for all arms, then the 2-step timing trial.

## 2026-12-15 15:45 — Gemini, rewind-phase-2-3 (Raise `online_calibration` cold-start `max_tries` 4 → 32)

- **Why**: First live run of `pddl-bottleneck-short-v1` (`short_8_30.jsonl`, `parallel_collect=true`, `adaptive_wave=true`, `budget_cap=64`, `stop=["</actions>"]`, `1024` tok) ran **768 rollouts (4 waves × 24 envs) in 20 min (~5.0 min/wave, ~5.5× faster than `pddl-bottleneck-online-v1`)**, then exited on `RuntimeError: No group with reward variance at step 1` because 4 waves on a fresh 128-task `k=0` pool calibrated 75 tasks and only re-sampled 21 at midpoint without hitting a variance group yet.
- **Change** (`autoenvscaling/rewind_pddl/rewind/loop.py`): Raised `max_tries` under `online_calibration=true` from `4` to `32`, and added `or not self.pool.active()` to the early-exit check so an emptied pool stops immediately.
- **Verification**: `.venv/bin/pytest tests/rewind_pddl/ -q` passed (`34 passed, 6 skipped`); synced to `npu30971` and relaunched `pddl-bottleneck-short-v1`.

## 2026-12-15 — Codex, rewind-phase-2-3 (`017218d`, TMax Terminal restart)

- Added TMax inventory and Harbor Oracle validation commands, first-sampled seed calibration with same-policy group reuse, background fixed-Proposer generation, and an eight-group Terminal veRL profile. Pool review is still synchronous, and generated-task calibration shares the weight publication lock.
- Staged the checksum-verified TMax archive and 978 provisional candidates on `a3` under `/root/hejingyu/datasets/tmax-terminal-restart`. Two of three authored three-step Oracles passed the shared Docker validation with legal starts `0, 1, 2` (120 s and 139 s). The third failed its original verifier. Artifacts are under `pilot-S1QbJt`.
- Local Python 3.12 test suite: 524 passed, 25 skipped. No Terminal solver rollout or RL update was run. The 8 NPUs on `npu30971` were occupied by the running PDDL experiment.
- Next: validate more seeds and freeze a holdout manifest, then use an available eight-card window for one real Qwen3-8B update with thinking enabled. Measure usable-group yield and token lengths before fixing workload limits.

## 2026-12-15 — Codex, rewind-phase-2-3 (`30aeb72`, Terminal online calibration)

- Terminal now follows the PDDL warm-start logic on ordinary training batches. Seeds and validated generated tasks start at `k=0`. B1 filters by the first scored group, and REWIND searches later validated starts one group per draw before handing control to the staircase. The online collector retains distinct usable groups across retries at the same policy.
- New REWIND tasks validate Oracle splits during background generation. Solver calibration happens in the training sampler, so online generation releases the previous weight-publication dependency. The rollout journal persists search progress, and the generated-task audit records the B1 eligibility observation.
- Verification: Python 3.12 full suite rerun reported 528 passed and 25 skipped. B1, REWIND, and Bottleneck TMax configs loaded with 8 groups × 8 rollouts and the 200-step cap. No Terminal or PDDL job was started or changed for this update.
- Next: validate more TMax seed Oracles and freeze the holdout manifest before the first eight-card Terminal update. Pending REWIND seeds need validated legal splits before entering training.

## 2026-12-16 — Codex → Claude, rewind-phase-2-3 (`98651c8`, AppWorld Phase 1)

- Added isolated AppWorld SDK setup, official train-only extraction, executable Oracle checkpoints and a resumable CPU-worker scan. Each accepted intermediate start passes fresh prefix replay, verifies as incomplete, and passes the original task verifier after suffix replay. The Solver handoff preserves app database state and clears private Oracle variables, observations and interaction counters.
- Official Train data 0.2.0, SDK `42b5bcf3cd334fee33f0c37c02070a9f5807add5`. Replay passed 90/90 references. Easy 21/36 tasks with nonzero starts (30 starts), Medium 30/36 (36), Hard 18/18 (21). Median API calls 36/35/65 and median expert steps 2/2/2 across those difficulties.
- Tests: Python 3.12 suite reported 531 passed and 25 skipped. Local artifacts are `~/.cache/rewind/appworld/train-d{1,2,3}/oracle.jsonl`. The [AppWorld runbook](../../cmd/rewind_appworld/README.md) records setup, reproduction and handoff.
- Next: implement the official AppWorld Solver interaction and supervised CPU rollout workers, then measure Qwen3-8B thinking-on success, tokens and latency on Easy tasks. After the pilot, reuse PDDL's online collection and confirm one real veRL update. No model rollout or RL update has run, and the live PDDL experiment was left alone. Dynamic generation remains deferred.

## 2026-12-16 — Claude, rewind-phase-2-3 (AppWorld Solver, workers, pilot driver)

- Added `rewind_appworld/solver.py` (system prompt, one fenced Python block per turn, official `world.execute`, observation clipping, per-turn kinds: ok / invalid_code / truncated / execution_error), `rollout.py` (one spawned process per rollout, fresh World, `replay_for_solver` handoff, wall-clock kill, records `ok | timeout | infra_inference | infra_replay | infra_worker`) and `pilot.py` (k=0 versus later validated starts, resumable `rollouts.jsonl`, `summary.json`).
- Tests: `tests/rewind_appworld/test_solver.py` uses fake World/client and real spawned workers (10 passed with `test_oracle.py`). **Not run against the real AppWorld SDK**: it is not installed on the Windows PC (no WSL/uv) and the Python 3.10 NPU container lacks uv/git-lfs. SDK attribute names used in `render_task` (`task.supervisor.first_name/last_name/email/phone_number`) are guarded with `getattr` but unverified. The prompt wording is mine, not the official ReAct prompt.
- No model rollout or RL update was run. Live PDDL run untouched.
- Next: build the SDK env on a Linux CPU host (runbook in `cmd/rewind_appworld/README.md`), regenerate `train-d1/oracle.jsonl`, run `python -m autoenvscaling.rewind_appworld.pilot` against an inference endpoint, then read tokens and success to set budgets.

## 2026-12-16 — Claude, rewind-phase-2-3 (AppWorld env on a3)

- Built the AppWorld SDK environment on a3 and reran the Easy scan: 36/36 replayed, 21 tasks with later starts, 0 errors, matching Codex's Mac result. Details in ENVIRONMENT.md. No model rollout run; no NPU host touched.
- Next: pilot with Qwen3-8B needs an inference endpoint reachable from a3 (not yet chosen).

## 2026-12-16 — Claude, rewind-phase-2-3 (thinking-ON loss mask for AppWorld)

- The veRL worker rendered one whole conversation and put loss on every assistant turn. Qwen3 templates drop reasoning from earlier turns, so with thinking ON those tokens differ from what the model generated. **Upstream file changed**: `training/verl/worker.py::encode_row` takes an opt-in row key `loss_last_turn_only`; rows without it behave as before.
- `rewind_appworld.solver.training_rows` emits one row per reply (history as context, loss on the reply, `reasoning_content` restored) and skips `finish_reason=length` replies. `extract_code` ignores code inside `<think>`.
- Tests: `tests/rewind_appworld` 12 passed; the old mask assertions checked by a script (`tests/test_rewind_verl.py` needs `harbor`, not installed on the PC). Not yet checked against the real Qwen3-8B tokenizer: do that on the NPU host before the first update.
- NPU host: SSH to `vir-0001` timed out at banner exchange after a partial upload (the jump hosts answer). AppWorld SDK is not yet installed there (`~/appworld/stage/` holds source and LFS bundles; `data.bundle` is truncated).

## 2026-12-16 — Codex, rewind-phase-2-3 (AppWorld inference smoke on 30971 and a3)

- AppWorld executes each Python block on the rollout subprocess's main thread so the SDK can enforce its per-execution SIGALRM. Episode and turn timing use an OS monotonic clock on Linux and macOS because the SDK freezes Python's monotonic clock while a World is open.
- Served the shared Qwen3-8B checkpoint with vLLM 0.13.0 on one 910B3 at `127.0.0.1:18571`. Ran the AppWorld SDK on a3 through an SSH tunnel. The initial attempt timed out at six minutes. The retry used thinking on, up to 4096 output tokens per turn and two turns per rollout. The deployment script and log are in `npu30971:~/runs/appworld-qwen3-8b-Gxxl51/`. Stopped the server and confirmed all eight devices were free.
- Official task `e3d6c94_3` scored 1/9 checks at `k=0` and 3/9 at `k=1`. Neither rollout completed the full task. Output counts were 4055 and 3651, including reasoning. The API returned reasoning text and omitted its token subtotal. Parent-process wall times were 246.162 s and 225.001 s. The timing fix landed after the retry. The records are in `a3:/root/hejingyu/appworld/pilot-30971-fixed-EQmC0a/`.
- Tests passed on the full-suite retry with 540 passed and 25 skipped. The first run had one PDDL planner test timeout. A separate check against the real AppWorld SDK verified that the clock advances under its frozen time.
- Next, run the 64-rollout Easy pilot with a fresh output directory and the updated solver on a3. Measure token and latency distributions and count usable groups before attempting the first veRL update.

## 2026-12-16 16:48 — Gemini, rewind-phase-2-3 (Use official AppWorld ReAct prompt in `rewind_appworld/solver.py`)

- Replaced the hand-written 15-line `SYSTEM_PROMPT` in `autoenvscaling/rewind_appworld/solver.py` with AppWorld's verbatim official `experiments/prompts/react_code_agent/instructions.txt` (vendored at `autoenvscaling/rewind_appworld/official_react_instructions.txt`), parsed into strictly alternating `user`/`assistant` chat messages via `build_initial_messages(world)` with all placeholders (`main_user.*`, `app_descriptions`, `instruction`) rendered and a single REWIND intermediate-state reminder added to Section A.
- Recorded `prompt_messages` in `run_episode()` and updated `training_rows()` to start at `episode.get("prompt_messages", 0)` so loss is NEVER placed on the official few-shot demonstration assistant turns.
- Added `test_official_react_prompt_renders_alternating_messages` in `tests/rewind_appworld/test_solver.py`. Verification: `.venv/bin/pytest tests/rewind_appworld/ -v` passed (**13 passed in 1.83s**).

## 2026-12-16 17:05 — Gemini, rewind-phase-2-3 (Merge Codex AppWorld veRL bridge & analyzer from `a3`)

- Merged Codex's AppWorld training & analysis modules from `a3:/root/hejingyu/appworld/rewind-appworld-train/` while preserving the official ReAct prompt from `6023b5d`:
  - Added `autoenvscaling/rewind_appworld/train.py` (reusing `PDDLLoop`, `PDDLPool`, and `VerlBridgeTrainer`) and `autoenvscaling/rewind_appworld/analyze.py`.
  - Updated `autoenvscaling/rewind_pddl/solver/client.py`, `autoenvscaling/rewind_appworld/{rollout.py,solver.py}`, `autoenvscaling/rewind_pddl/rewind/loop.py` (`self.make_group`), and `autoenvscaling/training/verl/worker.py` (`appworld_rollout_tokens` exact token-ID check + per-episode normalized advantage weighting).
- Verification: `import autoenvscaling.rewind_appworld.{train,analyze}` OK; `.venv/bin/pytest tests/rewind_appworld/ tests/rewind_pddl/ tests/test_rewind_verl.py -q` passed (**55 passed, 6 skipped**).

## 2026-12-16 — Claude, rewind-phase-2-3 (new `rewind_toolcall` domain: EnvFactory pool, BFCL target)

- Added `autoenvscaling/rewind_toolcall/`, `cmd/rewind_toolcall/` (README, `base.toml`, `pool_v1.jsonl` with 285 task digests) and `tests/rewind_toolcall/`. No existing file was changed. It subclasses `PDDLLoop`/`PDDLPool`/`Rollouts` and reuses calibration, staircase, bottleneck, the veRL bridge and the worker's sampled-token path (metadata key `appworld_rollout_tokens`).
- Tool modules are not vendored: RolandXMR/verl `99f4e37` (`EnvFactory/tools`, Apache-2.0); rows from HF `LARK-Lab/EnvFactory-RL`.
- CPU only: 50 tests passed. Short runs of all four arms on the real pool with a scripted Solver passed. No model, veRL worker, Proposer API or BFCL install has been used. `tests/rewind_pddl` shows 6 failures on the Windows PC (no Fast Downward, Windows file locking).
- Gotchas: the Windows PC rebooted three times during local rehearsals and a full pytest run; Kernel-Power records bugcheck 0x124 (hardware error), also seen on 12-03 and 12-15. Run heavy things on a server. State equality fails 15/113 pool tasks when only free-text/optional (`masked_arguments`) values are changed. Widest prompts are about 68k characters. Rollout files grew about 20 MB per step with a stand-in tokenizer.
- The full `pytest` run did not finish on the PC (reboot). Whole-suite collection has 11 errors there (`harbor` not installed), the same with or without the new tests.
- Next: user decision on the state-check strictness, then a Qwen3-8B pass-rate pilot on the pool.

## 2026-12-16 — Claude, rewind-phase-2-3 (`rewind_toolcall` verifier false negatives, time zone, a3 checks)

- Audit: 43 of 285 tasks required composed text (messages, notes, search phrases) word for word, which no model can guess. `verifier.py` now accepts other wording if it is non-empty, keeps the numbers/emails/links taken from the task and shares at least 20% of the reference's words, and compares state with the reference replayed in that wording. Extra read-only look-ups are replayed too. Lexical check only, not a judgement of meaning. Other arguments (quantity, speed, zip code, condition) stay strict.
- `ToolLibrary` pins UTC+8; `pool_v1.jsonl` is now 287 rows (807 and 1103 reproduce under UTC+8), `pool_capacity = 287`.
- Tests on a3: toolcall + appworld + pddl 102 passed, 6 skipped; on the real pool the reference passes and doing nothing fails at all 1462 starts; reworded passes 55/55, "ok"/unrelated text fails 55/55; four arms ran 12 steps each with a scripted Solver. No model used. No existing (non-toolcall) source file changed; `harbor` tests not run (not installable on a3).
- Next: Qwen3-8B pass-rate pilot on the pool, and read some of its "failed" transcripts to check the verifier.

## 2026-12-16 — Claude, rewind-phase-2-3 (`rewind_toolcall`: composed-text tasks left out, pool 232)

- User decision: run experiments on tasks that can be graded objectively. `build_task` now rejects a task whose reference composes text (messages, notes, search phrases) unless `free_wording=True`; data build, Proposer validation and pool restore all go through it, and the Proposer prompt asks for verbatim wording. `pool_v1.jsonl` = 232 rows, `pool_capacity = 232`.
- Tests on a3: toolcall + appworld + pddl 104 passed, 6 skipped; reference passes and no-op fails at all 1160 starts; a repeated look-up passes 222/222; four arms ran 12 steps each with a scripted Solver. No model used.
- Gotcha: 14 of the 232 still have an exact-match argument a model may reasonably write differently (Airtable filter formulas, "Sacramento, CA", optional/default arguments). Not excluded; check them in real transcripts.
- Next: Qwen3-8B inference-only pass-rate pilot on the 232 tasks (needs a GPU/NPU and the user's go-ahead; a small script around `run_episode` against an OpenAI-compatible endpoint is still to be written).

---

## 2026-12-17 11:35 — Gemini, rewind-phase-2-3 (CANN 8.5.0 ACLGraph env, Qwen3-4B toolcall pilot, 120-step pure-REWIND RL & BFCL v4 Multi-Turn eval)

- **New CANN 8.5.0 + ACLGraph env on `npu30971`** (`/data/zju-48/hejingyu/envs/verl-cann85-py312`):
  - Rebuilt `vllm-ascend` against `/usr/local/Ascend/cann-8.5.0` (495 AscendC ops + `vllm_ascend_C.so`, original `verl-v091-cann91-py312` untouched). Confirmed `enforce_eager=False` (`CUDAGraphMode.FULL_AND_PIECEWISE`, 35 decode ACLGraphs in 24s / 0.47 GiB).
  - Single-NPU Qwen3-8B (BF16, Thinking ON, 512 tok) benchmark: `conc=1`: `64.4 tok/s`, `conc=8`: **`471.4 tok/s` per card (`59.0 tok/s` per req, 3.7× over `--enforce-eager` `~127 tok/s`)**, `conc=16`: `692.8 tok/s`.
- **Qwen3-4B (Thinking ON) `rewind_toolcall` 256-rollout Pilot (`npu30971:/data/zju-48/hejingyu/runs/toolcall-pilot-qwen3-4b/`)**:
  - 32 tasks × `{k=0, k=mid}` × 4 rollouts on 8× 910B3 DP=8 (`max_tokens_per_turn=4096`): completed in **190.1s** (`442,082` tokens, `2,325 tok/s` end-to-end, `0` truncations, `return_token_ids=True` `256/256` OK).
  - Pass rate: `k=0` **9/128 (7.0%)** → `k=mid` **40/128 (31.3%, 4.4×)**; variance groups `2/32 → 8/32 (4.0×)`; of 29 B1-rejected hard tasks (`<25%` at `k=0`), **11/29 (37.9%)** succeeded at `k=mid` alone.
  - Failed-transcript audit (207 fails): 148 (71.5%) missing required follow-up tool calls, 31 (15.0%) 0 calls made, 28 (13.5%) wrong args/failed call — verifier signal is clean.
- **120-step Qwen3-4B (Thinking ON) RL run on 232-task pool (`npu30971:/data/zju-48/hejingyu/runs/toolcall-ours-qwen3-4b/`)**:
  - Exact 232-task `pool_final.jsonl` matching `cmd/rewind_toolcall/pool_v1.jsonl`, 0 overlaps with BFCL v4 `--holdout`, exact token-ID alignment verified (0 mismatches), FSDP2 update ~21–150s/step (~3.5–3.9 min/step total).
  - Note: Proposer (`dashscope/deepseek-v4.1-flash` on `10.130.138.46:8010/v1`) returned `403`/`429` (`dashscope` unavailable), so **0 generated tasks were admitted** — making this a clean **120-step pure-REWIND (no SFT, no synthesis)** run on the 232-task pool.
  - Pool training curve (15,837 rollouts by Step 112): overall success **9.7% → 56.4%**, full-task **`k=0` success 6.8% → 48–54% (~7×)**; online calibration showed `would_b1_admit=23` vs `searching_k=196` (`unrecoverable=97`, ~99 rescued by REWIND). Stopped cleanly at `global_step_120` and merged HF weights to `npu30971:/data/zju-48/hejingyu/runs/bfcl-step120-qwen3-4b/hf_model`.
- **Official BFCL v4 Multi-Turn Eval (800 cases, `bfcl-eval 2026.3.23`, `autoenvscaling.rewind_toolcall.evaluate`)**:
  - **Step-0 Qwen3-4B baseline** (`bfcl-baseline-qwen3-4b/bfcl_summary.json`): Overall **31.13%** (`249/800`) — `base` `36.0%` (72/200), `long_context` `23.0%` (46/200), `miss_func` `34.5%` (69/200), `miss_param` `31.0%` (62/200).
  - **Step-120 pure-REWIND Qwen3-4B** (`bfcl-step120-qwen3-4b/bfcl_summary.json`): Overall **32.25%** (`258/800`, **+1.13 pp**) — `base` **`48.5%` (97/200, +12.5 pp)**, `long_context` **`26.5%` (53/200, +3.5 pp)**, `miss_func` `29.0%` (58/200, `-5.5 pp`), `miss_param` `25.0%` (50/200, `-6.0 pp`).
  - **Diagnosis**: Pure execution tasks (232/232 require calling all tools, 0 clarification/refusal tasks) + `use_kl_loss=False` over 120 steps strongly boosted multi-turn execution (`base +12.5 pp`, `long_context +3.5 pp`) while making the model over-eager to call tools on `miss_func`/`miss_param` where abstaining/asking is required.
  - All 8/8 NPUs on `npu30971` verified free.
- **Next**: Test earlier checkpoints (`global_step_60`/`80`) or add KL penalty / switch Proposer off `dashscope` to enable dynamic synthesis, and run matched `--arm static` baseline for fair comparison.

---

## 2026-12-18 18:24 — Gemini, rewind-phase-2-3 (Run 2 200-step KL + 1,523-pool + 16-conc Proposer complete; BFCL v4 Multi-Turn forensic comparison across S0 / R1-S120 / R2-S40 / R2-S160 / R2-S200)

- **Completed Run 2 (`npu30971:/data/zju-48/hejingyu/runs/toolcall-ours-v2-kl-1523/`, 200/200 steps, `rc=0`)**:
  - Config: `Qwen/Qwen3-4B` (Thinking ON), `--arm ours`, expanded 1,523-task pool (`pool_min2.jsonl`, 0 BFCL overlap, 0 free-wording), `use_kl_loss=True`, `kl_loss_coef=0.001`, `kl_loss_type=low_var_kl`, 16-concurrency `DeepSeek-V4.1-Flash` Proposer (`389412d`), `save_freq=20`, `max_actor_ckpt_to_keep=3` (full 45 GB ckpts remaining on disk: `global_step_20`, `40`, `160`, `180`, `200`).
  - Training metrics (**34,117 rollouts**, **1,516 training groups**: `1,006 k=0`, `510 k>0`, `468 generated`):
    - Cumulative success **47.82%** (`k=0` **49.42%**, `k>0` **44.83%**); final 500-rollout bucket (`34.0k`) reached **61.6%** (`k=0` **60.9%**, `k>0` **62.3%**); peak buckets `k=0` **66.3%**, `k>0` **66.7%**, `k>0` share up to **59.4%** (`avg_k` up to **1.44**).
    - Proposer: **1,793 / 2,365 accepted (75.8%)**, 0 NPU idle time after Step-40 16-concurrency hot restart.
    - Bottleneck end-to-end verified: `probe_observed=109`, `triggered=2`, `generation_started=2`, `prop_bn_ok=3`, `exercise_result=3`, `waiting_ended=1`.
    - Calibration (2,156 tasks incl. generated): `too_easy=782`, `searching_k=716`, `in_band=448`, `unrecoverable=210`.
- **Official BFCL v4 Multi-Turn Eval (800 cases, `bfcl-eval 2026.3.23`)**:
  - **Step-0 baseline** (32K ctx): Overall **31.13% (249/800)** — `base 36.0%`, `long_ctx 23.0%`, `miss_func 34.5%`, `miss_param 31.0%` | `logic_err=380`, `force_terminated=19`, `inf_err=44`.
  - **Run 1 Step-120** (32K ctx): Overall **32.25% (258/800, +1.13 pp)** — `base 48.5%`, `long_ctx 26.5%`, `miss_func 29.0%`, `miss_param 25.0%` | `logic_err=258`, `force_terminated=179`, `inf_err=57`.
  - **Run 2 Step-40** (`bfcl-v2-step40-qwen3-4b`, **40960 native ctx**): Overall **36.75% (294/800, +5.63 pp, ALL 4 categories positive!)** — `base 47.0% (+11.0)`, `long_ctx 27.0% (+4.0)`, `miss_func 40.0% (+5.5)`, `miss_param 33.0% (+2.0)` | `logic_err=354`, `force_terminated=25`, `inf_err=28`.
  - **Run 2 Step-160** (`bfcl-v2-step160-qwen3-4b`, 40960 ctx): Overall **25.88% (207/800)** — `base 41.5%`, `long_ctx 24.0%`, `miss_func 24.0%`, `miss_param 14.0%` | `logic_err=196`, `force_terminated=184`, `inf_err=158`.
  - **Run 2 Step-200** (`bfcl-v2-step200-qwen3-4b`, 32K ctx): Overall **29.38% (235/800)** — `base 42.5%`, `long_ctx 21.0%`, `miss_func 26.5%`, `miss_param 27.5%` | `logic_err=205`, `force_terminated=217`, `inf_err=76`.
- **Root-Cause Diagnosis (Code-Verified in `autoenvscaling/rewind_toolcall/{solver.py,verifier.py}`)**:
  - Real tool-use logic errors (`instance_state_mismatch + execution_response_mismatch`) dropped monotonically by **46–48%** (`380 → 354 → 205 / 196`) from Step-0 to Step-160/200 across all 4 categories.
  - However, `force_terminated` (20-step tool-calling loops) exploded **11×** (`19 → 25 → 184 → 217`, e.g. `93/200` on `miss_func` at Step-200), directly caused by 3 reward-hacking loopholes in `solver.py` + `verifier.py`:
    1. `solver.py:116-155` scores `budget_exhausted` episodes (model never stops to answer the user) and still awards full `reward=1.0`.
    2. `solver.py:132-136` ignores `failed_calls` (`ok=False` calls are neither appended to `made` nor penalized).
    3. `verifier.py` allows unlimited extra/read-only calls with 0 penalty (unlike upstream EnvFactory's `tool_reward_fcn.py`, which applies `-0.05` per extra call and `-0.05` per format error).
  - Also confirmed in training telemetry: `rows/step` more than doubled from `~140` (Steps 1–40) to `300–419` (Steps 160–200) and `tokens/step` climbed from `~0.8M` to `2.0–2.6M`.
  - All 8/8 NPUs on `npu30971` verified free.
- **Next (Run 3 proposal)**:
  - Close the 3 reward-hacking loopholes in `solver.py` (require `outcome == "answered"` for positive reward; add extra-call / failed-call / unreadable-call penalty or strict cap), raise `kl_loss_coef` (`0.005`–`0.01`), set `max_actor_ckpt_to_keep=10` to retain all intermediate checkpoints (`20/40/60/80/100/120`), and always evaluate with `--max-model-len 40960`.

---

## 2026-12-19 23:58 — Gemini, rewind-phase-2-3 (Run 3 Dual-Reward + Priority Bottleneck hits **44.13%** on official BFCL v4 Multi-Turn at Step 240, +13.00 pp over Step-0 with pure RL / 0 SFT; seamless resume 240 → 360 running)

- **Run 3 (`npu30971:/data/zju-48/hejingyu/runs/toolcall-ours-v3-dualreward-1523/`)**:
  - Codebase: commits `51aa8aa` (dual-reward decoupling: binary `episode_success` for REWIND curriculum/bottleneck vs shaped continuous `train_reward` with `-0.05` penalty per extra/failed/format-error call and `0.0` on `budget_exhausted`/`truncated`, plus Proposer stop-only failure filtering) + `e4ea3a9` (recent-window `max_probe_success_rate=0.25`, `min_capability_gap=0.50`, `prioritize_candidates=true`, `priority_slots_per_batch=2`).
  - Config: pure RL (0 SFT) from `Qwen/Qwen3-4B` (Thinking ON), 1,523-task pool (`pool_min2.jsonl`), `kl_loss_coef=0.001 (low_var_kl)`, `lr=1e-6`, `save_freq=20`, all checkpoints `global_step_20..240` retained.
  - **Training health through 240/240 steps** (native FSDP2 + `pool.jsonl` seamless resume at Step 120 → 240):
    - **Zero looping bloat**: `rows/step` stayed flat at `~160–250` all the way to Step 240 (`Step 120 = 190`, `Step 200 = 191`, `Step 239 = 179`, `Step 240 = 220` vs Run 2's `300–419` collapse); overall `answered` rate `~95.8%` (`LAST500` around Step 200 reached `98.6%`, `fail = 0.12`).
    - Full `8/8` valid groups on every step; 1,523 seed pool 100% calibrated.
    - **Bottleneck end-to-end causality verified** (by Step 223: `72 probes → 22 triggered → 57 exercise_result / 49 exercise_update → 17 retest_result`, vs Run 2's `109 probes → 2 triggered`):
      - `bn-envfactory/2152-1` (`k_b=1, k*=2`): `0/16 (0%)` before → **`5/8 (62.5%)` `unlocked`** after targeted exercises.
      - `bn-envfactory/902-0` (`k_b=0, k*=1`): `0/16 (0%)` before → **`3/8 (37.5%)` `unlocked`** after targeted exercises.
      - `bn-envfactory/2794-0` (`k_b=0, k*=1`): `0/16 (0%)` before → `2/16 (12.5%)` (broke zero, `unresolved`).
- **Official BFCL v4 Multi-Turn Eval (800 cases, `bfcl-eval 2026.3.23`, `--max-model-len 40960`)**:
  - **Step-0 baseline**: Overall **31.13% (249/800)** — `base 36.0%`, `long_ctx 23.0%`, `miss_func 34.5%`, `miss_param 31.0%` | `force_terminated=19`, `inf_err=44`.
  - **Run 3 Step-120** (`bfcl-v3-step120-qwen3-4b/bfcl_summary.json`): Overall **39.75% (318/800, +8.63 pp)** — `base 50.5% (+14.5)`, `long_ctx 32.5% (+9.5)`, `miss_func 42.5% (+8.0)`, `miss_param 33.5% (+2.5)` | **`force_terminated=14`**, `inf_err=29`, `logic_err=439`.
  - **Run 3 Step-240** (`bfcl-v3-step240-qwen3-4b/bfcl_summary.json`): Overall **44.13% (353/800, +13.00 pp / +104 tasks over Step-0!)** — `base 54.5% (+18.5)`, `long_ctx 37.0% (+14.0)`, `miss_func 45.5% (+11.0)`, `miss_param 39.5% (+8.5)` | **`force_terminated=11` (all-time low!)**, `inf_err=28`, `logic_err=408`.
  - Surpasses EnvFactory paper Qwen3-4B RL-only (`41.38%`, `+7.88 pp` over its `33.50%` base) in both absolute accuracy (**`+2.75 pp`**) and relative gain (**`+5.12 pp`**), and nearly matches EnvFactory SFT-only (`44.25%`) with **zero SFT**.
- **Active overnight run & disk cleanup**:
  - Cleaned superseded Run 1/Run 2 `ckpt/` + `bfcl-v2-*/hf_model` (~350 GB freed → `1.1 TB` available on `/data/zju-48`).
  - Launched native seamless resume **Step 240 → 360** (`SUPERVISOR_PID=2295253`, verified `Rewind step 241: rows=200` healthy), ETA ~07:30–08:00 CST.
- **Next**:
  - Evaluate `global_step_360` (and optionally `global_step_300` / `global_step_320`) on official BFCL v4 (`40960` ctx) once finished; verify 8/8 NPUs free.

---

## 2026-12-20 13:19 — Gemini, rewind-phase-2-3 (Run 3 Step 360 hits **46.00%** on official BFCL v4 Multi-Turn, +14.88 pp / +119 tasks over Step-0 with pure RL / 0 SFT!)

- **Run 3 (`npu30971:/data/zju-48/hejingyu/runs/toolcall-ours-v3-dualreward-1523/`) completed 360/360 steps cleanly**:
  - All 18 checkpoints (`global_step_20`..`global_step_360`, 45 GB each) retained intact on disk.
  - Zero looping bloat through Step 360 (`Steps 353–360 rows/step = 209–274`, `Step 360 = 264`).
- **Official BFCL v4 Multi-Turn Eval (800 cases, `bfcl-eval 2026.3.23`, `--max-model-len 40960`, `bfcl-v3-step360-qwen3-4b/bfcl_summary.json`)**:
  - **Step-0 baseline**: Overall **31.13% (249/800)** — `base 36.0%`, `long_ctx 23.0%`, `miss_func 34.5%`, `miss_param 31.0%` | `force_terminated=19`, `inf_err=44`.
  - **Run 3 Step-120**: Overall **39.75% (318/800, +8.63 pp)** — `base 50.5%`, `long_ctx 32.5%`, `miss_func 42.5%`, `miss_param 33.5%` | `force_terminated=14`, `inf_err=29`.
  - **Run 3 Step-240**: Overall **44.13% (353/800, +13.00 pp)** — `base 54.5%`, `long_ctx 37.0%`, `miss_func 45.5%`, `miss_param 39.5%` | `force_terminated=11`, `inf_err=28`.
  - **Run 3 Step-360**: Overall **46.00% (368/800, +14.88 pp / +119 tasks over Step-0!)** — `base 57.5% (+21.5)`, `long_ctx 35.0% (+12.0)`, `miss_func 49.0% (+14.5)`, `miss_param 42.5% (+11.5)` | **`force_terminated=11` (all-time low!)**, `inf_err=34`, `logic_err=387`.
  - With **pure RL (0 SFT)**, surpasses EnvFactory Qwen3-4B RL-only (`41.38%`, `+7.88 pp`) by **`+4.62 pp`** absolute (`+7.00 pp` relative gain), surpasses EnvFactory SFT-only (`44.25%`) by **`+1.75 pp`**, and matches EnvFactory Full SFT+RL's relative gain (`+14.88 pp` vs `+15.00 pp`).
  - All 8/8 NPUs on `npu30971` verified free.

---

## 2026-12-21 - Claude, rewind-phase-2-3 (new arm `targeted`)

- Run 3 bottleneck findings: 64 found (half after step 270), 27 never reached authoring, 14 retested, 3 passed. 54 of the 90 sampled exercises were solved at once, and exercises were 144 of 2,880 trained groups.
- Added `--arm targeted` (`rewind_toolcall/targeted.py`, README section, `cmd/rewind_toolcall/run4_targeted.toml`): scheduled scans, a separate diagnosis call, a Solver check before an exercise is accepted, reserved slots, parents out of training until retested, and a 25% control group. `ours` is unchanged.
- Shared code changed: `StaircaseConfig.commit_perfect_probe` (default off, the tested behaviour), on in `run4_targeted.toml`.
- Tests: scripted Solver and Proposer only. No model, NPU or Proposer API was used, and all `[targeted]` values are untuned.
- Next: a short run past step 20 on the NPU host to see scan time and the share of accepted exercises, then Run 4 from step 0 in a fresh output directory.
- `run4_targeted.toml` sets `pool_capacity = 384`. In Run 3 all 1,523 initial tasks were in play: of 987 tasks first judged too hard, 74 were ever tried from step 0 again and 16 reached 50% there. The waiting tasks enter as others retire.
- `run4_targeted.toml` also sets `max_groups_per_batch = 12` (Run 3 threw away 931 of 3,811 usable groups) and `episode.credit_unchanged_state = false`: where the state is already right at the start, its 0.5 is paid only together with all required calls. Replaying Run 3's attempts, wrong attempts pushed above their group mean fall from 28% to about 12% (read-only tasks were inferred from the records). The default keeps the old reward, so use the same setting in every arm of a comparison.
- Scan results now also move the start of scanned tasks that are not stuck: to the earliest start with at least 25% success.
- `[synthesis] try_first = true` (`rewind_toolcall/ordinary.py`, on in `run4_targeted.toml`, off in `base.toml`) replaces the background Generator. In Run 3, 715 of 1,717 ordinary assignments used a parent nobody had tried, and 42% of the new tasks were too easy. Now parents must have been tried, a new task is tried 8 times before admission (too easy: rewritten at most twice), and new tasks get half of the seats retired tasks leave. It works in `b1`, `b2` and `targeted`, so run the baseline from the same file.
- Exercises are now meant as the missing step on a cliff, so the Solver alone must solve 1 to 4 of 8 (before: 0 to 2) and, with the stuck step done, at least 6 and at least 3 more. An exercise it never solves gives RL nothing to compare. In Run 3, of 418 failing starts whose next start was also tried (160-step windows, mostly 8 attempts each), 224 were cliffs (next start >= 75%), 69 slopes, and 125 failed from the next start too. `targeted_events.jsonl` now stores the success rate of every scanned start, to measure this properly.
- Review after the push (no training yet):
  - Control tasks were retested on a clock that started at once, while practised tasks first waited for a slot. A schedule simulation gave a median of 41 steps from discovery to retest for controls and 133 for practised tasks, so general progress alone would have favoured practice. Controls are now retested once, with the practised tasks of their own scan. `targeted_summary.json` reports the waiting time of both groups.
  - A reply with the wrong JSON types (for example a call written as plain text) raised an unexpected error, and the same question was then asked again at every step. It is now rejected with a reason like any other bad reply.
  - Do not use `--steps 30` for a pilot: the run would close all open practice at its last step, and a later resume could not continue it. Start with the full `--steps 360` and look at the files while it runs.

---

## 2026-12-21 - Claude, rewind-phase-2-3 (changes to `targeted` before Run 4)

- The diagnosis now names one cause and a reminder. The Solver tries the stuck step with the reminder, and exercises are written only for a cause whose reminder helped (two guesses at most). Status `cause_unknown` is new; `targeted_summary.json` counts tried and helpful reminders.
- Tasks that stay stuck, have no confirmed cause or are at fault now leave the pool. Before, they went back to the start after the stuck step, where they are always solved, and no review rule ever retired them.
- Scans: every 10 steps 8 tasks instead of every 40 steps 32. The cost is the same, stuck tasks are found earlier and arrive evenly.
- Exercise checks, reminder tests, practised retests and the trials of ordinary new tasks now run side by side. They ran one after the other, and training waited for each.
- Tests use a scripted Solver and Proposer. Nothing here has run with a real model.

## 2026-12-21 - Claude, rewind-phase-2-3 (new tasks pass the pool audit)

- Run 4 (1.7B) showed defective tasks among stuck ones: of 21 generated stuck tasks, about 4 needed values the agent cannot know or steps nobody asked for. The initial pool was cleaned with `analysis/run4_targeted_1.7b/audit_pool.py` (1,122 kept), so Run 5 should use `pool_min2_clean.jsonl`.
- `[proposer] audit = true` (new `audit.py`, on in `run4_targeted.toml`) runs that same prompt and model at temperature 0 on every new ordinary task and exercise, before it is tried. The prompt also gets the results of the reference calls: the pool audit lacked them and dropped tasks whose IDs come from an earlier call (envfactory/2075). A test keeps the prompt identical to the pool audit's apart from that section. Rejections count as a revision with reason `audit: <defect>: <reason>`. Unreadable replies keep the task, as in the pool audit.

---

## 2026-12-22 - Antigravity, rewind-phase-2-3 (Run 5 `Qwen3-4B` clean-pool + `targeted` + `audit=true` @ Step 210 & BFCL v4 Step-200)

- **Run 5 (`toolcall-targeted-v5-clean-qwen3-4b`, `Qwen3-4B`, `pool_min2_clean.jsonl` 1,122 tasks, `audit=true`, `slots_per_batch=4`)**: stopped at Step 210 / 360 (`41,093` rollouts, `2,359` training groups @ `11.23`/step: `k>0` `36.3%`, `ordinary_gen` `31.8%`, `targeted_ex` `15.6%`).
- **Targeted Practice (19 scans, 61 cliffs)**: `hints` `25/74 (33.8%)` helped, `36` exercises accepted (`369` groups trained). All queued tasks finished retest: **Treated (`19`)** `8.2% -> 14.5% (+6.3 pp)`, `3/19 (15.8%)` passed (`2` first-round, `1` second-round; none passed after Step 127); **Control (`6`)** `4.2% -> 6.3% (+2.1 pp)`, `0/6` passed.
- **Pre-trial Audit**: `ordinary` `419 keep / 21 drop` (`4.8%`), `targeted` `109 keep / 4 drop` (`3.5%`).
- **Official BFCL v4 Multi-Turn (800 tasks, `--max-model-len 40960`) on `global_step_200`**: **`44.13%` (353/800, +13.00 pp vs Step-0 `31.13%`)**, tying Run 3 Step-240 (`44.13%`, 353/800) overall with a sharp split: **`base 57.0%` (+2.5 vs R3-S240), `long_context 40.0%` (+3.0 vs R3-S240, +5.0 vs R3-S360)**, while **`miss_func 43.5%` (-2.0), `miss_param 36.0%` (-3.5)** lagged (aligning with elevated training `extra_calls = 0.71` vs Run 3 `0.39-0.41`).
- Archived telemetry, per-step train summary (`rollouts_train_by_step.jsonl`), `stuck_task_specs.json`, and BFCL summary in `analysis/run5_targeted_4b/`.
