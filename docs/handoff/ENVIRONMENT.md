# Environment & Ops Knowledge Base

Shared operational notes across agents. **Never commit API keys or secrets here.**

## 1. Huawei Cloud CPU Server `a3` (`120.46.13.24`)
- **Repo path**: `/root/hejingyu/Rewind` (branch `rewind-phase-2-3`).
- **OS / Python**: Ubuntu 18.04 (glibc 2.27), `.venv` at `/root/hejingyu/Rewind/.venv` (Python 3.12.11), Harbor `0.23.0`.
- **Secrets / Env**: `/root/hejingyu/Rewind/.env` (`chmod 600`, gitignored). Load with `set -a && source /root/hejingyu/Rewind/.env && set +a`. Never print values.
- **Docker networking quirk (IMPORTANT)**:
  - `a3` currently has **no `docker0` default bridge** (14 other users' containers are running with `live-restore: false`, so do **NOT** restart `dockerd`).
  - Dedicated bridge `rewind-net` is created on `a3`. Always export `REWIND_DOCKER_NETWORK=rewind-net` and `DOCKER_CONFIG=/root/hejingyu/.docker`.
  - `SharedEpisodeRunner` uses `NetworkedDockerBackend` (`--network rewind-net`) AND starts a host-side `DockerTaskService` (`autoenvscaling/rewind/training/docker_task_service.py`) bound to `rewind-net`'s gateway IP, injecting `AES_APPTAINER_TASK_SERVICE=http://<gw>:<port>` so both `aes-validate` and `solver_model` inside Docker proposer containers execute real Harbor trials on the host without exposing `/var/run/docker.sock`.
  - `a3`'s `.venv` `harbor/environments/docker/docker-compose-{build,prebuilt}.yaml` are configured to reuse external `rewind-net` (prevents exhausting Docker's IPv4 subnet pool) and `build: network: host`.
  - `a3` offline Harbor `.venv` patches (to avoid `github.com`/`registry-1.docker.io` timeouts):
    - `harbor/analyze/check-task-template/task.toml`: `docker_image = "litecoder-base:latest"` (also tagged local `python:3.13-slim-bookworm` → `python:3.13-slim`).
    - `harbor/agents/installed/pi.py`: skips `nvm`/`npm` install when `command -v pi` succeeds; otherwise uploads host tarball `/root/hejingyu/cache/node-pi.tar.gz` (383 MB, extracted from `litecoder-base:latest` `/opt/node`) and symlinks `node`/`npm`/`npx`/`pi` into `/usr/local/bin/`. Also makes `. ~/.nvm/nvm.sh` optional.
    - Local TB 2.1 contamination dataset: `/root/hejingyu/datasets/tb21-instructions` (89 tasks; export `AES_VALIDATION_HELDOUT_DATASET=/root/hejingyu/datasets/tb21-instructions` and `LITELLM_LOCAL_MODEL_COST_MAP=True`).
  - `docker compose v2.29.7` is installed at `/root/hejingyu/.docker/cli-plugins/docker-compose`.
  - The 2026-12-15 TMax pilot did not find the shared Compose plugin at launch. It supplied Compose v2.29.7 under its run-specific `DOCKER_CONFIG` and used `rewind-net`; verify `docker compose version` under the selected config before starting new trials. The pilot's Harbor Docker backend rejected the TMax export's `no-network` setting; the three staged fixtures were converted to Docker-compatible `public` mode.
- **Prebuilt images on `a3`**:
  - `ghcr.io/msr-orchard/autoenvscaling-proposer:latest` (2.11 GB, built with `pi 0.80.6`, `harbor 0.23.0`, pinned `create-task` skill, `solver_model`).
  - `litecoder-base:latest` (`ubuntu:24.04` + `uv` + `/opt/openhands-venv` + `node v22.19.0` + `pi 0.80.6`).
  - `python:3.12-slim` (tagged from `public.ecr.aws/docker/library/python:3.12-slim`), `python:3.13-slim` (tagged from `python:3.13-slim-bookworm`), `ubuntu:24.04`, `rewind-py312-pi:latest`.
- **Model IDs on `a3` LiteLLM gateway (`http://a3.zjureal.com:18010/v1`)**:
  - `dashscope/qwen3-30b-a3b` returns HTTP 404 (stale alias). Use **`dashscope/qwen3.5-35b-a3b`** (verified HTTP 200 via wildcard route) for Solver, and **`DeepSeek-V4.1-Flash`** for Proposer.
  - Harbor Docker backend requires `SolverEndpoint.public_network = True` (`network_mode='allowlist'` is unsupported by Docker).
- **LiteCoder pilot artifacts on `a3`**:
  - Staged tasks: `/root/hejingyu/datasets/litecoder-staged-fast`
  - 22 validated tasks: `/root/hejingyu/runs/litecoder-validate-fast/validated.jsonl`
  - `k=0` scan (`dashscope/qwen3.5-35b-a3b`): `/root/hejingyu/runs/litecoder-k0-scan/k0_scan.jsonl` (12 hard `< 0.25` frozen in `holdout.json`, 10 shared parents `>= 0.25` in `prepared_tasks_10.jsonl`, 0 overlap).
- **Rust / `litellm` build note**:
  - Ubuntu 18.04 lacks prebuilt wheels for some `litellm>=1.92.0` deps; isolated Rust toolchain is installed at `/root/hejingyu/{.rustup,.cargo}` (built with Tsinghua crates mirror and `CARGO_PROFILE_RELEASE_LTO=off`).
- **GitHub connectivity**:
  - Direct TLS pulls from `github.com` on `a3` may fail; sync via local `git bundle` pushed over SSH or a proxy.

## 2. Huawei Cloud CPU Server `a2` (`120.46.85.130`)
- **Access**: Passwordless SSH configured via `~/.ssh/lab_ed25519` (`ssh a2` / `ssh a3` aliases in local `~/.ssh/config`).
- **Hardware / Usage (observed 2026-12-09)**: 88 threads (`load ~38`), 376 GB RAM (~130 GB available; ~62 running containers including OSWorld/CADWorld QEMU VMs and `wuhang-hweval`), `/` 183 GB free, 4 unmounted 744G SSDs (`sdf`, `sdg`, `sdi`, `sdj`). Organize files under `/root/hejingyu`; never disturb running services or other users' containers.

## 3. Local macOS Workspace (`/Users/spring/Desktop/compound/Rewind`)
- **Python**: `.venv` (Python 3.12.16 via `uv`). Run lint/tests with `.venv/bin/ruff check autoenvscaling/rewind tests/test_rewind*.py` and `.venv/bin/pytest -q`.
- **RSI checkout**: `/Users/spring/RSI/Rewind` can reuse the Python 3.12 environment above. Set `PYTHONPATH` to the RSI checkout and put the existing `.venv/bin` on `PATH` so test subprocesses also use Python 3.12 and its installed tools.
- **GitHub access**: On 2026-12-09, local port `65533` refused connections. Clash Verge's active HTTP mixed proxy at `127.0.0.1:7897` reached GitHub. Check the active port before reuse.
- **AppWorld CPU SDK**: Use a separate Python 3.12 environment (local path `~/.cache/rewind/appworld/sdk`). The [AppWorld runbook](../../cmd/rewind_appworld/README.md) pins the official SDK and its web/database dependencies for data 0.2.0. Materialize the SDK Git LFS bundles before building, then extract the train-only root separately. Keep this environment outside the Ascend veRL environment.
- **Local Docker smoke**: Colima's ARM64 Docker runtime ran the cached `python:3.11-slim` image and staged the bottleneck materials. The proposer image in `ghcr.io/msr-orchard` denied the manifest request. A direct API call with `dashscope/qwen3.5-35b-a3b` provided the candidate for the isolated Docker check.
- **Local Harbor Compose smoke (2026-12-10)**: The macOS Docker CLI had no Compose plugin. Colima's VM had Compose v5.1.4, which ran the Harbor smoke against shared host paths. Two jobs for the same Dockerfile completed four isolated trials with one build.
- **Rewind Viewer frontend**: Vite 6 CLI hangs on Node v26.8.2 when loading config files. Always build via `node viewer/scripts/build.mjs` (programmatic `build({ configFile: false, ... })`, ~1.8s).
- **Secrets**: `~/.config/rewind/litellm.env` and `/Users/spring/Desktop/compound/Rewind/.env` (both `chmod 600`, gitignored).

## 4. Lab GPU / NPU Notes
- **`npu-29` vLLM (`127.0.0.1:18529`, `Qwen/Qwen3.5-9B`)**: Returned `400 "auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser` unless vLLM is launched with auto tool choice enabled.
- **Run model jobs on the server**: Launch the request runner on the inference node and call its local vLLM endpoint. Store resumable results on the node and use short SSH connections to submit jobs and retrieve results. The `npu30971` PDDL calibration resumed on the node after a laptop SSH tunnel disconnected during long generations.

- **`vir-0001` (container, hostname `npu30971`, 8× 910B3)**: system CANN is 8.5.0 (`/usr/local/Ascend/cann -> cann-8.5.0`) and ships `ascend_all_cann_install.info`, not `ascend_toolkit_install.info`. Before importing `torch_npu`, set `LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver`, `source /usr/local/Ascend/cann/set_env.sh`, then `source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1`; without the nnal step `torch_npu` fails to load. `npu-smi` needs the same `LD_LIBRARY_PATH`.
  - `rift-verl091-cann85-py311` (transformers 4.57, vLLM 0.13) loads on NPU but cannot run Qwen3.5. `verl-v091-cann91-py312` (transformers 5.10, vLLM 0.23) knows Qwen3.5 and runs torch ops, but its vllm-ascend kernels need CANN 9.1, so Qwen3.5 rollout fails here. Use a CANN 9.1 host for Qwen3.5.
  - **CANN 8.5.0 + ACLGraph isolated env (`/data/zju-48/hejingyu/envs/verl-cann85-py312`, 2026-12-16)**: Cloned from `verl-v091-cann91-py312` (original untouched) with `vllm-ascend` rebuilt against CANN 8.5.0 (`/data/zju-48/hejingyu/src/vllm-ascend-cann85`, 495 AscendC ops + `vllm_ascend_C`, synced `acl_rt.h`, `pddl==0.4.4`). Runs `enforce_eager=False` (`CUDAGraphMode.FULL_AND_PIECEWISE`, 35 decode ACLGraphs in 24s / 0.47 GiB), giving **3.7×** decode speedup on Qwen3-8B (`conc=8/card`: `~127 → 471.4 tok/s`, `conc=1`: `64.4 tok/s`). For veRL FSDP2 on `npu30971`, always pass `actor_rollout_ref.rollout.gpu_memory_utilization=0.45`, `free_cache_engine=False`, `+enable_sleep_mode=False`, `entropy_from_logits_with_chunking=True`, keep CANN's `PYTHONPATH` (`PYTHONPATH=".:${PYTHONPATH:-}"` so `acl` imports), omit `--served-model` (veRL's `vLLMHttpServer` serves under the local model path), and kill orphaned `VLLM::Worker` on cleanup.
  - **BFCL eval isolated env on `npu30971`**: `/data/zju-48/hejingyu/envs/bfcl-py312` (`bfcl-eval 2026.3.23`, `tree_sitter==0.21.3`, BFCL data dir `/data/zju-48/hejingyu/envs/bfcl-py312/lib/python3.12/site-packages/bfcl_eval/data`). For local Qwen3-4B vLLM checkpoints, serve with `--served-model-name <hf_dir>` and call `autoenvscaling.rewind_toolcall.evaluate run --model Qwen/Qwen3-8B-FC --generate-arg=--local-model-path --generate-arg=<hf_dir>`.
  - **EnvFactory toolcall pool on `npu30971`**: `/data/zju-48/hejingyu/data/toolcall/{pool_final.jsonl,tools}` (232 tasks, exact SHA256 match to `cmd/rewind_toolcall/pool_v1.jsonl`, 0 overlaps with BFCL v4 holdout).
  - **Lab LiteLLM gateway (`http://10.130.138.46:8010/v1`)**: `dashscope/deepseek-v4.1-flash` returned `403 Forbidden` / `429 Too Many Requests` on 2026-12-17 (`dashscope` currently unavailable on the gateway); switch to a non-dashscope proposer model before running synthesis arms.
  - `/dev/shm` is 64 MB, so Ray spills to `/tmp/ray` and anything that falls back to shared memory will fail. Root overlay has ~56 GB free; keep checkpoints under the shared home.
  - Remote shells are zsh, and Windows PowerShell mangles inner double quotes in `ssh host '...'`; copy a script over and run it with `bash`.

## 5. Training & Inference Architecture Notes
- **Miles bridge rollout data** stores conversation turns. Miles re-tokenizes them and computes behavior log probabilities on the current actor, so training reuses calibration trajectories only when the policy version matches.
- **B1 proposer pilot concurrency** uses `--concurrency` for proposer chains and host validation/calibration trials.
- **AppWorld on a3 (2026-12-16)**: SDK env at `/root/hejingyu/appworld` (standalone CPython 3.12 in `py312/`, venv `sdk/`, SDK source `upstream/`, repo copy `repo/`, official train root `official-train/`, scan output `train-d1/`). a3 has Python 3.6 only, no uv, no GitHub (use a PC with a proxy and `scp`; LFS files come from `media.githubusercontent.com`), PyPI and S3 work but slowly (~80 kB/s). The local `python:3.12-slim` Docker images there are really Python 2.7 and `docker0` is missing, so do not use Docker. pip picks a libcst that needs a compiler, so install a prebuilt wheel first (`libcst==1.7.0`) with `-c cmd/rewind_appworld/requirements.txt`. Nested quotes in `ssh '...'` from PowerShell break; write a script, `scp` it, run with `nohup bash x.sh`. `appworld install` also wrote under `/root/.cache/appworld`. Host key accepted on 2026-12-16 with `StrictHostKeyChecking=accept-new`.

- **REWIND tool-call checks on a3 (2026-12-16)**: run tests and rehearsals there, not on the Windows PC (it reboots under load, bugcheck 0x124). Dir `/root/hejingyu/rewind-toolcall-check` (`venv/` on `appworld/py312`, `repo/`, `work/` with tools, rows and pool). Full `pip install -e repo` fails there: `harbor` needs `litellm>=1.92`, which the Huawei mirror lacks and whose newest release compiles Rust; install the other dependencies with `--only-binary=:all:` and `pip install --no-deps -e repo`. Tests that import `harbor` cannot run.
- **EnvFactory tools depend on the time zone**: rows were produced in UTC+8; `ToolLibrary` pins `TZ=CST-8` (Linux only). Linux keeps 232 pool rows; Windows would drop two of them (807, 1103).
