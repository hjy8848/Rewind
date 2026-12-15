# TMax Terminal restart

The existing `aes tmax` command converts the published archive to Harbor fixtures. The archive supplies initial setup and final-state tests. The generated `solution/solve.sh` is a no-op and must be replaced with a task solution before it can enter REWIND.

## Seed preparation

1. Pin the dataset revision and hash the archive. Run `python -m autoenvscaling.rewind.training.tmax_inventory --zip "$TMAX_ZIP" --out "$RUN/inventory.jsonl"`. Use declared complexity, fixture sizes and build/service/accelerator signals to select a timing sample. These columns are inspection aids. The measured build and trial times determine the final cutoff.
2. Convert only the selected IDs using `aes tmax --zip "$TMAX_ZIP" --select "$SELECTION" --out "$RUN/tasks"`. Author a `solution/solve.sh` with explicit `# STEP N: title` boundaries. Keep the original instruction and final tests. For the short-task pilot, dependencies can be moved to the offline prebuilt image and the original task-specific setup kept in each Dockerfile. Record the change and the image ID.
3. Validate on the Docker host with `python -m autoenvscaling.rewind.training.tmax_validate --tasks "$RUN"/tasks/task_* --out "$RUN/validation" --slots "$ALLOCATED_TRIAL_SLOTS"`. It runs the shared reference, empty, stability and prefix/suffix checks and writes per-task wall time and validated starts. With a separately frozen `--holdout` file it also writes a holdout-bound `prepared.jsonl` for the training controller.

## Smoke run

Use `--base cmd/rewind/tmax_terminal.toml` and the existing B1, REWIND or Bottleneck condition file with `autoenvscaling.rewind.training.train`. Keep the same validated task list, solver prompt/tools and holdout across conditions. Supply the run-specific proposer model, approved GPU-hour budget and endpoint routing in the run configuration. Match the step count on both sides. `tmax_worker.sh` defaults to one update and supports up to 200. See [veRL wiring](VERL.md) for controller arguments and the cross-host bridge.

The controller starts seeds and validated generated tasks at `k=0`. Their first scored training group determines difficulty for all conditions and can also be used in the update. B1 retires out-of-band tasks. REWIND moves hard tasks to a later Oracle-validated start and tries one group at that start on the next draw. The first successful group hands control to the staircase. Four unsuccessful search groups or failure at the last legal start retire the task. Uncalibrated tasks and those still finding a start wait for training draws before pool review.

The TMax profile requires eight effective groups and retains distinct usable groups across collection retries at the same policy. With a fixed proposer, authoring and validation run in the background. REWIND verifies generated Oracle prefixes and suffixes at that stage. Solver difficulty for generated tasks is measured in the training sampler. The training journal records each calibration transition, and generated-task audit rows link the first measured difficulty to the proposer episode.

Set the worker context and per-device microbatch token caps from the real token histogram. Include compiled entropy, vLLM memory fraction and rollout tool-parser settings in the run record. Compare cold and warm Docker trial latency, empty/scored trial rates, thinking and final response tokens, usable groups, log-probability time, actor time, checkpoint time and total step time before choosing the final workload limits.

## Docker preparation pilot

The pinned TMax archive revision `e3ded940596cc611c9815684ba51a7e8ee0cffc9` contains 14,601 tasks. Its metadata labels 3,650 as short. A provisional inspection list contains 978 short file operations, data processing and data querying tasks without the profiled build, service or accelerator signals. This is a candidate inventory before Docker timing and Oracle verification.

The staging directory on `a3` is `/root/hejingyu/datasets/tmax-terminal-restart`. `inventory.jsonl` contains the archive inventory and `cpu_candidate_inventory.jsonl` contains the shortlist. Verify `tasks.zip` against the pinned digest with `sha256sum -c tasks.sha256` in that directory before converting more tasks.

On `a3`, `/root/hejingyu/datasets/tmax-terminal-restart/pilot-S1QbJt` contains the three converted examples, their authored three-step Oracles, the offline image recipe and the Harbor logs. Two tasks passed full validation with legal starts 0, 1 and 2. Their shared validation took 120 and 139 seconds with up to four trial slots across the pilot. The third task's reference did not pass its original tests. The isolated pilot uses Compose v2.29.7 below its own `DOCKER_CONFIG` and attaches to the existing `rewind-net`. It did not use the NPU training service.
