# REWIND × PDDL data preparation

Use Python 3.12 and install the `pddl` extra. The `pddl-validation` extra adds
the independent plan validator for the P0 acceptance test.

```bash
uv pip install -e '.[pddl,pddl-validation,dev]'
git clone https://github.com/ipc2023-learning/benchmarks.git /path/to/ipc2023
git -C /path/to/ipc2023 checkout 19d6a8ad4b354328154a2cc1f1a95f7c09fa9db6
python -m autoenvscaling.rewind_pddl.evaluate prepare-holdout \
  --ipc /path/to/ipc2023 --out data/pddl
python -m autoenvscaling.rewind_pddl.data.ipc \
  --ipc /path/to/ipc2023 --out data/pddl --seed 0 --train-count 100 --scan-count 100
```

The holdout preparation command copies official test files unchanged and
records their hashes and object counts. The generation command compares its
own task hashes against that metadata. It uses the pinned official easy and
medium parameter schedules with new seeds. Treat `data/pddl` as a generated
dataset and keep it outside version control.

Install Fast Downward and point `FAST_DOWNWARD` at its executable driver. The
default production limit is 2048 MiB per planner call plus a wall-clock
timeout. Run the acceptance test on the frozen IPC clone:

```bash
REWIND_IPC2023=/path/to/ipc2023 FAST_DOWNWARD=/path/to/fast-downward.py \
  pytest -q -s tests/rewind_pddl/test_ipc_oracle.py
```

The test shuffles official training problems with seed 0 and checks the first
50 plans found in each core domain with both the executor and
unified-planning. If validating on macOS, set `REWIND_IPC_TEST_MEMORY_MB=0` to
skip the driver's unsupported memory cap. Production runs should use Linux
for the cap.

## Scan, training and evaluation

The scan and shared base config use AutoPlanBench's `RawPDDLEnvironment` for
action execution and goal checks, with 9192 output tokens per request. The
REWIND Solver supplies its existing prompts, starting states, and action budgets.
Install Tarski and put the pinned AutoPlanBench source checkout on `PYTHONPATH`.
Build VAL and set `VAL` to its binary directory. AutoPlanBench invokes `validate`
in lowercase and expects paths without shell spaces.

```bash
uv pip install 'tarski==0.7.0'
git clone --filter=blob:none --sparse https://github.com/minecraft-saar/autoplanbench.git /path/to/autoplanbench
git -C /path/to/autoplanbench checkout c7cbbb26bde0be4ab200a2bbeb0d33e4c60f39ec
git -C /path/to/autoplanbench sparse-checkout set llm_planning/raw_pddl_input utils
export PYTHONPATH="/path/to/autoplanbench${PYTHONPATH:+:$PYTHONPATH}"
git clone https://github.com/KCL-Planning/VAL.git /path/to/val
git -C /path/to/val checkout 3c7a1f330bdab0ba28a4762bb45c3f06c27fb6d4
cmake -S /path/to/val -B /path/to/val/build -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build /path/to/val/build --target Validate --parallel
export VAL=/path/to/val/build/bin
if [ ! -x "$VAL/validate" ]; then ln -s Validate "$VAL/validate"; fi
```

To reproduce a run with the original executor, set `episode.executor = "native"`
in its base or pass `--executor native` to the scan. Specify the original token
limit with `episode.max_tokens_per_turn` or `--max-tokens-per-turn`.

The scan uses a frozen Solver endpoint. Use a separate output directory for each
prompt variant. The PDDL training loop uses the existing veRL worker and its
bridge directory. Set the positive GPU-hour budget and the LiteLLM proposer
model in a copy of the shared base config for all conditions.

```bash
python -m autoenvscaling.rewind_pddl.scan \
  --endpoint "$VLLM_URL" --model "$MODEL" --out runs/pddl-scan
python -m autoenvscaling.rewind_pddl.rewind.loop \
  --base "$PDDL_BASE" --config cmd/rewind_pddl/rewind.toml \
  --bridge-dir "$BRIDGE_DIR" --gpus "$GPUS" --out runs/pddl-rewind
python -m autoenvscaling.rewind_pddl.evaluate run \
  --endpoint "$CHECKPOINT_URL" --model "$MODEL" --checkpoint "$CHECKPOINT" \
  --base "$PDDL_BASE" --out runs/pddl-eval
python -m autoenvscaling.rewind_pddl.evaluate compare \
  --left runs/pddl-rewind-eval/scores.jsonl --right runs/pddl-b1-eval/scores.jsonl
```

Use an OpenAI-compatible base URL ending in `/v1`. Supply the proposer base URL
with `--proposer-endpoint` or `AES_PROPOSER_BASE_URL`. The condition configs are
`b1.toml`, `rewind.toml` and `bottleneck.toml`. Each condition needs its own
output and bridge directories.
