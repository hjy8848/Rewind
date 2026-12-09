# Rewind on Ascend with veRL

`bottleneck.toml` selects veRL. Other existing configs still default to Miles. Use
`--trainer-backend verl` to select veRL for a matched control run.

Run the Rewind controller in its Python 3.12 environment. Run the worker from
the same source checkout using `PYTHONPATH` and the veRL 0.9.1 Ascend environment.
They can run on different hosts if both see the same bridge directory and
Harbor can reach the worker's rollout URL. Start with a fresh bridge and
checkpoint directory.

## Rewind controller

```bash
python -m autoenvscaling.rewind.training.train \
  --config cmd/rewind/bottleneck.toml \
  --base "$REWIND_BASE_CONFIG" \
  --prepared-tasks "$PREPARED_TASKS" --holdout "$HOLDOUT" \
  --solver-prompt "$SOLVER_PROMPT" --solver-tools "$SOLVER_TOOLS" \
  --proposer-prompt "$PROPOSER_PROMPT" \
  --out "$REWIND_OUT" --bridge-dir "$BRIDGE_DIR" --steps 1
```

Supply a base config with the selected sandbox backend, proposer model, allocated
device count and budget. If Harbor reaches the worker through a tunnel, pass its
OpenAI-compatible URL ending in `/v1` as `--public-base-url`.

## veRL worker

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /home/shenyl/miniconda_arm/bin/activate verl-sgl-npu
export PYTHONPATH="$REWIND_SRC${PYTHONPATH:+:$PYTHONPATH}"
python -m autoenvscaling.training.verl \
  --bridge-dir "$BRIDGE_DIR" --model "$QWEN_MODEL_PATH" \
  --out "$VERL_CHECKPOINT_DIR" --devices "$ALLOCATED_NPUS" --steps 1 \
  --rollout sglang \
  --set +actor_rollout_ref.rollout.engine_kwargs.sglang.tool_call_parser=qwen3_coder \
  --set +actor_rollout_ref.rollout.engine_kwargs.sglang.reasoning_parser=qwen3
```

Use the same step limit for both processes. The worker currently targets
single-node FSDP2 and Qwen text chat. It re-tokenizes scored conversations with
the model's ChatML template and masks user and tool output. By default it uses
one tensor-parallel rollout replica across the allocated devices. The worker
uses Rewind's saved group-centered advantages and binary-TV DPPO with TV
threshold 0.1. It writes the update receipt after the optimizer runs, a
checkpoint is saved, and the new weights are published. Saving every update
makes confirmed updates recoverable, and adds checkpoint I/O.
