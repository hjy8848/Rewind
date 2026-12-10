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
  --trainer-backend verl --trial-slots 24 \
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
  --rollout vllm --rollout-tp 1 --router-port "$REWIND_ROUTER_PORT" \
  --set +actor_rollout_ref.rollout.engine_kwargs.vllm.enable_auto_tool_choice=true \
  --set "+actor_rollout_ref.rollout.engine_kwargs.vllm.tool_call_parser=$VLLM_TOOL_PARSER"
```

Use the same step limit for both processes. The worker currently targets
single-node FSDP2 and Qwen text chat. It re-tokenizes scored conversations with
the model's ChatML template and masks user and tool output. The worker uses
Rewind's saved group-centered advantages and binary-TV DPPO with TV
threshold 0.1. It writes the update receipt after the optimizer runs, a
checkpoint is saved, and the new weights are published. Saving every update
makes confirmed updates recoverable, and adds checkpoint I/O.

For the 8-device vLLM run, use `--devices 8 --rollout vllm --rollout-tp 1` and
the selected Qwen model's vLLM tool-call parser settings. The worker publishes
one URL for all eight replicas. Set `--router-port` to a fixed port if using a
tunnel from a3, then pass the tunnel's `/v1` URL to the controller as
`--public-base-url`. Keep the worker's loopback bind when using a tunnel. The
previous single-replica SGLang setup uses `--rollout sglang` and
`--rollout-tp "$ALLOCATED_NPUS"` with SGLang's parser settings.

Use `--trainer-backend verl` for all three arms on Ascend. For a3, set
`sandbox.backend = "docker"`, `sandbox.harbor_env = "docker"` and
`concurrency.trials = 24` in the shared base config under the corresponding
TOML sections, or use `--trial-slots 24` as shown above. Use 32 only if that
many Harbor slots are allocated. The limit
applies to solver, Oracle, and proposer child trials. Authoring
containers have a separate chain limit. Simple Dockerfile tasks reuse their
built image within a worker and still get a fresh container per trial.

B1, REWIND and Bottleneck use the same execution, Oracle stability, and
contamination checks before solver calibration. Bottleneck exercises also run
the parent-segment copy check. The pre-training held-out set stays frozen.

Set `--out` for the worker to an appropriately sized fast checkpoint volume.
The optional `--token-budget` limits aggregate tokens per update. Without it,
the individual `--max-tokens` context limit still applies. The worker logs the
received row count and the times for log-probabilities, actor update,
checkpointing and weight publication. Verify this output for a full solver
batch before the main run.

For holdout evaluation, set `EvalSettings.n_concurrent` to the allocated trial
limit and use separate job directories for each checkpoint. To finish a
partially completed evaluation, serve that same checkpoint and run
`harbor job resume --job-path "$EVAL_JOB"`. Harbor keeps completed trials from
the original job. Pass its directory as a `completed_jobs` entry when reporting.
