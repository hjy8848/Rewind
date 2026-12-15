#!/usr/bin/env bash
set -euo pipefail

steps="${REWIND_STEPS:-1}"
if [[ ! "$steps" =~ ^[0-9]+$ ]] || (( steps < 1 || steps > 200 )); then
    echo 'REWIND_STEPS must be between 1 and 200' >&2
    exit 2
fi

exec python -m autoenvscaling.training.verl \
    --bridge-dir "${REWIND_BRIDGE_DIR:?}" \
    --model "${REWIND_MODEL_PATH:?}" \
    --out "${REWIND_CHECKPOINT_DIR:?}" \
    --steps "$steps" --devices 8 --device npu --rollout vllm --rollout-tp 1 \
    --router-port "${REWIND_ROUTER_PORT:?}" --save-freq 20 \
    --max-tokens "${REWIND_CONTEXT_TOKENS:?}" \
    --set actor_rollout_ref.model.use_remove_padding=True \
    --set actor_rollout_ref.actor.use_dynamic_bsz=True \
    --set actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    --set "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${REWIND_ACTOR_TOKENS:?}" \
    --set "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${REWIND_LOG_PROB_TOKENS:?}" \
    --set actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
    --set actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=True \
    --set actor_rollout_ref.rollout.free_cache_engine=False \
    --set +actor_rollout_ref.rollout.enable_sleep_mode=False \
    --set "actor_rollout_ref.rollout.gpu_memory_utilization=${REWIND_ROLLOUT_MEMORY_FRACTION:?}" \
    --set +actor_rollout_ref.rollout.engine_kwargs.vllm.enable_auto_tool_choice=true \
    --set "+actor_rollout_ref.rollout.engine_kwargs.vllm.tool_call_parser=${REWIND_TOOL_PARSER:?}" \
    --set +actor_rollout_ref.rollout.engine_kwargs.vllm.reasoning_parser=qwen3 \
    "$@"
