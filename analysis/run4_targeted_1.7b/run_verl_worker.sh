#!/usr/bin/env bash
set -eo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
ENV=/data/zju-48/hejingyu/envs/verl-cann85-py312
export PATH="$ENV/bin:$PATH"
export PYTHONPATH="/data/zju-48/hejingyu/Rewind:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_IF_IP=127.0.0.1
export VLLM_USE_V1=1
export PYTHONUNBUFFERED=1
export RAY_DEDUP_LOGS=0
export RAY_TMPDIR=/tmp/ray_toolcall_v4_17b
mkdir -p "$RAY_TMPDIR"

cd /data/zju-48/hejingyu/Rewind
exec "$ENV/bin/python" -m autoenvscaling.training.verl \
  --bridge-dir /data/zju-48/hejingyu/runs/toolcall-targeted-v4-qwen3-1.7b/bridge \
  --model /home/shenyl/hf/model/Qwen/Qwen3-1.7B \
  --out /data/zju-48/hejingyu/runs/toolcall-targeted-v4-qwen3-1.7b/ckpt \
  --steps 360 \
  --devices 8 \
  --device npu \
  --rollout vllm \
  --rollout-tp 1 \
  --router-host 127.0.0.1 \
  --router-port 18692 \
  --max-tokens 16384 \
  --save-freq 40 \
  --lr 1e-6 \
  --set actor_rollout_ref.rollout.enforce_eager=False \
  --set actor_rollout_ref.actor.use_kl_loss=True \
  --set actor_rollout_ref.actor.kl_loss_coef=0.001 \
  --set actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  --set actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
  --set actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=True \
  --set actor_rollout_ref.actor.fsdp_config.entropy_from_logits_chunk_size=512 \
  --set actor_rollout_ref.model.use_remove_padding=True \
  --set actor_rollout_ref.actor.use_dynamic_bsz=True \
  --set actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
  --set actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  --set actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384 \
  --set actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  --set actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384 \
  --set actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  --set actor_rollout_ref.rollout.free_cache_engine=False \
  --set +actor_rollout_ref.rollout.enable_sleep_mode=False \
  --set actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  --set actor_rollout_ref.rollout.prompt_length=12288 \
  --set actor_rollout_ref.rollout.response_length=4096 \
  --set trainer.max_actor_ckpt_to_keep=10
