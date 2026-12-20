#!/usr/bin/env bash
set -eo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
ENV=/data/zju-48/hejingyu/envs/verl-cann85-py312
export PATH="$ENV/bin:$PATH"
export PYTHONPATH="/data/zju-48/hejingyu/Rewind:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

set -a
source /home/hejingyu/Rewind/.env
set +a

cd /data/zju-48/hejingyu/Rewind
exec "$ENV/bin/python" -m autoenvscaling.rewind_toolcall.train \
  --arm ours \
  --config /data/zju-48/hejingyu/runs/toolcall-ours-v3-dualreward-1523/base.toml \
  --tools /data/zju-48/hejingyu/data/toolcall/tools \
  --pool /data/zju-48/hejingyu/data/toolcall/pool_min2.jsonl \
  --holdout /data/zju-48/hejingyu/envs/bfcl-py312/lib/python3.12/site-packages/bfcl_eval/data \
  --out /data/zju-48/hejingyu/runs/toolcall-ours-v3-dualreward-1523/out \
  --bridge-dir /data/zju-48/hejingyu/runs/toolcall-ours-v3-dualreward-1523/bridge \
  --proposer-endpoint http://10.130.138.46:8010/v1 \
  --gpus 8 \
  --steps 360
