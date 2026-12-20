#!/usr/bin/env bash
set -eo pipefail
RUN=/data/zju-48/hejingyu/runs/toolcall-ours-v3-dualreward-1523
ENV=/data/zju-48/hejingyu/envs/verl-cann85-py312

WORKER_PID=""
CTRL_PID=""
cleanup() {
  echo "[$(date -u)] Cleaning up worker ($WORKER_PID) and controller ($CTRL_PID)..."
  [ -n "$CTRL_PID" ] && kill -TERM "$CTRL_PID" 2>/dev/null || true
  [ -n "$WORKER_PID" ] && kill -TERM -- "-$WORKER_PID" 2>/dev/null || true
  sleep 4
  [ -n "$WORKER_PID" ] && kill -KILL -- "-$WORKER_PID" 2>/dev/null || true
  "$ENV/bin/ray" stop --force 2>/dev/null || true
  pkill -9 -u "$USER" -f "VLLM::Worker" 2>/dev/null || true
  echo "[$(date -u)] Cleanup complete."
}
trap cleanup EXIT

setsid "$RUN/run_verl_worker.sh" > "$RUN/verl_worker.log" 2>&1 &
WORKER_PID=$!
echo "[$(date -u)] Started 8-NPU veRL worker PID=$WORKER_PID"

for i in $(seq 1 360); do
  if ! kill -0 "$WORKER_PID" 2>/dev/null; then
    echo "[$(date -u)] ERROR: veRL worker exited before ready_000240.json!"
    tail -n 50 "$RUN/verl_worker.log"
    exit 1
  fi
  if [ -f "$RUN/bridge/ready_000240.json" ]; then
    echo "[$(date -u)] veRL worker READY after $((i*2))s: $(cat "$RUN/bridge/ready_000240.json")"
    break
  fi
  sleep 2
done

if [ ! -f "$RUN/bridge/ready_000240.json" ]; then
  echo "[$(date -u)] ERROR: Timeout waiting for ready_000240.json"
  exit 1
fi

"$RUN/run_toolcall_ctrl.sh" > "$RUN/ctrl.log" 2>&1 &
CTRL_PID=$!
echo "[$(date -u)] Started toolcall controller PID=$CTRL_PID"

wait "$CTRL_PID"
CTRL_RC=$?
echo "[$(date -u)] Controller exited with rc=$CTRL_RC"
exit "$CTRL_RC"
