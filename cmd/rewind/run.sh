#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  week1)
    shift
    exec "${PYTHON:-python3}" -m autoenvscaling.rewind.calibration.full_sweep "$@"
    ;;
  train)
    shift
    exec "${PYTHON:-python3}" -m autoenvscaling.rewind.training.train "$@"
    ;;
  sft)
    shift
    exec "${PYTHON:-python3}" -m autoenvscaling.training.miles run --preset cold-start "$@"
    ;;
  *)
    printf 'Usage: bash cmd/rewind/run.sh {week1|train|sft} [options]\n' >&2
    exit 2
    ;;
esac
