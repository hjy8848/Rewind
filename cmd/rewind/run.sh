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
    exec "${PYTHON:-python3}" -m autoenvscaling.rewind.training.sft "$@"
    ;;
  freeze-holdout|prepare)
    exec "${PYTHON:-python3}" -m autoenvscaling.rewind.training.prepare "$@"
    ;;
  viewer)
    shift
    exec "${PYTHON:-python3}" -m autoenvscaling.rewind.viewer "$@"
    ;;
  *)
    printf 'Usage: bash cmd/rewind/run.sh {week1|freeze-holdout|prepare|train|sft|viewer} [options]\n' >&2
    exit 2
    ;;
esac
