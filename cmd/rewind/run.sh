#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  week1)
    shift
    exec "${PYTHON:-python3}" -m autoenvscaling.rewind.calibration.full_sweep "$@"
    ;;
  *)
    printf 'Usage: bash cmd/rewind/run.sh week1 [--tasks PATH ...] [--max-tasks 3]\n' >&2
    exit 2
    ;;
esac
