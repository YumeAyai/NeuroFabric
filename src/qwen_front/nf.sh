#!/usr/bin/env bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
export PYTHONPATH="$root/work/hfdeps:$root/work/torchdeps:$root/outputs${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_HOME="$root/work/hfcache"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}" OPENBLAS_NUM_THREADS=1
case "${1:-}" in
  --test-stale) exec python3 -B "$here/check_stale.py" ;;
  --bench-gl) exec python3 -B "$here/bench_gl.py" ;;
  --verify-gl) exec python3 -B "$here/verify_front.py" --gl ;;
  --verify) exec python3 -B "$here/verify_front.py" ;;
  --test) exec python3 -B "$here/check_front.py" ;;
  *) exec python3 -B "$here/demo.py" "$@" ;;
esac
