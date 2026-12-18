#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export SIX_ROOT="$PWD" L1_ROOT="${L1_ROOT:?Set L1_ROOT to the L1-sim directory}" L1_STRIDE=8 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=3 CUDA_VISIBLE_DEVICES=3
for iteration in {1..105}; do
    if grep -Eq 'Traceback|CalledProcessError' logs/main.log || [ -f fits/multi/config.json ]; then exit 0; fi
    if grep -q 'Finished train_push' logs/main.log && [ -f fits/push/config.json ]; then
        date
        "$L1_ROOT/pi05_runtime/.venv/bin/python" -u src/advance.py
        date
        exit
    fi
    sleep 10
done
