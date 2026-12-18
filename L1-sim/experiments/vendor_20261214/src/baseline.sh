#!/bin/bash
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
CUDA_VISIBLE_DEVICES=2 MUJOCO_EGL_DEVICE_ID=2 "$PY" -u src/rollouts.py tuned >logs/tuned.log 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES=3 MUJOCO_EGL_DEVICE_ID=3 "$PY" -u src/rollouts.py base >logs/base.log 2>&1 &
b=$!
wait "$a"
wait "$b"
echo COMPLETE
