#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
while ! grep -q COMPLETE logs/baseline.log;do
    if grep -q Traceback logs/{base,tuned}.log;then exit 1;fi
    sleep 10
done
CUDA_VISIBLE_DEVICES=2 MUJOCO_EGL_DEVICE_ID=2 "$PY" -u src/pnp_eval.py tuned >logs/pick_tuned.log 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES=3 MUJOCO_EGL_DEVICE_ID=3 "$PY" -u src/pnp_eval.py base >logs/pick_base.log 2>&1 &
b=$!
wait "$a"
wait "$b"
echo COMPLETE
