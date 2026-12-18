set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MUJOCO_GL=egl
for gpu in 2 3;do
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    test "$free" -gt 19000 || exit 1
done
CUDA_VISIBLE_DEVICES=2 MUJOCO_EGL_DEVICE_ID=2 "$PY" -u src/rollouts.py lift >logs/early_lift.log 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES=3 MUJOCO_EGL_DEVICE_ID=3 "$PY" -u src/pnp_eval.py multi >logs/early_pick_multi.log 2>&1 &
b=$!
wait "$a"
wait "$b"
echo COMPLETE
