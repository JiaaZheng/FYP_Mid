#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=2 MUJOCO_EGL_DEVICE_ID=2
function wait_for {
    for trial in $(seq 1 720);do
        if grep -q "$1" "$2" 2>/dev/null;then return 0;fi
        if grep -q Traceback logs/control.log;then return 1;fi
        sleep 10
    done
    return 1
}
wait_for "done eval_multi_0" logs/control.log
"$PY" -u src/renderer.py src results/raw media --reel-only
for task in button drawer lever push lift;do
    wait_for "done eval_$task" logs/control.log
    "$PY" -u src/renderer.py src results/raw media --tasks "$task"
done
wait_for "done pick_multi" logs/control.log
wait_for COMPLETE logs/extra.log
"$PY" -u src/retention_demo.py
echo COMPLETE
