#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MUJOCO_GL=egl
function series {
    local g=$1
    shift
    for k in "$@";do
        until grep -q "done train_$k$" logs/control.log;do
            if grep -q Traceback logs/control.log;then exit 1;fi
            sleep 10
        done
        sleep 15
        local free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits)
        if test "$free" -lt 17500;then echo "Wait for scheduled eval stage for $k";continue;fi
        echo "$(date) start $k"
        CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g "$PY" -u src/rollouts.py "$k" >logs/early_"$k".log 2>&1
        echo "$(date) finished $k"
    done
}
series 2 button lever &
a=$!
series 3 drawer push &
b=$!
wait "$a"
wait "$b"
echo COMPLETE
