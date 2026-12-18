#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${L1_ROOT:?Set L1_ROOT to the L1-sim directory}"
export MUJOCO_GL=egl HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
py=$L1_ROOT/pi05_runtime/.venv/bin/python
run_matched(){
    export CUDA_VISIBLE_DEVICES="$1" MUJOCO_EGL_DEVICE_ID="$1"
    "$py" -u suite/run_transfer.py --variant "$2" --output matched > "$2-extended.log" 2>&1
}
run_matched 2 tuned &
tuned_pid=$!
run_matched 3 base &
base_pid=$!
wait "$tuned_pid"
echo tuned_done
CUDA_VISIBLE_DEVICES=2 MUJOCO_EGL_DEVICE_ID=2 "$py" -u suite/other_prompt.py --output swapped --variant tuned > swapped.log 2>&1 &
control_pid=$!
wait "$base_pid"
echo base_done
CUDA_VISIBLE_DEVICES=3 MUJOCO_EGL_DEVICE_ID=3 "$py" -u suite/light_pairs.py light > light.log 2>&1 &
light_pid=$!
wait "$control_pid"
echo swapped_done
wait "$light_pid"
echo light_done
