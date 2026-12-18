#!/bin/bash
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
function run_job {
    local device="$1" logname="$2"
    shift 2
    echo "$(date) running $logname on $device"
    CUDA_VISIBLE_DEVICES="$device" MUJOCO_EGL_DEVICE_ID="$device" "$PY" -u "src/$@" >logs/"$logname".log 2>&1
    echo "$(date) done $logname"
}
function run_pair {
    local group=$1
    "$group" 2 0 &
    local a=$!
    "$group" 3 1 &
    local b=$!
    wait "$a"
    wait "$b"
}
function prefix_job { run_job "$1" prefix_"$2" finetune.py prefix --rank "$2" --workers 2; }
function fit_job {
    local models="button lever lift"
    if test "$1" -eq 3; then models="drawer push multi"; fi
    for t in $models;do run_job "$1" train_"$t" finetune.py fit --name "$t";done
}
function eval_job {
    run_job "$1" eval_multi_"$2" rollouts.py multi --rank "$2" --workers 2
    local models="button lever lift"
    if test "$1" -eq 3; then models="drawer push";fi
    for t in $models;do run_job "$1" eval_"$t" rollouts.py "$t";done
    if test "$1" -eq 3;then run_job 3 pick_multi pnp_eval.py multi;fi
}
while ! grep -q READY logs/capture.log;do
    if grep -q Traceback logs/capture.log;then exit 1;fi
    sleep 3
done
test -s index.json && test -s audit/summary.json || exit 1
if test "${1:-prefix}" = prefix;then run_pair prefix_job;fi
if test "${1:-prefix}" != eval; then run_pair fit_job;fi
"$PY" -u src/finetune.py verify >logs/verify_fits.log 2>&1
run_pair eval_job
grep -q COMPLETE logs/baseline.log
"$PY" -u src/comparison.py --baseline results --current results --out comparison >logs/comparison.log 2>&1
"$PY" -u src/breakdown.py --data comparison/comparison.json --out breakdown >logs/breakdown.log 2>&1
echo COMPLETE
