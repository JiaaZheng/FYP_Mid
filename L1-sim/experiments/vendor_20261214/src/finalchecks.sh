#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
for job in control extra physics; do
    for try in $(seq 1 600);do
        if grep -q COMPLETE logs/$job.log;then break;fi
        if grep -q Traceback logs/$job.log;then exit 1;fi
        sleep 10
    done
    grep -q COMPLETE logs/$job.log
done
"$PY" -u src/paired_checks.py .
"$PY" -u src/complete.py
tar -czf review.tgz audit index.json identity.json feasibility comparison breakdown crosscheck.json fits/*/config.json fits/*/loss.jsonl pick/*/*.json logs/*.log reset_test/baseline.json
echo COMPLETE
