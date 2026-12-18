#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export SIX_ROOT="$PWD" L1_ROOT="${L1_ROOT:?Set L1_ROOT to the L1-sim directory}" L1_STRIDE=8 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
PY="$L1_ROOT/pi05_runtime/.venv/bin/python"
baseline="$L1_ROOT/experiments/transfer_20261213"
for attempt in {1..180}
do
    if [ -s logs/index.json ] && [ -s index.json ]; then
        break
    fi
    sleep 5
done
test -s logs/index.json
test -s index.json
test -s inference_sanity.json
sleep 1
"$PY" -u src/dispatch.py --start prefix --through multi --gpus 2 3 --baseline "$baseline"
"$PY" -u src/dispatch.py --start primary --through pick --gpus 2 3 --baseline "$baseline"
"$PY" -u src/dispatch.py --start factors --through summarize --gpus 2 3 --baseline "$baseline"
