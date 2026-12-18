#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -u src/testbot.py > logs/testbot.log
"$PY" -c 'import json; a=json.load(open("identity.json"))["tests"];print([(r["task"],r["domain"],r["peak"]) for r in a[:2]]);assert all(r["success"] and not r["warning"] for r in a)'
"$PY" -u src/collect_all.py
"$PY" -u src/verify_train.py --workers 7 --root training --out audit > logs/audit.log
"$PY" -u src/dataset.py
echo READY
