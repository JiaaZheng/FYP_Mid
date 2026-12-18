set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
"$PY" -u src/physics_check.py
