#!/usr/bin/env bash
set -euo pipefail

# This entry point imports only the PICO input SDK. It does not source a ROS
# workspace, load the xarm package, publish commands, or access CAN devices.
PICO_FYP_ROOT=/home/ROBOT_USER/FYP
PICO_PYTHON=/home/ROBOT_USER/miniconda3/envs/xarm/bin/python
export LD_LIBRARY_PATH="/opt/apps/roboticsservice/SDK/x64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$PICO_PYTHON" "$PICO_FYP_ROOT/scripts/check_pico_input.py" "$@"
