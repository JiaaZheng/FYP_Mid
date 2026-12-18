import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
L1 = HERE.parent
sys.path[:0] = [str(L1 / 'prepare'), str(L1)]
ENDPOINT = Path(os.environ.get('XDG_RUNTIME_DIR', '/run/user/' + str(os.getuid()))) / 'l1-pico-real.sock'
