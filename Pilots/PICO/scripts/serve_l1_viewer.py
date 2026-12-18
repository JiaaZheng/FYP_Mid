"""Serve the L1 viewer on Mac loopback. Stream isolated simulation frames over SSH."""
import argparse
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shlex
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sim-dir", required=True)
parser.add_argument("--port", type=int, default=8765)
args = parser.parse_args()
address = ("127.0.0.1", args.port)
lock = threading.Lock()
state = dict(running=False, updated=0., frame=None, status="idle")

def collect():
    program = ("source /opt/ros/humble/setup.bash && export OPENBLAS_NUM_THREADS=1 && "
               "exec /home/ROBOT_USER/miniconda3/envs/xarm/bin/python -u /tmp/input/pico_l1_simulation.py - --visual-frames")
    sim = ["bwrap", "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-net",
           "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
           "--tmpfs", "/tmp", "--tmpfs", "/run", "--ro-bind", args.sim_dir, "/tmp/input",
           "--setenv", "HOME", "/tmp", "--chdir", "/tmp", "/bin/bash", "-c", program]
    command = ('test "$(systemctl is-active start_robot.service)" = inactive && '
               'test "$(ip -brief link show type can | awk \'{print $2}\' | sort -u)" = DOWN && '
               '/home/ROBOT_USER/FYP/scripts/run_pico_readonly.sh --seconds 600 | ' + shlex.join(sim))
    try:
        with subprocess.Popen(["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=5",
                               os.environ["L1_MINIPC"], command], stdout=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                if line.startswith("FRAME "):
                    data = json.loads(line[6:])
                    with lock:
                        state.update(frame=data, updated=time.monotonic(), status="receiving")
            code=proc.wait()
            with lock:
                state["status"]="error" if code else "ended"
    except (OSError,ValueError):
        with lock:
            state["status"]="error"
    finally:
        with lock:
            state["running"]=False

class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        expected = "127.0.0.1:" + str(args.port)
        if self.path != "/start" or self.headers.get("Host") != expected or self.headers.get("Origin") != "http://" + expected:
            return self.send_error(403)
        with lock:
            if not state["running"]:
                state.update(running=True, frame=None, updated=0., status="waiting")
                threading.Thread(target=collect, daemon=True).start()
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        if self.path != "/current":
            return super().do_GET()
        with lock:
            result=dict(age=time.monotonic()-state["updated"],frame=state["frame"],status=state["status"])
        payload=json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(payload)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(payload)

ThreadingHTTPServer(address,partial(Handler,directory=str(ROOT / "simulation" / "viewer"))).serve_forever()
