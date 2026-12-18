"""Run on demand beside the L1 factory hardware node."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import rclpy
import yaml

from paths import HERE, L1
from model import Model
from vendor_feedback import BusFeedback
from vendor_session import VendorSession
from vendor_topics import VendorTopics

CONFIG = Path('/home/ROBOT_USER/VR-Collector-Release-master/my_config.yaml')
SIDES = ('left','right')
# The installed DualArmController registers all eight as DM4310.
# Its native Motor.get_limit_param(DM4310) returns pMax=12.5, vMax=30, tMax=10.
SCALES = ((30.,10.),)*8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-feedback',action='store_true')
    args = parser.parse_args()
    robot = yaml.safe_load(CONFIG.read_text())['robot']
    with ExitStack() as stack:
        monitors = {}
        for side in SIDES:
            bus = BusFeedback(robot[side+'_can'], SCALES, robot['gripper_open'], robot['gripper_close'])
            stack.callback(bus.bus.close)
            monitors[side] = bus

        def snapshot():
            return {s: monitors[s].sample() for s in SIDES}

        if args.check_feedback:
            time.sleep(.08)
            print(json.dumps(snapshot(),allow_nan=False))
            return

        runtime = Path(os.environ['XDG_RUNTIME_DIR'])/'l1-vendor-session'
        lock = stack.enter_context((runtime/'owner.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rclpy.init()
        stack.callback(lambda: rclpy.try_shutdown())
        node = rclpy.create_node('l1_pico_collection')
        stack.callback(node.destroy_node)
        # Allow discovery of an already-running factory teleop before advertising.
        deadline = time.monotonic()+5
        while not node.get_subscriptions_info_by_topic('/dual_xarm/joints') and time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.1)
        transport = VendorTopics(node, snapshot)
        targets = {s:robot['init_joint_pos_'+s] for s in SIDES}
        pair = VendorSession(Model(L1/'prepare/robot-bimanual.urdf'), L1/'datasets/l1_real_rgbd', targets, transport)
        stack.callback(pair.close)
        link = subprocess.Popen([sys.executable,str(HERE/'headset_link.py')])
        def close_link():
            link.terminate()
            link.wait(timeout=5)
        stack.callback(close_link)
        sock = stack.enter_context(socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM))
        path = runtime/'l1-pico-real.sock'
        path.unlink(missing_ok=True)
        sock.bind(str(path))
        stack.callback(path.unlink,missing_ok=True)
        os.chmod(path,0o600)
        sock.setblocking(False)
        previous = time.monotonic()

        def step():
            nonlocal previous
            now = time.monotonic()
            pair.tick(now, now-previous)
            previous = now
            for _ in range(12):
                try:
                    action,addr = sock.recvfrom(256)
                except BlockingIOError:
                    break
                try:
                    if action in (b'open-session', b'open-collection', b'open-arms-only'):
                        pair.command(action.decode(),now)
                    elif action != b'status':
                        raise ValueError('未知终端请求')
                    reply = pair.status()
                except (ValueError,RuntimeError) as exc:
                    reply = dict(error=str(exc))
                try:
                    sock.sendto(json.dumps(reply,allow_nan=False).encode(),addr)
                except OSError:
                    pass
        node.create_timer(.02, step)
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):
            pass


if __name__ == '__main__':
    main()
