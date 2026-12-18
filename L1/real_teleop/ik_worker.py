"""CPU-heavy headset IK runs separately from the 50 Hz motor supervisor."""
import json
import os
import select
import socket
import subprocess
import sys
import time
from paths import HERE
from l1_sim import Session, SIDES, relative_poses


def run(sock, source=None):
    state = None
    generation = None
    sim = Session()
    last_stamp = 0
    previous_buttons = None
    sdk = subprocess.Popen(source or ['/home/ROBOT_USER/miniconda3/envs/xarm/bin/python',str(HERE/'headset_input.py')],
                           stdout=subprocess.PIPE,bufsize=0)
    buf = b''
    try:
        while True:
            inputs,_,_ = select.select([sock,sdk.stdout],[],[],.1)
            if sock in inputs:
                packet = sock.recv(16384)
                if not packet:
                    return
                state = json.loads(packet)
                while True:
                    try:
                        state = json.loads(sock.recv(16384))
                    except BlockingIOError:
                        break
            if sdk.stdout not in inputs:
                continue
            data = os.read(sdk.stdout.fileno(),65536)
            if not data:
                return
            lines = (buf+data).split(b'\n')
            buf = lines.pop()
            frames = [json.loads(line[11:]) for line in lines if line.startswith(b'PICO_FRAME ')]
            if not frames or state is None:
                continue
            frame = frames[-1]
            stamp = frame['stamp']
            now = time.monotonic()
            if stamp == last_stamp or stamp <= 0:
                continue
            gap = bool((last_stamp and not 0 < stamp-last_stamp <= 250_000_000) or len(frames)>1)
            last_stamp = stamp
            frame['tracked'] = frame.get('tracked', True)
            try:
                relative_poses(frame)
                valid = frame['tracked'] and all(0 <= frame[k] <= 1 for k in ('left_trigger','right_trigger','left_grip','right_grip'))
            except (TypeError,ValueError,KeyError):
                valid = False
            keys = [bool(frame['A']),bool(frame['B']),bool(frame['menu'] and frame['Y']),
                    bool(frame['menu'] and min(frame['left_grip'],frame['left_trigger'])>.98),
                    bool(frame['menu'] and frame['right_grip']>.98)]
            edges = [a and not b for a,b in zip(keys,previous_buttons or keys)]
            previous_buttons = keys if valid and not gap else None
            out = dict(gen=state['gen'], ts=now, stamp=stamp, valid=valid and not gap, keys=keys, edges=edges)
            if not out['valid']:
                out['reject'] = 'PICO 输入跨帧或时间戳不连续' if gap else 'PICO 位姿或手柄输入无效'
            if frame.get('X'):
                pressed = [key for key in ('A','B','Y','menu') if frame[key]]
                out['system_key'] = {'A':'prepare', 'B':'pause', 'Y':'park', 'menu':'release'}.get(
                    pressed[0], 'reserved') if len(pressed)==1 else 'reserved'
            out['released'] = not any(frame.get(k) for k in ('X','A','B','Y','menu')) and all(
                frame[k] < .15 for k in ('left_trigger','right_trigger','left_grip','right_grip'))
            if state['follow'] and out['valid']:
                if generation != state['gen']:
                    generation = state['gen']
                    for k,(q,finger) in enumerate(state['seed']):
                        sim.arm_home[sim.indices[k]] = q
                        sim.data.qpos[sim.fingers[k]] = finger
                    sim.restore_arm_home()
                    sim.last_fresh = sim.last_stamp = None
                    sim.active = False
                    sim.armed = True
                    # Start the existing solver exactly at the accepted physical anchor.
                    sim.step(dict(frame,menu=True,right_grip=1.,left_grip=0.),now,stamp)
                else:
                    sim.step(dict(frame,menu=False,right_grip=0.,left_grip=0.),now,stamp)
                out['valid'] = sim.active
                if not sim.active:
                    out['reject'] = sim.event
                if sim.active:
                    out['goal'] = [[*map(float,sim.data.qpos[idx]),float(sim.data.qpos[f[0]])]
                                   for idx,f in zip(sim.indices,sim.fingers)]
            try:
                sock.send(json.dumps(out,allow_nan=False).encode())
            except BlockingIOError:
                # A missed button edge must invalidate the gesture stream.
                previous_buttons = None
                last_stamp = -1
    finally:
        sdk.terminate()
        sdk.wait(timeout=3)


if __name__=='__main__':
    connection = socket.socket(fileno=int(sys.argv[1]))
    connection.setblocking(False)
    while True:
        # The headset service may still be starting when the machine powers on.
        # A fresh reader starts with no button edges or IK anchor.
        try:
            run(connection)
        except (OSError, ValueError, RuntimeError) as exc:
            print('PICO 输入重连：', exc, file=sys.stderr, flush=True)
        time.sleep(1.)
