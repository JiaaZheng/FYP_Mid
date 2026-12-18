"""Isolated synthetic PICO → IK → simulated driver → real-format dataset."""
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import tempfile
import time
from paths import HERE,L1
from l1_sim import synthetic
from service import Teleop
from model import Model


def stream():
    for line in sys.stdin:
        print('PICO_FRAME '+line.strip(),flush=True)


def check(folder, headset=False):
    model = Model(L1/'prepare/robot-bimanual.urdf')
    if headset:
        from headset import Headset
        from ready_pose import sim_home
        pair = Headset(model, True, folder/'l1_real_test', {s:sim_home(s) for s in ('left','right')}, reader=False)
    else:
        pair = Teleop(model,True,folder/'l1_real_test',reader=False)
    sock,child = socket.socketpair(type=socket.SOCK_DGRAM)
    worker = subprocess.Popen([sys.executable,__file__,'worker',str(child.fileno())],pass_fds=(child.fileno(),),stdin=subprocess.PIPE)
    child.close()
    assert not any(a.armed for a in pair.arms.values())
    try:
        if headset:
            pair.command('open-session',time.monotonic())
        if not headset:
            pair.command('connect',time.monotonic())
            pair.command('ping',time.monotonic())
            pair.command('acquire',time.monotonic())
            pair.tick(time.monotonic(), .02)
        def frame(**keys):
            now=time.monotonic()
            if not headset:
                pair.command('ping',now)
            sock.send(json.dumps(dict(gen=pair.gen,follow=pair.follow,seed=pair.seed)).encode())
            f=synthetic(**keys)
            f.update(stamp=time.monotonic_ns(),A=keys.get('A',False),B=keys.get('B',False),Y=keys.get('Y',False),X=keys.get('X',False))
            worker.stdin.write((json.dumps(f)+'\n').encode())
            worker.stdin.flush()
            assert select.select([sock],[],[],5)[0], 'IK worker failed'
            out=json.loads(sock.recv(16384))
            now=time.monotonic()
            pair.accept(out,now)
            pair.tick(now,.02)
            time.sleep(.025)
        def gesture(**keys):
            frame()
            frame(**keys)
            frame()
        enable=dict(menu=True,right_grip=1.)
        for _ in range(4):
            frame()
        if headset:
            for stage in ('connected','acquired'):
                frame()
                deadline = time.monotonic()+2.
                while time.monotonic()<deadline:
                    frame(X=True,A=True)
                assert pair.state==stage, pair.status()
                if stage=='connected':
                    for side, arm in pair.arms.items():
                        arm.driver.q = pair.ready_targets[side][:]
                    frame()
            frame()
        gesture(menu=True,left_grip=1.,left_trigger=1.)
        assert pair.calibrated and not pair.follow
        def episode_request():
            was_recording = pair.rec.recording
            gesture(A=True)
            if headset:
                gesture(**enable)
                assert pair.rec.pending and pair.rec.recording == was_recording and not pair.follow
                deadline = time.monotonic()+10
                while pair.return_stage and time.monotonic()<deadline:
                    frame()
                assert pair.state=='holding' and not pair.return_stage, pair.status()
                assert pair.rec.pending in ('start','save')
                for side,arm in pair.arms.items():
                    assert max(abs(q-r) for q,r in zip(arm.feedback['q'],pair.ready_targets[side]))<=.03
            gesture(**enable)
        if headset:
            arm=pair.arms['right']
            arm.driver.q[3] -= .045
            arm.command = arm.driver.command = arm.driver.q[:]
            frame()
        episode_request()
        assert pair.follow and pair.rec.recording
        for i in range(18):
            frame(right=(i*.00017,0.,0.),right_trigger=.5+i*.012)
        assert pair.rec.count>10
        assert max(abs(x-y) for x,y in zip(pair.arms['right'].command,pair.seed[1][0]))>.0001
        pair.tick(time.monotonic()+.4,.02)
        assert not pair.follow and pair.rec.recording
        frame()
        gesture(**enable)
        assert pair.follow
        for i in range(5):
            frame()
        episode_request()
        assert not pair.follow and not pair.rec.recording
        deadline=time.monotonic()+100
        while pair.rec.busy and not pair.rec.failed and time.monotonic()<deadline:
            time.sleep(.2)
        assert pair.rec.index==1, pair.rec.message
        print('PASS IK, physical-state anchor, trigger/arm command, pause, explicit re-enable, save',flush=True)
    finally:
        worker.terminate()
        worker.wait(timeout=4)
        sock.close()


if __name__=='__main__':
    if sys.argv[1]=='stream':
        stream()
    elif sys.argv[1]=='worker':
        from ik_worker import run
        s=socket.socket(fileno=int(sys.argv[2]))
        s.setblocking(False)
        run(s,[sys.executable,__file__,'stream'])
    else:
        check(Path(sys.argv[1]), '--headset' in sys.argv[2:])
