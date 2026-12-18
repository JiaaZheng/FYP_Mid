"""Exercise the cold-start sequence at a deterministic simulated 50 Hz."""
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

from headset import Headset
from paths import L1
from model import Model

config = '/home/ROBOT_USER/VR-Collector-Release-master/my_config.yaml'
targets = json.loads(subprocess.check_output(['/usr/bin/python3', '-c',
    "import sys,yaml,json;r=yaml.safe_load(open(sys.argv[1]))['robot'];print(json.dumps({s:r['init_joint_pos_'+s] for s in ('left','right')}))", config]))
now = 100.
with tempfile.TemporaryDirectory() as work, patch('time.monotonic', side_effect=lambda: now):
    model = Model(L1/'prepare/robot-bimanual.urdf')
    pair = Headset(model, True, Path(work)/'boot', targets, automatic=True, reader=False)
    for i in range(6000):
        now += .02
        pair.tick(now,.02)
        if not pair.boot:
            break
    assert pair.state=='holding' and all(a.armed for a in pair.arms.values()), pair.status()
    assert not pair.follow and not pair.calibrated and not pair.rec.recording
    for s,arm in pair.arms.items():
        assert max(abs(x-y) for x,y in zip(targets[s],arm.feedback['q']))<.01
    pair.command('ping',now)
    assert not pair.authorized(now)
    try:
        pair.command('raise',now)
    except ValueError:
        pass
    else:
        raise AssertionError('web action accepted')
    assert not pair.session_open
    pair.command('open-session',now)
    pair.handle_key('pause',now)
    assert pair.state=='paused' and all(a.armed for a in pair.arms.values())
    # Exercise the independent watchdog and the supported release all the way through.
    def packet(key=None, released=False, valid=True):
        global now
        now += .04
        pair.accept(dict(gen=pair.gen, ts=now, stamp=round(now*1e9), valid=valid,
                         system_key=key, released=released, keys=[False]*5, edges=[False]*5),now)
        pair.tick(now,.04)
    def gesture(key, seconds):
        packet(released=True)
        for _ in range(round(seconds/.04)):
            packet(key)
        packet(released=True)
    gesture('prepare',1.7)
    assert pair.state=='acquired', pair.status()
    gesture('park',1.7)
    assert pair.state=='parking'
    packet(valid=False)
    assert pair.state=='paused' and all(a.armed for a in pair.arms.values())
    for _ in range(60):
        packet('prepare')  # Held across reconnect. Must not recover.
    assert pair.state=='paused'
    gesture('prepare',1.7)
    gesture('park',1.7)
    for _ in range(3000):
        packet(released=True)
        if pair.state=='parked':
            break
    assert pair.state=='parked',pair.status()
    gesture('release',1.8)
    assert pair.state=='parked' and all(a.armed for a in pair.arms.values())
    gesture('release',3.3)
    for _ in range(100):
        packet(released=True)
    assert pair.state=='connected' and all(not a.armed and a.feedback['motor_status']==[0]*7 and a.feedback['grip_status']==0 for a in pair.arms.values()),pair.status()
    bad = Headset(model, True, Path(work)/'blocked', targets, automatic=True, reader=False)
    bad.tick(now,.02)
    bad.arms['left'].driver.enabled=True
    bad.arms['left'].feedback = bad.arms['left'].driver.read()
    now += .02
    bad.tick(now,.02)
    assert not bad.boot and not any(a.armed for a in bad.arms.values())
    print('PASS factory 14-axis boot target, stable hold without webpage/headset, no auto-follow, read-only web, pre-enabled motor blocks acquisition')
