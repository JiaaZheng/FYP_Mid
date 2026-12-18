"""Exercise the observed loaded hold using simulated drivers only."""
from pathlib import Path
import tempfile
from unittest.mock import patch

from paths import L1
from model import Model
from ready_pose import sim_home
from service import Teleop


def check_boot_pose(folder):
    model = Model(L1/'prepare/robot-bimanual.urdf')
    pair = Teleop(model, True, folder/'boot', reader=False)
    pair.command('connect', 1.)
    for side, arm in pair.arms.items():
        arm.driver.q = sim_home(side)
        arm.driver.q[3] -= .012
        arm.feedback = arm.driver.read()
    pair.command('ping', 1.)
    pair.command('acquire', 1.)
    held = {s: a.command[:] for s,a in pair.arms.items()}
    def tick(n):
        now = 1. + n*.02
        pair.command('ping', now)
        pair.tick(now, .02)
    for n in range(20):
        tick(n)
    assert pair.state == 'acquired'
    right = pair.arms['right']
    right.driver.q[5] += .08
    tick(20)
    right.driver.q = held['right'][:]
    for n in range(21, 43):
        tick(n)
    assert pair.state == 'acquired'
    for n in range(43, 50):
        tick(n)
    assert pair.state == 'holding' and pair.plan is None
    assert all(a.command == held[s] for s,a in pair.arms.items())
    assert not pair.follow and not pair.rec.recording
    print('PASS two-arm boot pose, interrupted dwell, unchanged hold targets, recording remains idle')


def check(folder):
    model = Model(L1/'prepare/robot-bimanual.urdf')
    pair = Teleop(model, True, folder/'test', reader=False)
    now = 1.
    pair.command('connect', now)
    pair.command('ping', now)
    pair.command('acquire', now)
    for side, arm in pair.arms.items():
        arm.command = sim_home(side)
        arm.driver.command = arm.command[:]
        # Reproduce a static offset while the simulated drive reports it is enabled.
        arm.driver.q = arm.command[:]
        arm.driver.q[3] -= .0243 if side=='left' else .0235
        if side=='right':
            arm.driver.q[6] -= .0255
        arm.feedback = arm.driver.read()
        arm.feedback['velocity'] = [0.]*7
        arm.feedback_at = now
    held = {s:a.command[:] for s,a in pair.arms.items()}
    pair.command('raise', now)
    plan = pair.plan
    assert plan.step(.02,pair.samples()) == {s:tuple(q) for s,q in held.items()}
    plan.elapsed = plan.duration
    for _ in range(280):
        plan.step(.02,pair.samples())
    assert plan.phase=='holding',plan.reason
    pair.stop('现场暂停')
    pair.command('recover',now)
    assert pair.state=='acquired'
    assert all(a.command==held[s] for s,a in pair.arms.items())

    def keys(index, stamp):
        flags = [n==index for n in range(5)]
        pair.accept(dict(gen=pair.gen,stamp=stamp,ts=now,valid=True,keys=flags,edges=flags), now)
    keys(None,1)
    keys(3,2)
    keys(None,3)
    keys(4,4)
    assert pair.follow and [v[0] for v in pair.seed] == list(held.values())
    pair.command('park',now)
    assert all(pair.plan.command[s]==tuple(q) for s,q in held.items())
    pair.arms['right'].feedback['q'][3] -= .16
    pair.plan.step(.02,pair.samples())
    assert pair.plan.phase=='frozen' and '跟踪误差' in pair.plan.reason
    print('PASS steady offset, continuous recovery, PICO enable and parking, large-error freeze')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as work, patch('time.monotonic',return_value=1.):
        check_boot_pose(Path(work))
        check(Path(work))
