"""Exercise the control-loop path with an in-memory arm and a deterministic clock."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from library import Library
from model import Model
from ready_pose import sim_home
from server import Controller

class TestArm:
    def __init__(self, side, root):
        self.q = [0., 0., 0., .04, 0., 0., 0.]
        self.fresh = True
        self.enabled = False
    def read(self):
        return dict(q=self.q[:], velocity=[0.]*7, torque=[0.]*7, fresh=self.fresh)
    def send(self, q, scale=1.):
        self.q = q[:]
    def enable(self, q):
        self.enabled = True
        self.send(q)
    def close(self):
        pass

def exercise(side, scenario):
    model = Model(Path(__file__).with_name('robot-bimanual.urdf'))
    with TemporaryDirectory() as data, patch('server.time.monotonic') as clock:
        now = 100.
        clock.side_effect = lambda: now
        c = Controller(model, True, driver_factory=TestArm, library=Library(model,Path(data)))
        seq = 0
        def action(name, **args):
            nonlocal seq
            seq += 1
            c._handle(dict(action=name, client='test-ready', seq=seq, **args))
        action('connect', side=side)
        assert not c.driver.enabled
        action('enable', workspace_clear=True)
        start = c.command[:]
        action('prepare_home', side=side)
        duration = c.ready_motion.duration
        target = sim_home(side)
        for i in range(12000):
            now += .01
            if scenario != 'disconnect' or i < 80:
                action('heartbeat')
            if i == 80:
                if scenario == 'pause':
                    action('pause')
                if scenario == 'lost_feedback':
                    c.driver.fresh = False
                if scenario == 'late_tick':
                    now += .2
            old = c.command[:]
            c._tick(now, .01)
            assert max(abs(a-b) for a,b in zip(old,c.command)) <= .04*.01 + 1e-7
            if i == 0: assert c.command == start
            if i > 80 and c.phase != 'preparing':
                break
        else:
            raise AssertionError('transition never terminated')
        if scenario in ('lost_feedback','late_tick'):
            assert c.fault and c.phase == 'fault_holding'
        elif scenario in ('pause','disconnect'):
            assert c.phase == 'holding' and c.command != target
            held = c.command[:]
            action('heartbeat')
            now += .01
            c._tick(now,.01)
            assert c.command == held
        else:
            assert c.phase == 'holding' and '实测稳定' in c.note
            assert max(abs(a-b) for a,b in zip(target,c.command)) < 1e-9
            c._publish()
            assert c.state()['at_prepared_pose']
            action('return_takeover',side=side)
            assert c.ready_motion.target == start
            for _ in range(12000):
                now += .01
                action('heartbeat')
                c._tick(now,.01)
                if c.phase != 'preparing': break
            c._publish()
            assert c.phase == 'holding' and not c.state()['at_prepared_pose']
            assert max(abs(a-b) for a,b in zip(start,c.command)) < 1e-9
        print(side, scenario, round(duration,2), c.phase)

if __name__=='__main__':
    for side in ('left','right'):
        for scenario in ('complete','pause','lost_feedback','disconnect','late_tick'):
            exercise(side,scenario)
