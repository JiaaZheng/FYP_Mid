"""Exercise PICO gestures and actual-vs-requested recording with an in-memory factory."""
from pathlib import Path
import tempfile
import threading
from unittest.mock import patch

from terminal import display
from vendor_session import VendorSession
from vendor_topics import factory_messages
from ready_pose import sim_home


class Model:
    def check(self, side, q):
        assert len(q) == 7 and all(abs(x) < 3.15 for x in q)


    def pose_plan(self, side, start, target):
        self.check(side, start)
        self.check(side, target)
        return dict(start=list(start), target=list(target), duration=1.)


class Factory:
    def __init__(self):
        self.now = 10.
        self.writes = []
        self.grip_writes = []
        self.joint_writes = []
        self.rows = {}
        for side in ('left','right'):
            goal = sim_home(side)
            measured = goal[:]
            measured[3] -= .02
            self.rows[side] = dict(q=measured, applied=goal[:], velocity=[0.]*7, torque=[0.]*7,
                                   fresh=True, motor_status=[1]*7, grip_status=1,
                                   finger=.043, applied_finger=.044, grip_velocity=0.)

    def snapshot(self):
        for row in self.rows.values():
            row['read_ns'] = row['command_ns'] = round(self.now*1e9)
        return self.rows

    def publish(self, targets):
        self.writes.append(targets)

    def publish_joints(self, targets):
        self.joint_writes.append(targets)
        for side, values in targets.items():
            self.rows[side]['applied'] = list(values[:7])
            self.rows[side]['q'] = list(values[:7])
            self.rows[side]['q'][3] -= .02

    def publish_grip(self, targets):
        self.grip_writes.append(targets)


def main():
    factory = Factory()
    targets = {side: sim_home(side) for side in factory.rows}
    qpos, triggers = factory_messages({'left': [*targets['left'], .044], 'right': [*targets['right'], 0.]})
    assert qpos == [*targets['left'], 0., 0., *targets['right'], .044, .044]
    assert triggers == [0., 1.]
    with tempfile.TemporaryDirectory() as tmp, patch('time.monotonic', side_effect=lambda:factory.now):
        for row in factory.rows.values():
            row['applied_finger'] = None
        session = VendorSession(Model(), Path(tmp)/'episodes', targets, factory, reader=False)
        def step(key=None, goal=None):
            factory.now += .02
            keys = [i==key for i in range(5)]
            f = dict(gen=session.gen, ts=factory.now, stamp=round(factory.now*1e9), valid=True,
                     keys=keys, edges=keys, released=key is None)
            if goal:
                f['goal'] = goal
            session.accept(f, factory.now)
            session.tick(factory.now, .02)

        for row in factory.rows.values():
            row['q'][3] += .12
            row['applied'][3] += .12
        session.tick(factory.now,.02)
        session.command('open-collection',factory.now)
        step()
        step(3)
        assert session.return_stage == 'calibration_return' and not session.calibrated
        step(4)
        for _ in range(220):
            step()
            assert not session.follow and not session.rec.pending and not session.rec.recording
            if session.calibrated:
                break
        assert session.calibrated and session.return_stage is None and factory.joint_writes
        assert all(list(factory.joint_writes[-1][s][:7]) == targets[s] for s in targets)
        assert factory.writes == factory.grip_writes == []
        step(4)  # Release after completion before a new follow gesture.
        assert not session.follow
        step()
        step(4)
        assert session.follow and session.calibrated
        expected = [[targets[s], .043] for s in targets]
        assert session.seed == expected and factory.writes == factory.grip_writes == []
        step(0)
        assert session.rec.pending == 'start' and not session.follow
        for _ in range(35):
            step()
        assert session.return_stage is None and factory.writes == []
        step(4)
        assert session.rec.recording and session.follow
        goals = [[*targets[s], .044] for s in targets]
        goals[0][3] += .05
        step(goal=goals)
        assert len(factory.grip_writes) == 1 and factory.writes == [] and session.rec.count == 0
        assert factory.grip_writes[0] == {s:(*targets[s], .043) for s in targets}
        factory.rows['left']['applied_finger'] = .04301
        step(goal=goals)
        assert len(factory.grip_writes) == 1 and factory.writes == [] and session.rec.count == 0
        factory.rows['right']['applied_finger'] = .04299
        with patch.object(session.rec,'frame', wraps=session.rec.frame) as record:
            step(goal=goals)
            q, act, clocks = record.call_args.args
            assert len(q) == len(act) == 16 and len(clocks) == 4
            assert act[3] == targets['left'][3] and abs(q[3]-act[3]+.02)<1e-9
            assert act[7] == .04301 and act[15] == .04299
            assert 0 < factory.writes[-1]['left'][3]-act[3] <= goals[0][3]-act[3]
            assert '跟随中' in display('teleop', session.status())
        assert session.rec.count == 1
        step()
        step(0)
        for _ in range(35):
            step()
        assert session.rec.pending == 'save' and session.return_stage is None
        exported = threading.Event()
        def export(argv, **kwargs):
            import json
            from subprocess import CompletedProcess
            assert argv[-2] == 'save'
            rows = [json.loads(line) for line in Path(argv[-1]).read_text().splitlines()]
            assert rows and rows[0]['action'][3] == targets['left'][3]
            exported.set()
            return CompletedProcess(argv, 0)
        with patch('capture.subprocess.run', side_effect=export):
            step(4)
            assert exported.wait(2)
        assert not session.rec.recording and not session.follow
        step()
        step(4)
        assert session.follow
        factory.rows['right']['grip_status'] = 0
        writes = len(factory.writes)
        step(goal=goals)
        assert session.state=='vendor_wait' and not session.follow and len(factory.writes)==writes
        assert '等待反馈' in display('control',session.status())
        blocked = display('teleop',session.status())
        assert '厂商驱动未就绪' in blocked and 'PICO 状态暂未核实' in blocked
        factory.rows['right']['grip_status'] = 1
        session.tick(factory.now,.02)
        assert '上次停止' in display('control',session.status())
        # A new operator session, independent of the previous export's IO thread.
        session = VendorSession(Model(), Path(tmp)/'trial', targets, factory, reader=False)
        session.tick(factory.now,.02)
        session.command('open-arms-only',factory.now)
        factory.rows['left'].update(finger=.04455,applied_finger=.044015)
        factory.rows['right']['applied_finger'] = None
        for _ in range(30):
            step()
        assert session.state == 'holding' and not session.follow and not session.calibrated
        step(3)
        for _ in range(35):
            step()
        step(4)
        assert session.follow
        writes, grips = len(factory.writes), len(factory.grip_writes)
        with patch.object(factory,'publish_arms',create=True) as arms:
            step(0, goal=goals)
            out, = arms.call_args.args
            assert len(out['left']) == len(out['right']) == 7 and out['left'][3] > targets['left'][3]
            assert not session.rec.recording and not session.rec.pending
            assert (writes,grips) == (len(factory.writes),len(factory.grip_writes))
            factory.rows['right']['velocity'][3] = 30.
            step(goal=goals)
            assert not session.follow and arms.call_count == 1
            assert 'right 实测速度超限' in session.status()['note']
            factory.rows['right']['velocity'][3] = 0.
            factory.rows['left']['applied_finger'] = .0439
            step()
            assert session.state == 'vendor_wait' and '已变化' in session.status()['note']
            factory.rows['left']['applied_finger'] = .044015
            factory.rows['left']['grip_velocity'] = .10
            step()
            assert session.state == 'vendor_wait' and '仍在运动' in session.status()['note']
            factory.rows['left']['grip_velocity'] = 0.
            factory.rows['left']['finger'] += .03
            step()
            assert session.state == 'vendor_wait' and '已变化' in session.status()['note']
            session.command('open-collection',factory.now)
            step()
            assert session.state == 'vendor_wait' and '夹爪反馈异常' in session.status()['note']
            assert arms.call_count == 1
        print('PASS boot hold, waist calibration, right A start/save, snapshot recording, lost feedback')


if __name__ == '__main__':
    main()
