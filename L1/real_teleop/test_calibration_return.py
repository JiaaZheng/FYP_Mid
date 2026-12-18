"""Exercise arms-only calibration with the L1 model and an in-memory transport."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_vendor_session import Factory
from model import Model
from paths import L1
from vendor_session import VendorSession


def exercise(outcome, targets=None):
    factory = Factory()
    if targets is None:
        targets = {side: row['q'][:] for side, row in factory.rows.items()}
    for side, row in factory.rows.items():
        # Start off the target on both arms with opposite joint offsets.
        row['q'] = targets[side][:]
        row['q'][3] += .22 if side == 'left' else -.18
        row['applied'] = row['q'][:]
    model = Model(L1 / 'prepare/robot-bimanual.urdf')

    def publish(commands):
        for side, q in commands.items():
            assert len(q) == 7
            row = factory.rows[side]
            assert max(abs(a-b) for a,b in zip(q, row['applied'])) <= .08 * .02 + 1e-8
            row['applied'] = q[:]
            if outcome != 'stalled':
                row['q'] = q[:]

    with TemporaryDirectory() as tmp, patch('time.monotonic', side_effect=lambda: factory.now), \
            patch.object(factory, 'publish_arms', create=True, side_effect=publish) as sent:
        session = VendorSession(model, Path(tmp)/'trial', targets, factory, reader=False)
        def step(key=None, edge=True, valid=True, system_key=None):
            factory.now += .02
            keys = [key == i for i in range(5)]
            session.accept(dict(gen=session.gen, ts=factory.now, stamp=round(factory.now*1e9),
                                valid=valid, keys=keys, edges=[edge and k for k in keys],
                                released=key is None and system_key is None, system_key=system_key), factory.now)
            session.tick(factory.now, .02)

        session.command('open-arms-only', factory.now)
        for _ in range(35):
            step()
        assert sent.call_count == 0
        step(3)
        step()
        step(4)
        assert not session.calibrated and not session.follow and session.plan
        if outcome in ('pause', 'disconnect'):
            count = sent.call_count
            step(valid=outcome != 'disconnect', system_key='pause' if outcome == 'pause' else None)
            assert not session.plan and not session.calibrated and not session.follow
            assert sent.call_count == count and session.last_stop
            return
        for _ in range(900):
            step(4, edge=False)
            if session.calibrated or session.last_stop:
                break
        assert sent.call_count > 1 and not factory.writes and not factory.grip_writes
        if outcome == 'stalled':
            assert '回位跟踪误差过大' in session.last_stop or '厂商目标偏差过大' in session.last_stop
            assert not session.calibrated and not session.follow
            return
        assert session.calibrated and not session.follow and session.plan is None
        for side, row in factory.rows.items():
            assert max(abs(q-t) for q,t in zip(row['q'], targets[side])) < 1e-8
        step(4, edge=False)
        assert not session.follow
        step()
        if outcome == 'drift':
            factory.rows['right']['q'][3] += .05
            step()
            assert not session.calibrated and '偏离开机预备位' in session.last_stop
            return
        step(4)
        assert session.follow
        for (seed, _), target in zip(session.seed, targets.values()):
            assert max(abs(a-b) for a,b in zip(seed, target)) < 1e-8


if __name__ == '__main__':
    for case in ('complete', 'pause', 'disconnect', 'stalled', 'drift'):
        exercise(case)
        print('PASS', case)
