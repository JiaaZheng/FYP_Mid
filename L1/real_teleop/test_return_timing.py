"""Verify return diagnostics with synthetic timestamps and no hardware IO."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_vendor_session import Factory, Model, sim_home
from vendor_session import VendorSession
from paired_pose import PairedPose


def main():
    factory = Factory()
    with TemporaryDirectory() as tmp, patch('headset.time.monotonic', return_value=10.) as clock:
        targets = {side: sim_home(side) for side in factory.rows}
        session = VendorSession(Model(), Path(tmp)/'trial', targets, factory, reader=False)
        now = 10.
        session.input_ok = True
        session.last_input = now - .25
        assert session.return_timing_error(now, .02, 1.) == ''
        session.last_input = now + .001256
        clock.return_value = now + .002
        assert session.return_timing_error(now, .02, 1.) == ''
        session.last_input = now - .249
        assert '251.000 ms' in session.return_timing_error(now, .02, 1.)
        clock.return_value = now
        session.last_input = now + .002
        session.plan = object()
        try:
            session.tick_arms(now, .02)
        except ValueError as exc:
            assert '轨迹执行前' in str(exc) and '-2.000 ms' in str(exc)
        else:
            raise AssertionError('future-dated frame did not stop the return')
        session.plan = None
        session.return_stage = 'calibration_settle'
        session.return_deadline = now - .04
        session.last_input = now - .32
        session.advance_episode_return(now, 1.25)
        for detail in ('等待静止', '40.000 ms', '1250.000 ms', '320.000 ms'):
            assert detail in session.last_stop
        session.input_ok = False
        assert 'input_ok=False' in session.return_timing_error(now, .02, 1.)
        session.input_ok = True
        session.last_input = now
        session.return_stage = 'calibration_settle'
        session.accept(dict(valid=False, gen=session.gen, reject='PICO 输入跨帧', ts=now,
                            stamp=1, keys=[False]*5), now)
        assert '等待静止' in session.last_stop and 'PICO 输入跨帧' in session.last_stop
        planner = PairedPose.__new__(PairedPose)
        planner.phase, planner.command = 'rising', {}
        planner.step(.12, {})
        assert planner.phase == 'frozen' and '120.000 ms' in planner.reason and '100 ms' in planner.reason
        print('PASS return timing, input rejection, multiple causes, inner planner')


if __name__ == '__main__':
    main()
