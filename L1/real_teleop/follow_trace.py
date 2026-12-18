"""Capture the controller's own feedback snapshots around an arms-only speed stop."""
from collections import deque
import json
from threading import Thread
import time


class FollowTrace:
    def __init__(self, directory):
        self.directory = directory
        self.history = deque(maxlen=100)
        self.pending = []

    def sample(self, rows, following, last_sent):
        now = time.monotonic_ns()
        frame = dict(monotonic_ns=now, following=following, sent=last_sent, arms={})
        for side, row in rows.items():
            frame['arms'][side] = {key: list(row[key]) for key in (
                'q', 'applied', 'velocity', 'torque', 'q_sample_ns', 'applied_sample_ns'
            ) if key in row}
        self.history.append(frame)
        for deadline, stem, frames in self.pending[:]:
            frames.append(frame)
            if now >= deadline:
                self.write(stem + '-after', frames)
                self.pending.remove((deadline, stem, frames))

    def stop(self, side, reason):
        if not self.history or side not in self.history[-1]['arms']:
            return ''
        frame = self.history[-1]
        arm = frame['arms'][side]
        velocity = arm['velocity']
        axis = max(range(len(velocity)), key=lambda i: abs(velocity[i]))
        target, measured = arm['applied'][axis], arm['q'][axis]
        delta = target - measured
        stem = str(time.time_ns())
        self.write(stem, dict(side=side, joint=axis + 1, reason=reason,
                              velocity_rad_s=velocity[axis], target_rad=target,
                              measured_rad=measured, error_rad=delta,
                              frames=list(self.history)))
        self.pending.append((frame['monotonic_ns'] + 500_000_000, stem, []))
        return (f'J{axis+1}，厂商目标 {target:.5f} rad，实测 {measured:.5f} rad，'
                f'目标减实测 {delta:+.5f} rad，记录 {stem}')

    def write(self, stem, data):
        def save():
            try:
                self.directory.mkdir(exist_ok=True, parents=True)
                path = self.directory / (stem + '.json')
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False))
                tmp.replace(path)
            except (ValueError, OSError) as exc:
                print(f'跟随诊断记录写入失败 {stem}: {exc}', flush=True)
        Thread(target=save, daemon=True).start()
