"""Fixed L1 arm targets. No CAN or PICO inputs enter the trajectory planner."""
import json
import math
from pathlib import Path

from model import blend


class ReadyMotion:
    def __init__(self, model, side, measured, target):
        # pose_plan checks an entire sampled path with the installed L1 limits.
        plan = model.pose_plan(side, measured, target)
        self.start = plan['start']
        self.target = plan['target']
        if not all(math.isfinite(q) for q in self.start + self.target):
            raise ValueError('关节角无效')
        distance = max(abs(a - b) for a, b in zip(self.start, self.target))
        # Quintic blend peaks: normalized speed 1.875, acceleration 10/sqrt(3).
        self.duration = max(plan['duration'], 1.875 * distance / 1.0,
                            math.sqrt((10 / math.sqrt(3)) * distance / 0.8))
        self.elapsed = 0.0
        self.settled = 0.0

    def step(self, dt, measured, velocity):
        if not math.isfinite(dt) or not 0 < dt <= 0.1:
            raise ValueError('控制周期中断，请重新检查姿态')
        command = blend(self.start, self.target, self.elapsed / self.duration)
        at_end = self.elapsed >= self.duration
        near = max(abs(a - b) for a, b in zip(measured, self.target)) <= 0.02
        still = max(map(abs, velocity)) <= 0.03
        self.settled = self.settled + dt if at_end and near and still else 0.0
        if self.elapsed > self.duration + 5.0:
            raise ValueError('预备姿态未在规定时间内稳定')
        self.elapsed += dt
        return command, self.settled >= 0.5


def sim_home(side):
    angles = json.loads(Path(__file__).with_name('sim-home.json').read_text())[side]
    if len(angles) != 7 or not all(math.isfinite(v) for v in angles):
        raise ValueError('模型初始姿态无效')
    return angles
