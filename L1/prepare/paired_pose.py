"""Generate synchronous L1 arm targets from one clock and two feedback samples."""
import math

from driver import EFFORT
from model import blend
from ready_pose import ReadyMotion, sim_home

SIDES = ('left', 'right')

def check_tracking(side, measured, commanded):
    if len(measured) != 7 or len(commanded) != 7:
        raise ValueError(f'{side} 需要七轴反馈和指令')
    if max(abs(q-c) for q,c in zip(measured, commanded)) > 4.0:
        raise ValueError(f'{side} 跟踪误差过大')


def validate(sample):
    if not sample.get('fresh'):
        raise ValueError('反馈中断')
    for key in ('q', 'velocity', 'torque'):
        values = sample[key]
        if len(values) != 7 or not all(math.isfinite(v) for v in values):
            raise ValueError(f'{key} 反馈无效')
    if max(map(abs, sample['velocity'])) > 10.0:
        raise ValueError('实测速度超限')
    if any(abs(v) > .9 * limit for v, limit in zip(sample['torque'], EFFORT)):
        raise ValueError('实测力矩超限')


class PairedPose:
    """Once frozen, both targets remain latched. No motor or network I/O."""
    def __init__(self, model, samples, targets=None, held=None):
        self.model = model
        self.plans = {}
        for side in SIDES:
            sample = samples[side]
            validate(sample)
            if max(map(abs, sample['velocity'])) > .05:
                raise ValueError(f'{side} 接管时尚未静止')
            target = sim_home(side) if targets is None else targets[side]
            start = sample['q'] if held is None else held[side]
            model.check(side, sample['q'])
            check_tracking(side, sample['q'], start)
            self.plans[side] = ReadyMotion(model, side, start, target)
        self.duration = max(plan.duration for plan in self.plans.values())
        self.command = {side: tuple(plan.start) for side, plan in self.plans.items()}
        self.elapsed = 0.
        self.settled = 0.
        self.reason = ''
        self.phase = 'rising'

    def freeze(self, reason):
        if self.phase != 'frozen':
            self.reason = reason
            self.phase = 'frozen'

    def step(self, dt, samples):
        if self.phase == 'frozen':
            return self.command.copy()
        try:
            if not math.isfinite(dt) or not 0 < dt <= .1:
                raise ValueError(f'双臂轨迹规划器中断：控制周期 dt={dt*1000:.3f} ms（要求 0 < dt ≤ 100 ms）')
            settled = True
            next_command = {}
            for side, plan in self.plans.items():
                sample = samples[side]
                validate(sample)
                check_tracking(side, sample['q'], self.command[side])
                stationary = max(map(abs, sample['velocity'])) <= .03
                settled = settled and stationary
                q = blend(plan.start, plan.target, self.elapsed/self.duration)
                self.model.check(side, q)
                next_command[side] = tuple(q)
            if self.elapsed >= self.duration:
                if self.phase == 'holding' and not settled:
                    raise ValueError('到位后反馈偏离保持条件')
                self.settled = self.settled+dt if settled else 0.
                if self.settled >= .5:
                    self.phase = 'holding'
                elif self.elapsed > self.duration + 5.:
                    raise ValueError('双臂未在规定时间内稳定')
            self.command = next_command
            self.elapsed += dt
        except (KeyError, TypeError, ValueError) as exc:
            self.freeze(str(exc))
        return self.command.copy()
