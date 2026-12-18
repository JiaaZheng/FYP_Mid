"""PICO session over a continuously running factory arm controller.

The transport supplies measured states and the targets actually supporting
the load. It accepts a complete bimanual target, with no motor lifecycle API.
"""
import math
import time

from headset import Headset
from follow_trace import FollowTrace
from hardware import TRAVEL
from paths import L1
from paired_pose import PairedPose, SIDES, check_tracking, validate


class VendorArm:
    def __init__(self, model, side):
        self.model, self.side = model, side
        self.feedback = self.command = self.finger_target = None
        self.armed = False
        self.fault = ''
        self.driver = self

    def _fresh_stationary(self):
        validate(self.feedback)
        if max(map(abs, self.feedback['velocity'])) > .05:
            raise ValueError(self.side+' 尚未静止')


class VendorSession(Headset):
    def __init__(self, model, dest, targets, transport, reader=True):
        arms = {s: VendorArm(model, s) for s in SIDES}
        super().__init__(model, False, dest, targets, reader=reader, arms=arms,
                         worker_python=str(L1/'.venv/bin/python'))
        self.transport = transport
        self.state = 'vendor_wait'
        self.note = '等待厂商双臂保持反馈'
        self.plan = None
        self.last_recorded = 0
        self.grip_request_at = None
        self.arms_only = False
        self.awaiting_ready_follow = False
        self.last_stop = ''
        self.passive_grips = {}
        self.grips_still_since = None
        self.trace = FollowTrace(dest.with_name('l1-follow-diagnostics'))
        self.last_sent = None

    def command(self, action, now):
        if action in ('open-collection', 'open-arms-only'):
            requested = action == 'open-arms-only'
            if requested != self.arms_only:
                if self.follow or self.rec.recording or self.rec.pending or self.rec.busy or self.plan or self.return_stage:
                    raise ValueError('当前会话正在使用，无法切换运行模式')
                self.invalidate()
                self.calibrated = False
                self.chord = None
                self.require_release = True
                self.released = False
                self.arms_only = requested
                self.awaiting_ready_follow = False
                self.last_sent = None
                self.passive_grips.clear()
                self.grips_still_since = None
                self.state = 'vendor_wait'
                self.note = '正在核对当前模式的反馈'
            action = 'open-session'
        super().command(action, now)

    def accept(self, frame, now):
        if self.arms_only:
            # Keep calibration, follow and pause gestures. Suppress dataset operations.
            frame = dict(frame, keys=[False]*3 + frame['keys'][3:])
        super().accept(frame, now)

    def invalidate(self):
        super().invalidate()
        self.grip_request_at = None

    def calibrate(self, now):
        super().calibrate(now)
        self.calibrated = False
        self.awaiting_ready_follow = True
        self.return_stage = 'calibration_settle'
        self.return_deadline = now + 5.
        self.at_home_since = None
        self.note = '校准中，双臂静止后返回开机预备位'

    def finger_goal(self, side, sample, current, requested):
        if self.arms_only:
            return current
        return super().finger_goal(side,sample,current,requested)

    def handle_key(self, key, now):
        if key == 'pause':
            self.stop('手柄暂停，厂商控制器保持当前目标')

    def stop(self, reason):
        report = self.follow or self.calibrated or self.return_stage is not None
        self.awaiting_ready_follow = False
        speed_stop = self.arms_only and self.follow and '实测速度超限' in reason
        self.invalidate()
        self.rec.lost()
        self.require_release = True
        self.released = self.calibrated = False
        self.chord = self.return_stage = self.plan = None
        self.state, self.note = 'vendor_wait', reason
        if report:
            if speed_stop:
                try:
                    detail = self.trace.stop(reason.split()[0], reason)
                    if detail:
                        reason += ' | ' + detail
                except (KeyError, ValueError, IndexError, OSError, RuntimeError) as exc:
                    print('跟随诊断记录失败：'+str(exc), flush=True)
            self.last_stop = time.strftime('%H:%M:%S')+' '+reason
            print('上次停止：'+self.last_stop, flush=True)

    def input_lost(self, reason=''):
        reason = reason or 'PICO 输入中断，请松开按键并重新校准'
        if self.return_stage:
            stage = '轨迹执行' if self.plan else '等待静止或到位确认'
            reason = f'回位（{stage}）输入中断：{reason}'
        self.stop(reason)

    def run_pair_command(self, action, now):
        calibrating = self.return_stage == 'calibration_settle'
        if action != 'raise' or not (self.rec.pending or calibrating):
            raise ValueError('开机姿态由厂商控制器管理')
        held = {side: arm.feedback['applied'] if calibrating else arm.command
                for side, arm in self.arms.items()}
        self.plan = PairedPose(self.arms['left'].model, self.samples(), self.ready_targets, held)
        self.state = 'rising'
        if calibrating:
            self.note = '校准中，双臂正在返回开机预备位'

    def grip_anchor(self, side, s):
        measured, target = s['finger'], s['applied_finger']
        if not math.isfinite(measured) or (target is not None and not math.isfinite(target)):
            raise ValueError(side+' 夹爪反馈无效')
        if self.arms_only:
            # Check grip speed before following. During arm motion, monitor
            # the passive grip through its held target and encoder position.
            if not self.follow and (not math.isfinite(s['grip_velocity']) or abs(s['grip_velocity']) > .05):
                raise ValueError(side+' 夹爪仍在运动')
            if target is not None and (not -.02 <= target <= TRAVEL+.02 or abs(target-measured) > .06):
                raise ValueError(side+' 厂商夹爪保持目标异常')
            position, held = self.passive_grips.setdefault(side, (measured, target))
            if target != held or abs(measured-position) > .02:
                raise ValueError(side+' 夹爪保持目标或编码器位置已变化，请检查夹爪')
            # Only the kinematic model needs a finger coordinate for its seed.
            return TRAVEL
        anchor = measured if target is None else target
        if not all(-.02 <= v <= TRAVEL+.02 for v in (measured,anchor)):
            raise ValueError(side+' 夹爪反馈异常')
        return min(TRAVEL,max(0.,anchor))

    def read_factory(self):
        rows = self.transport.snapshot()
        if self.arms_only or self.trace.pending:
            self.trace.sample(rows, self.follow, self.last_sent)
        now_ns = round(time.monotonic()*1e9)
        applied = {}
        for side, arm in self.arms.items():
            s = rows[side]
            for name in ('read_ns', 'command_ns'):
                if not 0 <= now_ns - s[name] <= 250_000_000:
                    raise ValueError(side+' 厂商反馈或保持目标超时')
            try:
                validate(s)
            except ValueError as exc:
                raise ValueError(f"{side} {exc}；速度 {s.get('velocity')}；力矩 {s.get('torque')}") from exc
            if s['motor_status'] != [1]*7 or s['grip_status'] != 1:
                raise ValueError(side+' 厂商驱动未就绪')
            arm.model.check(side, s['q'])
            arm.model.check(side, s['applied'])
            check_tracking(side, s['q'], s['applied'])
            if self.return_stage in ('calibration_settle', 'calibration_return'):
                # Bound lag during the autonomous return, including its starting target.
                if any(abs(q-ref) > .15 for q,ref in zip(s['q'], s['applied'], strict=True)):
                    raise ValueError(side+' 校准回位时与厂商目标偏差过大')
            if self.awaiting_ready_follow and self.calibrated:
                if any(abs(q-ref) > .03 for values in (s['q'], s['applied'])
                       for q,ref in zip(values, self.ready_targets[side], strict=True)):
                    raise ValueError(side+' 已偏离开机预备位，请重新校准')
            applied[side] = (list(s['applied']), self.grip_anchor(side,s))
        for side, arm in self.arms.items():
            arm.feedback, arm.armed = rows[side], True
        if not self.follow and self.plan is None:
            for side, arm in self.arms.items():
                arm.command, arm.finger_target = applied[side]
        if self.state == 'vendor_wait':
            for arm in self.arms.values():
                arm._fresh_stationary()
            if self.arms_only:
                now = time.monotonic()
                if self.grips_still_since is None:
                    self.grips_still_since = now
                if now-self.grips_still_since < .5:
                    self.note = '正在确认双臂与夹爪静止'
                    return
            self.state = 'holding'
            self.note = '厂商保持中，可在腰间校准，按下校准组合键后双臂将返回开机预备位'

    def tick(self, now, dt):
        try:
            self.read_factory()
            super().tick(now, dt)
        except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            self.grips_still_since = None
            for arm in self.arms.values():
                arm.feedback, arm.armed = None, False
            self.stop(str(exc))

    def tick_arms(self, now, dt):
        if self.follow:
            self.awaiting_ready_follow = False
        moving = self.follow and self.goal is not None
        returning = self.plan is not None
        if moving and not self.arms_only and any(a.feedback['applied_finger'] is None for a in self.arms.values()):
            # No controller motion or data frames until both actual grip targets
            # appear on CAN. The first trigger preserves the current opening.
            initial = {}
            for side, arm in self.arms.items():
                sample = arm.feedback
                width = sample['applied_finger']
                arm.finger_target = min(TRAVEL,max(0.,sample['finger'] if width is None else width))
                arm.command = list(sample['applied'])
                initial[side] = (*arm.command, arm.finger_target)
            if self.grip_request_at is None:
                self.transport.publish_grip(initial)
                self.grip_request_at = now
                self.note = '正在确认夹爪原位目标'
            elif now-self.grip_request_at >= 1.:
                raise ValueError('夹爪原位目标未在 CAN 上确认，请检查后重新校准')
            return
        if self.grip_request_at is not None:
            self.grip_request_at = None
            self.note = 'PICO 跟随已开启'
        if self.plan:
            reason = self.return_timing_error(now, dt, 1.0)
            if reason:
                raise ValueError(f'回位轨迹执行前中断：{reason}')
            commands = self.plan.step(dt, self.samples())
            if self.plan.phase == 'frozen':
                raise ValueError(self.plan.reason)
            for side, arm in self.arms.items():
                arm.command = list(commands[side])
                if self.return_stage == 'calibration_return' and any(
                    abs(q-ref) > .15 for q,ref in zip(arm.feedback['q'], arm.command, strict=True)
                ):
                    raise ValueError(side+' 校准回位跟踪误差过大')
            moving = True
            if self.plan.phase == 'holding':
                self.plan = None
                self.state = 'holding'
        if moving:
            for side, arm in self.arms.items():
                check_tracking(side, arm.feedback['q'], arm.command)
            targets = {s: (*a.command, a.finger_target) for s,a in self.arms.items()}
            if self.arms_only:
                self.transport.publish_arms({s:a.command for s,a in self.arms.items()})
                self.last_sent = dict(monotonic_ns=time.monotonic_ns(),
                                      targets={s:list(a.command) for s,a in self.arms.items()})
            elif returning:
                self.transport.publish_joints(targets)
            else:
                self.transport.publish(targets)

    def record_frame(self):
        if self.arms_only:
            return
        states, actions, reads, writes = [], [], [], []
        for arm in self.arms.values():
            s = arm.feedback
            if s['applied_finger'] is None:
                return
            states.extend([*s['q'], s['finger']])
            actions.extend([*s['applied'], s['applied_finger']])
            reads.append(s['read_ns'])
            writes.append(s['command_ns'])
        stamp = max(writes)
        if stamp > self.last_recorded:
            self.rec.frame(states, actions, [self.stamp, *reads, stamp])
            self.last_recorded = stamp

    def status(self):
        s = dict(super().status(), operator='vendor-headset', arms_only=self.arms_only)
        if self.arms_only:
            s['note'] = '仅双臂试运行 | '+s['note']
            s['collection'] = '仅双臂试运行，录制关闭'
        if self.last_stop:
            s['note'] += ' | 上次停止：'+self.last_stop
        return s
