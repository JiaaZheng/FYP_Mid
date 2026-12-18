"""One hardware owner from the single boot trajectory through PICO recording."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from paths import ENDPOINT, L1
from paired_can import serve
from paired_pose import PairedPose, validate
from service import Teleop


class Headset(Teleop):
    def __init__(self, model, simulate, dest, targets, automatic=False, reader=True, arms=None, worker_python=None):
        super().__init__(model, simulate, dest, reader=reader, arms=arms, worker_python=worker_python)
        if set(targets) != set(self.arms):
            raise ValueError('开机目标必须包含双臂')
        for side, target in targets.items():
            model.check(side, target)
        self.ready_targets = targets
        self.session_open = False
        self.return_stage = None
        self.return_deadline = 0.
        self.at_home_since = None
        self.boot = automatic
        self.boot_deadline = time.monotonic() + 12.
        self.stable_since = None
        self.released = False
        self.chord = None
        self.chord_since = 0.
        self.require_release = True

    def authorized(self, now):
        return not self.input_block_reason(now)

    def input_block_reason(self, now):
        if self.boot and now <= self.boot_deadline:
            return ''
        if not self.input_ok:
            return 'PICO 输入无效（input_ok=False）'
        age = now - self.last_input
        if age < 0:
            return f'PICO 帧时间晚于检查时刻，帧龄 {age*1000:+.3f} ms（下限 0 ms）'
        if not age <= .25:
            return f'PICO 帧龄异常 {age*1000:.3f} ms（上限 250 ms）'
        return ''

    def return_timing_error(self, now, dt, max_dt, deadline=None):
        reasons = []
        if deadline is not None and now > deadline:
            reasons.append(f'超过阶段截止时间 {(now-deadline)*1000:.3f} ms')
        if not 0 < dt <= max_dt:
            reasons.append(f'控制周期 dt={dt*1000:.3f} ms（要求 0 < dt ≤ {max_dt*1000:g} ms）')
        # A valid frame can arrive after the tick starts but before this check.
        blocked = self.input_block_reason(time.monotonic())
        if blocked:
            reasons.append(blocked)
        return '；'.join(reasons)

    def command(self, action, now):
        if action == 'open-session':
            self.session_open = True
        elif action != 'ping':
            raise ValueError('头显模式，请使用手柄操作')

    def stop(self, reason):
        if self.rec.pending and not self.rec.recording:
            self.rec.message = '本次确认已取消'
        self.return_stage = None
        self.boot = False
        self.require_release = True
        self.released = False
        self.chord = None
        self.calibrated = False
        super().stop(reason)

    def input_lost(self, reason=''):
        if self.rec.pending and not self.rec.recording:
            self.rec.message = '输入中断，本次确认已取消'
        self.return_stage = None
        self.released = False
        self.require_release = True
        self.chord = None
        if not self.boot and self.state in ('rising', 'parking', 'releasing'):
            self.stop(reason or '头显断流，已冻结目标')
        else:
            super().input_lost()

    def handle_key(self, key, now):
        if key == 'pause':
            self.stop('手柄暂停，保持当前目标')
            return
        if (self.rec.recording and not (key=='prepare' and self.state=='paused')) or self.rec.busy:
            raise ValueError('请先结束并保存本轮')
        if key == 'prepare':
            action = {'idle':'connect', 'connected':'acquire', 'paused':'recover',
                      'acquired':'raise', 'parked':'raise'}.get(self.state)
        elif key == 'park' and not self.follow:
            action = 'park'
        elif key == 'release' and self.state == 'parked':
            action = 'release-supported'
        else:
            action = None
        if action:
            super().command(action, now)
        else:
            raise ValueError('当前阶段不接受此手势')

    def accept(self, frame, now):
        if self.input_ok and now-self.last_input > .25:
            self.input_lost(f'接收前，距上一有效 PICO 帧 {(now-self.last_input)*1000:.3f} ms（上限 250 ms）')
            self.input_ok = False
        previous = self.rec.pending
        super().accept(frame, now)
        if self.rec.pending and previous is None:
            self.require_release = True
            self.released = False
            if self.rec.pending in ('start','save','discard'):
                self.return_stage = 'settle'
                self.return_deadline = now + 5.
                self.at_home_since = None
                self.rec.message = '正在准备初始姿态，等待到位后确认'

    def operator_frame(self, frame, now):
        self.lease = frame['ts']
        key = frame.get('system_key')
        if key == 'pause':
            if self.chord != key:
                self.handle_key(key, now)
            self.chord = key
            return True
        if self.boot or not self.session_open or self.return_stage:
            self.require_release = True
            return True
        if frame.get('released'):
            self.released = True
            self.require_release = False
            self.chord = None
        if self.require_release:
            return True
        if key:
            if self.chord != key:
                self.chord, self.chord_since = key, now
            if self.follow:
                self.invalidate()
                self.rec.lost()
            if self.released and key != 'reserved' and now-self.chord_since >= (3. if key=='release' else 1.5):
                self.released = False
                self.require_release = True
                try:
                    self.handle_key(key, now)
                except (ValueError, RuntimeError) as exc:
                    self.note = str(exc)
            return True
        if self.chord:
            self.require_release = True
            return True
        return False

    def advance_boot(self, now, dt):
        if now > self.boot_deadline:
            raise ValueError('开机准备超时')
        if self.state == 'idle':
            super().command('connect', now)
            return
        if self.state == 'holding':
            self.boot = False
            self.note = '预备位保持，请在腰间校准'
            return
        if self.state == 'rising':
            return
        if self.state not in ('connected', 'acquired'):
            raise ValueError('开机状态异常')
        enabled = int(self.state=='acquired')
        settled = 0 < dt <= .1
        for arm in self.arms.values():
            s = arm.feedback
            arm._fresh_stationary()
            validate(s)
            arm.model.check(arm.side, s['q'])
            if arm.fault:
                raise ValueError(arm.fault)
            # Wait briefly for enable acknowledgement. Never enable a drive already active.
            if not enabled and (s.get('motor_status') != [0]*7 or s.get('grip_status') != 0):
                raise ValueError('开机前驱动未全部报告失能')
            settled = settled and s.get('motor_status') == [enabled]*7 and s.get('grip_status') == enabled and max(map(abs,s['velocity'])) <= .03
        if not settled:
            self.stable_since = None
            return
        if self.stable_since is None:
            self.stable_since = now
        if now-self.stable_since < .5:
            return
        self.stable_since = None
        if self.state == 'connected':
            PairedPose(self.arms['left'].model, self.samples(), targets=self.ready_targets)
            super().command('acquire', now)
        else:
            super().command('raise', now)
            self.boot_deadline = now+self.plan.duration+7.

    def advance_episode_return(self, now, dt):
        calibrating = self.return_stage in ('calibration_settle', 'calibration_return')
        if not calibrating and not self.rec.pending:
            self.return_stage = None
            return
        reason = self.return_timing_error(now, dt, 1.0, self.return_deadline)
        if reason:
            stage = '等待静止或到位确认' if self.state != 'rising' else '轨迹执行'
            prefix = '校准回预备位' if calibrating else '数采回初始位'
            self.stop(f'{prefix}（{stage}）中断：{reason}')
            return
        if self.state == 'rising':
            return
        near = True
        for side, arm in self.arms.items():
            sample = arm.feedback
            validate(sample)
            if not arm.armed or arm.fault or sample.get('motor_status')!=[1]*7 or sample.get('grip_status')!=1:
                raise ValueError('驱动状态异常，取消录制确认')
            if max(map(abs,sample['velocity'])) > .03:
                self.at_home_since = None
                return
            near = near and all(abs(x-goal)<=.03 for values in (sample['q'],arm.command)
                                for x,goal in zip(values,self.ready_targets[side],strict=True))
        if near:
            if self.at_home_since is None:
                self.at_home_since = now
            if now-self.at_home_since >= .5:
                self.state = 'holding'
                self.return_stage = None
                self.require_release = True
                if calibrating:
                    self.neutral = False
                    self.calibrated = True
                    self.note = '已到开机预备位，校准完成，跟随关闭'
                    return
                label = {'start':'开始','save':'保存','discard':'丢弃'}[self.rec.pending]
                self.rec.message = '已到初始位，'+label+'待确认：左菜单＋右握把'
            return
        self.at_home_since = None
        if self.return_stage in ('settle', 'calibration_settle'):
            self.run_pair_command('raise',now)
            self.return_stage = 'calibration_return' if calibrating else 'return'
            self.return_deadline = now + self.plan.duration + 8.

    def tick(self, now, dt):
        if self.boot:
            try:
                self.advance_boot(now, dt)
            except Exception as exc:
                self.stop('自动抬臂已中止：'+str(exc))
        super().tick(now, dt)
        if self.return_stage:
            try:
                self.advance_episode_return(now,dt)
            except (ValueError,RuntimeError) as exc:
                self.stop(str(exc))

    def status(self):
        return dict(super().status(), operator='headset', boot=self.boot, pending=self.rec.pending,
                    session_open=self.session_open, episodes=self.rec.index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--simulate', action='store_true')
    args = parser.parse_args()
    # Use the machine's installed YAML parser, outside the real-time loop.
    code = "import yaml,json,sys; r=yaml.safe_load(open(sys.argv[1]))['robot']; print(json.dumps({s:r['init_joint_pos_'+s] for s in ('left','right')}))"
    targets = json.loads(subprocess.check_output(['/usr/bin/python3','-c',code,str(args.config)]))
    def make(model, sim):
        marker = ENDPOINT.parent/('sim-boot-attempt' if sim else 'boot-attempt')
        try:
            marker.touch(exist_ok=False)
            automatic = True
        except FileExistsError:
            automatic = False
        dest = L1/'datasets'/('l1_real_dry_run' if sim else 'l1_real')
        return Headset(model, sim, dest, targets, automatic=automatic)
    serve(args.simulate, make, ENDPOINT)


if __name__=='__main__':
    main()
