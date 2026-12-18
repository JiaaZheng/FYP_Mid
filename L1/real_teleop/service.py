import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from paths import ENDPOINT, HERE, L1
from capture import Capture
from hardware import RealHand, SimHand, TRAVEL
from paired_can import Controller, Pair, SIDES, serve
from paired_pose import check_tracking, validate
from ready_pose import sim_home


class Teleop(Pair):
    def __init__(self, model, simulate, dest, reader=True, arms=None, worker_python=None):
        if arms is None:
            arms = {s:Controller(model, simulate=simulate, driver_factory=SimHand if simulate else RealHand) for s in SIDES}
        super().__init__(arms)
        self.rec = Capture(dest)
        self.gen = 0
        self.follow = self.calibrated = False
        self.goal = None
        self.last_input = self.stamp = 0
        self.input_ok = False
        self.neutral = False
        self.seed = []
        self.sock = self.worker = None
        self.last_config = 0.
        self.ready_targets = {side: sim_home(side) for side in SIDES}
        self.check_acquired_pose = False
        self.ready_since = None
        if reader:
            self.sock, child = socket.socketpair(type=socket.SOCK_DGRAM)
            self.sock.setblocking(False)
            self.worker = subprocess.Popen([worker_python or sys.executable,str(HERE/'ik_worker.py'),str(child.fileno())],pass_fds=(child.fileno(),),start_new_session=True)
            child.close()

    def close(self):
        if self.worker:
            try:
                os.killpg(self.worker.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            self.worker.wait(timeout=3)
            self.sock.close()

    def invalidate(self):
        self.gen += 1
        self.follow = self.neutral = False
        self.goal = None
        self.last_config = 0.

    def stop(self, reason):
        self.invalidate()
        self.rec.lost()
        for arm in self.arms.values():
            if arm.armed and isinstance(arm.driver, RealHand) and arm.driver.last_sent is not None:
                arm.command = list(arm.driver.last_sent)
                arm.driver.finger_target = arm.driver.last_finger
        super().stop(reason)

    def command(self, action, now):
        if action=='acquire' and any((a.feedback or {}).get('grip_status')!=0 for a in self.arms.values()):
            raise ValueError('需确认两侧夹爪失能反馈')
        if action in ('raise','park','release-supported','recover','acquire','pause'):
            self.invalidate()
            self.rec.lost()
            self.calibrated = False
        self.run_pair_command(action, now)
        if action not in ('ping', 'connect'):
            self.check_acquired_pose = action == 'acquire'
            self.ready_since = None
        if action == 'acquire':
            self.note = '原位保持，正在核对预备位；未到位时可选择同步抬臂'

    def run_pair_command(self, action, now):
        super().command(action, now)
        if action in ('raise','park'):
            for leg in self.plan.plans.values():
                distance = max(abs(a-b) for a,b in zip(leg.start,leg.target))
                self.plan.duration = max(self.plan.duration,1.875*distance/.04)

    def operator_frame(self, frame, now):
        return False

    def calibrate(self, now):
        self.check_acquired_pose = False
        self.invalidate()
        self.calibrated = True
        self.rec.lost()
        self.note = '已原位校准，跟随关闭'

    def input_lost(self, reason=''):
        self.invalidate()
        self.rec.lost()

    def accept(self, f, now):
        if f['gen'] != self.gen:
            return
        age = now - f['ts']
        reason = ''
        if not f['valid']:
            reason = f.get('reject') or 'PICO 帧标记无效（valid=False）'
        elif not 0 <= age <= .20:
            reason = f'接收 PICO 帧龄 {age*1000:+.3f} ms（允许 0 至 200 ms）'
        elif self.stamp and f['stamp'] <= self.stamp:
            reason = f"PICO 时间戳未递增（本帧 {f['stamp']}，上一帧 {self.stamp}）"
        if reason:
            if self.input_ok or self.follow:
                self.input_lost(reason)
            self.input_ok = False
            self.stamp = f['stamp']
            return
        self.last_input, self.stamp, self.input_ok = f['ts'], f['stamp'], True
        if self.operator_frame(f, now):
            return
        keys = f['keys']
        allowed = self.state in ('holding','acquired','parked') and now-self.lease < .5 and all(
            a.armed and not a.fault and (a.feedback or {}).get('fresh') and
            a.feedback['motor_status']==[1]*7 and a.feedback['grip_status']==1 for a in self.arms.values())
        if not allowed:
            self.neutral = False
            self.rec.previous = tuple(keys[:3])
            return
        if not any(keys):
            self.neutral = True
        toggle = self.neutral and f['edges'][4] and not keys[3]
        calibrate = self.neutral and f['edges'][3] and not keys[4]
        if calibrate:
            self.calibrate(now)
            return
        if not self.calibrated:
            return
        before = self.rec.pending
        enabling = toggle and (before=='start' or (before is None and not self.follow))
        if enabling:
            for side,arm in self.arms.items():
                arm._fresh_stationary()
                validate(arm.feedback)
                arm.model.check(side,arm.feedback['q'])
                check_tracking(side, arm.feedback['q'], arm.command)
        confirmed = self.rec.buttons(keys[:3],toggle,True)
        if self.rec.pending and not before:
            self.invalidate()
            return
        if toggle:
            if self.rec.pending:
                return
            start = (confirmed and before=='start') or (not confirmed and not self.follow)
            self.invalidate()
            if start:
                # Neutral controllers must preserve the commands already supporting the load.
                self.seed = [[a.command[:],a.driver.finger_target] for a in self.arms.values()]
                self.follow = True
                self.note = 'PICO 跟随已开启'
            else:
                self.rec.segment = True
                self.note = 'PICO 跟随关闭，原位保持'
            return
        if self.follow and not self.rec.pending and 'goal' in f:
            self.goal = f['goal']

    def check_ready_hold(self, now, dt):
        if self.state != 'acquired' or now-self.lease > .5 or not 0 < dt <= .1:
            self.ready_since = None
            return
        for side, arm in self.arms.items():
            sample = arm.feedback
            try:
                arm._fresh_stationary()
                validate(sample)
                arm.model.check(side, sample['q'])
            except ValueError:
                self.ready_since = None
                return
            target = self.ready_targets[side]
            if (not arm.armed or arm.fault or sample.get('motor_status') != [1]*7
                    or sample.get('grip_status') != 1 or max(map(abs, sample['velocity'])) > .03
                    or any(abs(q-ref) > .03 for values in (sample['q'], arm.command)
                           for q,ref in zip(values, target, strict=True))):
                self.ready_since = None
                return
        if self.ready_since is None:
            self.ready_since = now
        elif now-self.ready_since >= .5:
            self.check_acquired_pose = False
            self.state = 'holding'
            self.note = '已在预备位，保留当前保持目标，可以校准'

    def finger_goal(self, side, sample, current, requested):
        if abs(current-sample['finger']) > .2:
            raise ValueError(side+' 夹爪跟踪偏差过大')
        return min(sample['finger']+.2,max(sample['finger']-.2,requested))

    def tick(self, now, dt):
        if self.sock:
            for _ in range(8):
                try:
                    f = json.loads(self.sock.recv(16384))
                except BlockingIOError:
                    break
                self.accept(f,time.monotonic())
        if self.input_ok and now-self.last_input > .25:
            self.input_ok = False
            self.input_lost(f'本轮未收到新有效 PICO 帧，帧龄 {(now-self.last_input)*1000:.3f} ms（上限 250 ms）')
            self.note = 'PICO 输入超时，重新启用后继续'
        if self.follow and (now-self.lease>.5 or not 0<dt<=.1 or self.rec.failed):
            self.stop('操作端、控制周期或录制异常，保持目标')
        if self.sock and now-self.last_config>=.04:
            try:
                self.sock.send(json.dumps(dict(gen=self.gen,follow=self.follow,seed=self.seed)).encode())
                self.last_config = now
            except BlockingIOError:
                pass
        moving = self.follow and self.goal is not None
        if moving:
            proposals = []
            for side, goal in zip(SIDES,self.goal,strict=True):
                arm = self.arms[side]
                s = arm.feedback
                validate(s)
                speed = max(map(abs,s['velocity']))
                if speed > 10.0:
                    raise ValueError(f'{side} 实测速度超限 {speed:.3f} rad/s（跟随上限 10.0）')
                if (not arm.armed or arm.fault or s['grip_status']!=1 or s['motor_status']!=[1]*7
                        or not 0 < dt <= .1
                        or len(goal)!=8 or not all(map(math.isfinite,goal)) or not 0<=goal[-1]<=TRAVEL+.0002):
                    raise ValueError(side+' 反馈或目标异常')
                def advance(start, end, rate):
                    return start+max(-rate*dt,min(rate*dt,end-start))
                joint_rate = 10.0 if getattr(self, "arms_only", False) else 10.0
                q = [advance(c,g,joint_rate) for c,g in zip(arm.command,goal[:7])]
                arm.model.check(side,q)
                current = arm.driver.finger_target
                finger_goal = self.finger_goal(side,s,current,goal[-1])
                proposals.append((q,advance(current,finger_goal,.2)))
            for arm,(q,finger) in zip(self.arms.values(),proposals):
                arm.command,arm.driver.finger_target = q,finger
        self.tick_arms(now,dt)
        if self.check_acquired_pose:
            self.check_ready_hold(now, dt)
        if moving and self.follow and all(not a.fault and a.feedback['fresh'] and a.armed for a in self.arms.values()):
            self.record_frame()

    def record_frame(self):
        q,act,clocks = [],[],[self.stamp]
        for arm in self.arms.values():
            q.extend([*arm.feedback['q'],arm.feedback['finger']])
            act.extend([*arm.command,arm.driver.finger_target])
            clocks.append(arm.feedback['read_ns'])
        self.rec.frame(q,act,[*clocks,time.monotonic_ns()])

    def tick_arms(self, now, dt):
        super().tick(now, dt)

    def status(self):
        status = super().status()
        reasons = []
        for side, arm in self.arms.items():
            s = arm.feedback or {}
            status['arms'][side].update(finger_m=s.get('finger'), grip_status=s.get('grip_status'))
            if self.state == 'connected':
                label = '左臂' if side=='left' else '右臂'
                try:
                    arm._fresh_stationary()
                    validate(s)
                    arm.model.check(side,s['q'])
                    if s.get('motor_status') != [0]*7 or s.get('grip_status') != 0:
                        raise ValueError('驱动未全部报告失能')
                except ValueError as exc:
                    reasons.append(label+' '+str(exc))
        return dict(status,takeover_blocked=reasons,pico=self.input_ok,follow=self.follow,calibrated=self.calibrated,
                    collection=self.rec.message,frames=self.rec.count,recording=self.rec.recording and self.follow)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--simulate',action='store_true')
    args = parser.parse_args()
    dest = L1/'datasets'/('l1_real_dry_run' if args.simulate else 'l1_real')
    serve(args.simulate,lambda model,sim: Teleop(model,sim,dest),ENDPOINT)


if __name__=='__main__':
    main()
