"""Run on the miniPC. Paired supervisor using the existing L1 arm controllers.

A single thread owns both CAN handles. The field console renews the motion
lease. Losing that lease freezes the joint targets and keeps motor support.
"""
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

from driver import CanArm
from model import Model
from paired_pose import PairedPose, SIDES, check_tracking, validate
from server import Controller

ROOT = Path(__file__).resolve().parent
SOCK = Path(os.environ.get('XDG_RUNTIME_DIR', '/run/user/'+str(os.getuid()))) / 'l1-paired.sock'
OWNER = 'paired-field-console'


class StatusFrames:
    """Observe the same motor feedback packets consumed by the SDK adapter."""
    def __init__(self, frames):
        self.frames=frames
        self.latest={}

    def recv(self, size):
        data=self.frames.recv(size)
        if len(data)==72:
            motor=int.from_bytes(data[:4],sys.byteorder)-0x10
            if 1<=motor<=7 and data[4]==8 and data[8]&15==motor:
                angle=int.from_bytes(data[9:11],"big")*25/65535-12.5
                self.latest[motor]=(time.monotonic(),data[8]>>4,angle)
        return data

    def close(self):
        self.frames.close()


class VerifiedArm(CanArm):
    def __init__(self,side,root):
        super().__init__(side,root)
        self.frames=StatusFrames(self.frames)

    def read(self):
        sample=super().read()
        packets=self.frames.latest
        if len(packets)!=7 or any(time.monotonic()-v[0]>.25 for v in packets.values()):
            sample['fresh']=False
        else:
            sample['motor_status']=[packets[i][1] for i in range(1,8)]
            if any(abs(packets[i+1][2]-q)>.025 for i,q in enumerate(sample['q'])):
                sample['fresh']=False
        return sample


class Pair:
    def __init__(self, controllers):
        self.arms = controllers
        self.seq = 0
        self.plan = None
        self.state = 'idle'
        self.note = ''
        self.lease = 0.

    def send(self, arm_side, action, **args):
        self.seq += 1
        self.arms[arm_side]._handle(dict(client=OWNER, seq=self.seq, action=action, **args))

    def authorized(self, now):
        return now-self.lease <= .5

    def samples(self):
        return {side: arm.feedback for side, arm in self.arms.items()}

    def stop(self, reason):
        if self.plan:
            self.plan.freeze(reason)
        for arm in self.arms.values():
            if arm.armed:
                arm.pause(reason)
        self.state = 'paused' if any(a.armed for a in self.arms.values()) else 'idle'
        self.note = reason

    def command(self, action, now):
        if action == 'ping':
            self.lease = now
            return
        if action == 'pause':
            # Hiding the page also sends pause. Feedback stays connected until
            # takeover, and after a supported release there is no target to freeze.
            if any(arm.armed for arm in self.arms.values()):
                self.stop('现场暂停，冻结双臂目标')
            return
        if action == 'connect' and self.state == 'idle':
            for side in SIDES:
                self.send(side,'connect',side=side)
            self.state = 'connected'
            return
        if not self.authorized(now):
            raise ValueError('现场控制台未在线')
        if action == 'acquire' and self.state == 'connected':
            for side,arm in self.arms.items():
                arm._fresh_stationary()
                validate(arm.feedback)
                arm.model.check(side,arm.feedback['q'])
                if not arm.simulate and arm.feedback.get('motor_status')!=[0]*7:
                    raise ValueError(side+' 驱动未全部报告失能')
            try:
                for side in SIDES:
                    self.send(side,'enable',workspace_clear=True)
            except Exception:
                self.stop('接管未完全成功，保留已接管侧支撑')
                raise
            self.state = 'acquired'
            self.note = '双臂原位保持'
            return
        if action=='recover' and self.state=='paused':
            for side,arm in self.arms.items():
                arm._fresh_stationary()
                validate(arm.feedback)
                if not arm.armed or (not arm.simulate and arm.feedback.get('motor_status')!=[1]*7):
                    raise ValueError(side+' 尚未确认七轴使能，维持现场支撑')
                arm.model.check(side,arm.feedback['q'])
                check_tracking(side, arm.feedback['q'], arm.command)
                if arm.fault and max(abs(q-c) for q,c in zip(arm.feedback['q'],arm.command))>.02:
                    raise ValueError(side+' 目标偏差过大，维持现场支撑')
            for side,arm in self.arms.items():
                if arm.fault:
                    self.send(side,'recover',workspace_clear=True)
                else:
                    # Resume a paused, healthy arm without resetting its loaded hold target.
                    arm.pause('现场恢复原位保持')
            self.state='acquired'
            self.note='现场恢复原位保持，需重新选择动作'
            return
        if action in ('raise','park') and self.state in ('acquired','holding','paused','parked'):
            for arm in self.arms.values():
                if not arm.armed or arm.fault:
                    raise ValueError('需现场核对双侧驱动')
                arm._fresh_stationary()
                if not arm.simulate and arm.feedback.get('motor_status')!=[1]*7:
                    raise ValueError('驱动未全部确认使能')
            model = self.arms['left'].model
            goals = {s:model.rest(s) for s in SIDES} if action=='park' else getattr(self, 'ready_targets', None)
            held = {s:a.command[:] for s,a in self.arms.items()}
            self.plan = PairedPose(model,self.samples(),targets=goals,held=held)
            self.state = 'parking' if action=='park' else 'rising'
            self.note = ''
            return
        if action=='release-supported' and self.state in ('parked','paused','acquired'):
            pending = [s for s,a in self.arms.items() if a.armed]
            if not pending:
                raise ValueError('当前无通电保持')
            for s in pending:
                a=self.arms[s]
                a._fresh_stationary()
                validate(a.feedback)
                if max(map(abs,a.feedback['q']))>.12:
                    raise ValueError('须先返回有支撑的撤力位')
                if max(abs(x-y) for x,y in zip(a.feedback['q'],a.command))>.025:
                    raise ValueError('保持目标与反馈偏差过大')
            try:
                for side in pending:
                    self.send(side,'release_supported',support_confirmed=True)
            except Exception:
                self.stop('撤力未能同步启动，请保持现场支撑')
                raise
            self.state='releasing'
            return
        raise ValueError('当前阶段不接受该操作：'+self.state)

    def tick(self, now, dt):
        moving=self.state in ('rising','parking','releasing')
        if moving and (not self.authorized(now) or not 0<dt<=.1):
            self.stop('操作端或控制周期超时，冻结目标')
        # Validate both prior feedback sets before emitting the next small step.
        # Each existing controller then re-reads its bus and checks the proposed
        # target against fresh position, speed and torque before sending it.
        commands=None
        if self.state in ('rising','parking'):
            commands=self.plan.step(dt,self.samples())
            if self.plan.phase=='frozen':
                self.stop(self.plan.reason)
        for side,arm in self.arms.items():
            if commands is not None and self.state in ('rising','parking'):
                arm.command=list(commands[side])
            if self.authorized(now):
                arm.last_client=now
            before=arm.armed
            oldfault=arm.fault
            arm._tick(time.monotonic(), min(.03,max(.001,dt)))
            if (not arm.simulate and self.state in ('rising','parking','holding','parked')
                    and (arm.feedback or {}).get('motor_status')!=[1]*7):
                self.stop(side+' 电机使能或故障状态变化，双侧暂停')
            if before and arm.fault and (self.state!='paused' or arm.fault!=oldfault):
                self.stop(side+' '+arm.fault)
        if self.state in ('rising','parking') and self.plan.phase=='holding':
            self.state='holding' if self.state=='rising' else 'parked'
        if self.state=='releasing' and all(not a.armed for a in self.arms.values()):
            self.state='connected'
            self.note='双侧已发送失能命令'

    def status(self):
        return dict(phase=self.state,note=self.note,arms={s:dict(
            armed=a.armed, fault=a.fault, q=(a.feedback or {}).get('q'),
            fresh=(a.feedback or {}).get('fresh',False), motor_status=(a.feedback or {}).get('motor_status'), target=a.command)
            for s,a in self.arms.items()})


def serve(simulate=False, make_pair=None, endpoint=SOCK):
    lockpath=ROOT/'paired-sim.lock' if simulate else Path('/home/ROBOT_USER/robot-control/pc-teleop.lock')
    with lockpath.open('a') as lock, socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as sock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=str(endpoint)+('.sim' if simulate else '')
        Path(path).unlink(missing_ok=True)
        sock.bind(path)
        os.chmod(path,0o600)
        sock.setblocking(False)
        model=Model(ROOT/'robot-bimanual.urdf')
        pair = make_pair(model, simulate) if make_pair else Pair({
            s:Controller(model,simulate=simulate,driver_factory=None if simulate else VerifiedArm) for s in SIDES})
        running=True
        def halt(*_):
            nonlocal running
            if any(a.armed for a in pair.arms.values()):
                pair.stop('请求退出时仍在支撑，现场处理')
            else:
                running=False
        signal.signal(signal.SIGTERM,halt)
        signal.signal(signal.SIGINT,halt)
        last=time.monotonic()
        owner=None
        try:
            while running:
                now=time.monotonic()
                for _ in range(8):
                    try:
                        data,addr=sock.recvfrom(256)
                    except BlockingIOError:
                        break
                    try:
                        action=data.decode('ascii')
                        if action=='ping':
                            if owner!=addr and now-pair.lease<1:
                                raise ValueError('已有现场控制台')
                            owner=addr
                        elif action not in ('status','pause','connect','open-session') and addr!=owner:
                            raise ValueError('需要现场控制台')
                        if action!='status':
                            pair.command(action,now)
                        response=pair.status()
                    except Exception as exc:
                        response={'error':str(exc),**pair.status()}
                    try: sock.sendto(json.dumps(response,ensure_ascii=False).encode(),addr)
                    except OSError: pass
                at_tick=time.monotonic()
                try:
                    pair.tick(at_tick,at_tick-last)
                except Exception as exc:
                    pair.stop(str(exc))
                last=at_tick
                time.sleep(max(0.,.02-(time.monotonic()-now)))
        finally:
            if hasattr(pair, 'close'):
                pair.close()
            for arm in pair.arms.values():
                if not arm.armed and arm.driver: arm.driver.close()
            Path(path).unlink(missing_ok=True)


if __name__=='__main__':
    if sys.argv[1:] not in (['--real'],['--simulate']):
        raise SystemExit('指定 --simulate 或 --real；服务启动时不接管')
    serve(sys.argv[1]=='--simulate')
