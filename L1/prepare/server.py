#!/usr/bin/env python3
"""Local browser control for L1: explicit current-pose enable, bounded joint jog.

All CAN I/O belongs to one control thread. Start-up is idle with no motor access.
Use --simulate to exercise the entire HTTP/UI path without loading the SDK.
"""
import argparse
try:
    import fcntl
except ImportError:  # Local simulation also works on Windows.
    fcntl=None
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import queue
import re
import secrets
import signal
import threading
import time
from urllib.parse import urlsplit

from driver import CAN, EFFORT, CanArm, SimArm
from model import Model, blend
from library import Library, MAX_FRAMES
from session_control import SessionControl
from ready_pose import ReadyMotion, sim_home

APP_VERSION='0.2.2'


def other_writers():
    import os
    matches=[]
    names=('hardware_node.py','ros2_control_node','xarm_unilateral_control','right_arm_forward.py','right_arm_lower.py','/send_data')
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid(): continue
        try: argv=(p/'cmdline').read_bytes().split(b'\0')
        except OSError: continue
        if any(any(name in a.decode(errors='replace') for name in names) for a in argv[:3]):
            matches.append(int(p.name))
    return matches


class Controller(SessionControl):
    def __init__(self,model,simulate=False,sdk_root='/home/ROBOT_USER/x_air',driver_factory=None,library=None):
        self.model=model
        self.simulate=simulate
        self.sdk_root=sdk_root
        self.factory=driver_factory or (SimArm if simulate else CanArm)
        self.library=library or Library(model)
        self.preview=None
        self.recording=None
        self.studio_note='本地姿态与录制功能仅在模拟模式开放'
        self.lock=threading.Lock()
        self.requests=queue.Queue(maxsize=32)
        self.quit=threading.Event()
        self.driver=None
        self.side='right'
        self.phase='idle'
        self.takeover_q=None
        self.prepared_target=None
        self.ready_motion=None
        self.ready_tick=None
        self.armed=False
        self.owner=None
        self.sequences={}
        self.last_client=0.
        self.jog_until=0.
        self.gesture=None
        self.revoked_gesture=None
        self.axis=None
        self.speed=0.
        self.velocity=[0.]*7
        self.command=None
        self.feedback=None
        self.feedback_at=0.
        self.note='未连接；未发送使能指令'
        self.fault=None
        self.fault_details=None
        self.motion=None
        self.release_started=None
        self.last_owner_check=0.
        self.snapshot={}
        self._publish()
        self.thread=threading.Thread(target=self.run,name='l1-control',daemon=True)

    def start(self): self.thread.start()

    def rpc(self,data,timeout=6.):
        req={'data':data,'done':threading.Event(),'expires':time.monotonic()+1.0}
        try: self.requests.put_nowait(req)
        except queue.Full: raise ValueError('请求过多，请先停止输入')
        if not req['done'].wait(timeout): raise ValueError('控制线程未响应；请停止输入并检查现场')
        if 'error' in req: raise ValueError(req['error'])
        return req.get('result',{'ok':True})

    def state(self):
        with self.lock: return dict(self.snapshot)

    def _publish(self):
        feedback=self.feedback or {'q':None,'velocity':None,'torque':None,'fresh':False}
        valid=all(feedback.get(k) and len(feedback[k])==7 and all(math.isfinite(v) for v in feedback[k]) for k in ('q','velocity','torque'))
        if not valid: feedback={'q':None,'velocity':None,'torque':None,'fresh':False}
        pose=self.model.pose(self.side,feedback['q']) if valid else None
        target_pose=self.model.pose(self.side,self.command) if self.command else None
        value={'app_version':APP_VERSION,'mode':'simulation' if self.simulate else 'robot','side':self.side,'can':CAN[self.side],
               'phase':self.phase,'armed':self.armed,'owner':self.owner,
               'positions':feedback['q'],'velocities':feedback['velocity'],'torques':feedback['torque'],
               'feedback_fresh':feedback['fresh'] and time.monotonic()-self.feedback_at<.3,
               'command':self.command,'limits':self.model.limits[self.side],
               'pose':pose,'target_pose':target_pose,'note':self.note,'fault':self.fault,
               'fault_details':self.fault_details,
               'release_progress':(max(0.,min(1.,(time.monotonic()-self.release_started)/3.))
                                   if self.phase=='releasing' and self.release_started is not None else None),
               'moving_axis':self.axis,'server_time':time.time(),
               'preview':self.preview,'studio_enabled':self.simulate,
               'library_revision':self.library.revision,'studio_note':self.studio_note,
               'recording':({'name':self.recording['name'],'count':len(self.recording['frames']),
                             'elapsed_s':max(0,time.monotonic()-self.recording['started'])} if self.recording else None),
               'client_age':time.monotonic()-self.last_client if self.owner else None}
        if self.prepared_target is not None:
            if (not self.armed or self.phase!='holding' or self.fault or not value['feedback_fresh']
                    or max(abs(a-b) for a,b in zip(feedback['q'],self.prepared_target))>.02
                    or max(map(abs,feedback['velocity']))>.03):
                self.prepared_target=None
        value['at_prepared_pose']=self.prepared_target is not None
        with self.lock: self.snapshot=value

    def pause(self,note='已停止点动，保持电机支撑'):
        if not self.armed and note=='已停止点动，保持电机支撑':
            note='未接管；未保持电机支撑' if self.driver else '未连接；未发送使能指令'
        self.prepared_target=None
        self.ready_motion=None
        self.ready_tick=None
        if self.gesture: self.revoked_gesture=self.gesture
        self.gesture=None
        self.axis=None
        self.speed=0.
        self.jog_until=0.
        self.velocity=[0.]*7
        self.motion=None
        self.release_started=None
        if self.armed and not self.fault: self.phase='holding'
        self.note=note

    def _fresh_stationary(self):
        if not self.feedback or not self.feedback['fresh'] or time.monotonic()-self.feedback_at>.25:
            raise ValueError('七轴反馈不新鲜')
        if not all(len(self.feedback[k])==7 and all(math.isfinite(v) for v in self.feedback[k]) for k in ('q','velocity','torque')):
            raise ValueError('反馈包含无效数值')
        if max(abs(v) for v in self.feedback['velocity'])>.05:
            raise ValueError('机械臂尚未静止')

    def _handle(self,data):
        action=data.get('action')
        client=data.get('client')
        if not isinstance(client,str) or not 8<=len(client)<=100: raise ValueError('无效客户端')
        if action=='pause':
            # Any local page may stop motion; it cannot drop motor support.
            self.pause()
            if client==self.owner:
                seq=data.get('seq')
                if type(seq) is int: self.sequences[client]=max(self.sequences.get(client,-1),seq)
            return
        seq=data.get('seq')
        if type(seq) is not int or seq<=self.sequences.get(client,-1): raise ValueError('已忽略过期输入')
        if action=='reclaim_owner':
            return self._reclaim_owner(data,client,seq)
        if self.owner and client!=self.owner: raise ValueError('另一页面持有控制权')
        self.sequences[client]=seq
        self.last_client=time.monotonic()
        if isinstance(action,str) and action.startswith('studio_'):
            return self._studio_action(action,data)
        if action=='connect':
            if self.armed: raise ValueError('先缓慢落臂并失能，再切换连接')
            side=data.get('side','right')
            if side not in CAN: raise ValueError('手臂必须为 left 或 right')
            if not self.simulate and other_writers(): raise ValueError('存在其他机械臂控制器，请先处理控制权')
            if self.driver: self.driver.close()
            self.driver=None
            self.phase='connecting'
            self.side=side
            self.feedback=None
            self.preview=None
            self.command=None
            self.owner=None
            self.fault=None
            self._publish()
            try:
                self.driver=self.factory(side,self.sdk_root)
                deadline=time.monotonic()+2
                while time.monotonic()<deadline:
                    self.feedback=self.driver.read()
                    if self.feedback['fresh']: break
                    time.sleep(.01)
                if not self.feedback['fresh']: raise ValueError('未收到全部七轴反馈')
                self.feedback_at=time.monotonic()
                self.phase='connected'
                self.note='反馈已连接；尚未发送使能指令'
            except BaseException:
                if self.driver: self.driver.close()
                self.driver=None
                self.phase='idle'
                raise
            return
        if action=='enable':
            if self.armed: raise ValueError('已经接管')
            if not self.driver: raise ValueError('先连接反馈')
            if data.get('workspace_clear') is not True: raise ValueError('请先确认工作区域与现场急停条件')
            if not self.simulate and other_writers(): raise ValueError('存在其他机械臂写入者')
            self._fresh_stationary()
            q=self.feedback['q'][:]
            self.model.check(self.side,q)
            self.command=q
            self.takeover_q=q[:]
            # Mark ownership before enable: a partial SDK failure must keep the
            # process alive and report a fault rather than dropping support.
            self.owner=client
            self.armed=True
            self.fault=None
            self.phase='holding'
            try: self.driver.enable(q)
            except Exception as exc:
                self._latch_fault(exc)
                self.phase='fault_holding'
                self.note='接管期间 SDK 返回错误，保留目标；请现场检查'
                raise
            self.note='已按实测角度接管；松键停止运动，电机继续支撑'
            return
        if not self.armed or not self.driver: raise ValueError('尚未接管机械臂')
        if action=='heartbeat':
            return  # Renew ownership only; never extend a held jog gesture.
        if self.phase=='preparing' and action not in ('heartbeat','pause'):
            raise ValueError('姿态过渡中，请先停止并保持')
        if action in ('prepare_home','return_takeover'):
            if self.fault or self.phase!='holding' or data.get('side')!=self.side:
                raise ValueError('需由当前页面接管并保持所选手臂')
            self._fresh_stationary()
            measured=self.feedback['q'][:]
            if max(abs(a-b) for a,b in zip(self.command,measured))>.02:
                raise ValueError('实测角与保持目标偏差过大')
            target=sim_home(self.side) if action=='prepare_home' else self.takeover_q
            motion=ReadyMotion(self.model,self.side,measured,target)
            self.pause()
            motion.is_home = action=='prepare_home'
            self.ready_motion=motion
            self.ready_tick=time.monotonic()
            self.phase='preparing'
            self.note=f'正在过渡，计划 {motion.duration:.1f} 秒，停止键可随时保持'
            return
        if action=='release_supported':
            return self._release_supported(data)
        if action=='recover':
            if data.get('workspace_clear') is not True: raise ValueError('先确认现场条件')
            self._fresh_stationary()
            self.model.check(self.side,self.feedback['q'])
            if any(abs(t)>.9*limit for t,limit in zip(self.feedback['torque'],EFFORT)):
                raise ValueError('力矩仍然异常')
            if max(abs(q-c) for q,c in zip(self.feedback['q'],self.command))>.20:
                raise ValueError('偏差过大，需要现场支撑检查')
            self.pause()
            self.command=self.feedback['q'][:]
            self.fault=None
            self.phase='holding'
            self.note='已重新同步静止实测姿态；需重新按键后才会点动'
            return
        if action=='input':
            if self.fault: raise ValueError('故障保持中；请先检查反馈与现场')
            axis=data.get('axis')
            direction=data.get('direction',0)
            speed=data.get('speed',.02)
            if type(speed) not in (int,float) or not math.isfinite(speed) or not .005<=speed<=.08:
                raise ValueError('角速度必须在 0.005～0.08 rad/s')
            if axis is not None and (type(axis) is not int or not 0<=axis<7): raise ValueError('无效关节')
            if type(direction) is not int or direction not in (-1,0,1): raise ValueError('无效方向')
            gesture=data.get('gesture')
            if direction and data.get('deadman') is True:
                if not isinstance(gesture,str) or not 8<=len(gesture)<=100: raise ValueError('需要新的按键或鼠标按下事件')
                if gesture==self.revoked_gesture: raise ValueError('连接或操作已中止，请松开后重新按键')
            if self.phase in ('lowering','settling','releasing','pose_playback'):
                if direction: raise ValueError('落臂途中请先停止，再点动')
                return  # Owner heartbeat only, never overwrite the trajectory.
            self.axis=axis if data.get('deadman') is True and direction else None
            if self.axis is not None: self.gesture=gesture
            self.speed=speed*direction if self.axis is not None else 0.
            self.jog_until=time.monotonic()+.30
            return
        if action=='lower':
            if self.fault: raise ValueError('故障保持中，不能自动落臂')
            self._fresh_stationary()
            self.pause()
            self.motion=self.model.lower_plan(self.side,self.command)
            self.motion['started']=time.monotonic()
            self.phase='lowering'
            self.note='正在缓慢落臂；完成稳定检查后逐步撤去支撑并失能'
            return
        if action=='release':
            self._fresh_stationary()
            if max(abs(q) for q in self.feedback['q'])>.12:
                raise ValueError('手臂尚未自然下垂，请先使用缓慢落臂')
            if self.fault: raise ValueError('故障保持中，不能自动撤去支撑')
            self.pause()
            self.phase='releasing'
            self.release_started=time.monotonic()
            self.note='正在逐步撤去支撑'
            return
        raise ValueError('未知操作')

    def _studio_action(self,action,data):
        if not self.simulate: raise ValueError('新增姿态、录制与回放功能仅在本地模拟模式开放')
        if action=='studio_import':
            count=self.library.merge(data.get('bundle'))
            self.studio_note=f'已导入 {count} 项资料，未发送运动指令'
            return
        if action=='studio_delete':
            self.library.delete(data.get('id'))
            self.studio_note='已删除资料'
            return
        if action=='studio_save_pose':
            self._fresh_stationary()
            self.library.add('pose',name=data.get('name'),side=self.side,q=self.feedback['q'])
            self.studio_note='当前实测姿态已保存到本地'
            return
        if action in ('studio_save_edited','studio_preview_edited'):
            item=self.library._item({'name':data.get('name','编辑姿态'),'side':self.side,'q':data.get('q')},'pose')
            if action=='studio_save_edited':
                self.library.add('pose',name=item['name'],side=self.side,q=item['q'])
                self.studio_note='编辑姿态已保存；未发送运动指令'
            else:
                self.preview={'name':item['name'],'q':item['q'],'pose':self.model.check(self.side,item['q'])}
                self.studio_note='紫色虚线仅预览，不改变当前关节目标'
            return
        if action in ('studio_preview_pose','studio_play_pose'):
            item=self.library.get(data.get('id'))
            if item['kind']!='pose' or item['side']!=self.side: raise ValueError('请先连接与姿态一致的手臂')
            self.preview={'name':item['name'],'q':item['q'],'pose':self.model.check(self.side,item['q'])}
            if action=='studio_preview_pose':
                self.studio_note='紫色虚线仅预览，不改变当前关节目标'
                return
            if not self.armed or self.fault: raise ValueError('先接管模拟机械臂并排除故障')
            self._fresh_stationary()
            plan=self.model.pose_plan(self.side,self.command,item['q'])
            self.pause()
            self.motion={**plan,'started':time.monotonic()}
            self.phase='pose_playback'
            self.note='正在模拟执行已保存姿态；Space 可随时停止'
            return
        if action=='studio_record_start':
            if not self.armed or self.fault or not self.feedback or not self.feedback['fresh']:
                raise ValueError('先接管模拟机械臂并确认反馈正常')
            if self.recording: raise ValueError('正在录制，请先停止保存')
            # Validate name before any recording state is changed.
            self.library._item({'name':data.get('name'),'side':self.side,'q':self.feedback['q']},'pose')
            self.recording={'name':data['name'],'side':self.side,'started':time.monotonic(),
                            'last_sample':0.,'frames':[]}
            self.studio_note='正在以最多 20 Hz 录制本地模拟反馈与指令'
            return
        if action=='studio_record_stop':
            if not self.recording: raise ValueError('当前没有正在进行的录制')
            self._finish_recording('manual')
            return
        if action=='studio_export_draft':
            if not self.recording or not self.recording['frames']: raise ValueError('没有可导出的录制草稿')
            r=self.recording
            return {'bundle':{'format':'vlai-l1-studio','version':1,'units':'rad','poses':[],
                              'recordings':[{'name':r['name'],'side':r['side'],'frames':r['frames'][:]}]}}
        raise ValueError('未知本地开发操作')

    def _finish_recording(self,reason):
        recording=self.recording
        if not recording: return
        if recording['frames']:
            self.library.add('recording',name=recording['name'],side=recording['side'],
                             frames=recording['frames'],stop_reason=reason)
            self.recording=None
            self.studio_note=f'录制已保存，共 {len(recording["frames"])} 帧（{reason}）'
        else:
            self.recording=None
            self.studio_note='未获得录制帧，已取消'

    def _record_tick(self,now):
        recording=self.recording
        if not recording: return
        if recording.get('save_failed'): return
        if not self.armed or self.fault or now-self.last_client>.6:
            self._finish_recording('stopped_or_disconnected')
            return
        if now-recording['started']>=120 or len(recording['frames'])>=MAX_FRAMES:
            self._finish_recording('time_limit')
            return
        if now-recording['last_sample']<.05 or not self.feedback or not self.feedback['fresh']: return
        f=self.feedback
        if not all(math.isfinite(v) for k in ('q','velocity','torque') for v in f[k]): return
        if not recording['frames']: recording['started']=now
        timestamp=now-recording['started']
        recording['frames'].append({'t':timestamp,'q':f['q'][:],'command':self.command[:],
                                    'velocity':f['velocity'][:],'torque':f['torque'][:]})
        recording['last_sample']=now

    def _tick(self,now,dt):
        if not self.driver: return
        try:
            feedback=self.driver.read()
            if feedback['fresh']: self.feedback_at=now
            self.feedback=feedback
            if not self.armed: return
            if now-self.last_owner_check>1:
                self.last_owner_check=now
                if not self.simulate and other_writers(): raise RuntimeError('检测到其他机械臂控制器')
            if not feedback['fresh']: raise RuntimeError('七轴反馈超时，已冻结目标')
            if not all(math.isfinite(v) for key in ('q','velocity','torque') for v in feedback[key]):
                raise RuntimeError('反馈含无效数值')
            if max(abs(v) for v in feedback['velocity'])>.70: raise RuntimeError('实测角速度超限')
            if any(abs(t)>.9*limit for t,limit in zip(feedback['torque'],EFFORT)):
                raise RuntimeError('实测力矩超限')
            if max(abs(q-c) for q,c in zip(feedback['q'],self.command))>.15:
                raise RuntimeError('关节跟踪误差超限')
            if self.fault:
                self.driver.send(self.command)
                return
            if now-self.last_client>.6:
                self.pause('操作连接中断；收尾或运动已暂停，仍在支撑，尚未释放；可恢复本页控制')
            if self.phase=='preparing':
                elapsed=now-self.ready_tick
                self.ready_tick=now
                proposed,done=self.ready_motion.step(max(1e-6,elapsed),feedback['q'],feedback['velocity'])
                self.model.check(self.side,proposed)
                self.command=proposed
                if done:
                    prepared=self.ready_motion.target if self.ready_motion.is_home else None
                    self.pause('已到达目标且实测稳定，保持支撑')
                    self.prepared_target=prepared
            elif self.phase=='pose_playback':
                fraction=(now-self.motion['started'])/self.motion['duration']
                proposed=blend(self.motion['start'],self.motion['target'],fraction)
                self.model.check(self.side,proposed)
                self.command=proposed
                if fraction>=1:
                    self.motion=None
                    self.phase='holding'
                    self.note='模拟姿态执行完成；仍保持支撑'
            elif self.phase=='lowering':
                u=(now-self.motion['started'])/self.motion['duration']
                proposed=blend(self.motion['start'],self.motion['target'],u)
                self.model.check(self.side,proposed)
                self.command=proposed
                if u>=1:
                    self.phase='settling'
                    self.motion['deadline']=now+8
                    self.motion['settled']=None
            elif self.phase=='settling':
                near=max(abs(q) for q in feedback['q'])<.12 and max(abs(v) for v in feedback['velocity'])<.05
                self.motion['settled']=(self.motion['settled'] or now) if near else None
                if self.motion['settled'] and now-self.motion['settled']>=1:
                    self.phase='releasing'
                    self.release_started=now
                elif now>self.motion['deadline']: raise RuntimeError('落臂未稳定，保留支撑')
            elif self.phase=='releasing':
                if max(abs(q) for q in feedback['q'])>.12 or max(abs(v) for v in feedback['velocity'])>.05:
                    raise RuntimeError('撤去支撑时位置或速度异常')
                fraction=min(1.,(now-self.release_started)/3.)
                smooth=10*fraction**3-15*fraction**4+6*fraction**5
                self.driver.send(self.command,1-smooth)
                if fraction>=1:
                    self.driver.disable()
                    self.armed=False
                    self.owner=None
                    self.phase='connected'
                    self.velocity=[0.]*7
                    self.motion=None
                    self.release_started=None
                    self.note='已发送失能命令并释放控制权；可再次接管或切换手臂，反馈连接保留'
                return
            else:
                desired=[0.]*7
                if now<self.jog_until and self.axis is not None: desired[self.axis]=self.speed
                proposed=self.command[:]
                for i in range(7):
                    delta=max(-.2*dt,min(.2*dt,desired[i]-self.velocity[i]))
                    self.velocity[i]+=delta
                    proposed[i]+=self.velocity[i]*dt
                    lo,hi=self.model.limits[self.side][i]
                    proposed[i]=max(lo,min(hi,proposed[i]))
                try: self.model.check(self.side,proposed)
                except ValueError as exc:
                    self.pause(str(exc)+'；目标已冻结')
                else:
                    self.command=proposed
                    self.phase='jogging' if any(abs(v)>1e-6 for v in self.velocity) else 'holding'
            self.driver.send(self.command)
        except Exception as exc:
            if self.fault is None: self._latch_fault(exc)
            self.pause('故障保持：仍在支撑，尚未释放；请检查现场，可靠托住后可尝试撤力失能')
            self.phase='fault_holding' if self.armed else 'feedback_error'
            if self.armed and self.command:
                try: self.driver.send(self.command)
                except Exception: pass

    def _latch_fault(self,exc):
        def clean(vector):
            if not isinstance(vector,(list,tuple)): return None
            return [v if type(v) in (int,float) and math.isfinite(v) else None for v in vector]
        feedback=self.feedback or {}
        self.fault=str(exc)
        self.fault_details={'time':time.time(),'message':self.fault,'side':self.side,
            'phase_before_stop':self.phase,'selected_joint':self.axis+1 if self.axis is not None else None,
            'positions':clean(feedback.get('q')),'velocities':clean(feedback.get('velocity')),
            'torques':clean(feedback.get('torque')),'command':clean(self.command)}
        print(json.dumps({'event':'fault',**self.fault_details},ensure_ascii=False,allow_nan=False),flush=True)

    def run(self):
        previous=time.monotonic()
        previous_phase=None
        while not self.quit.is_set():
            tick=time.monotonic()
            for _ in range(8):
                try: req=self.requests.get_nowait()
                except queue.Empty: break
                try:
                    if time.monotonic()>req['expires']: raise ValueError('请求已过期，未执行')
                    result=self._handle(req['data'])
                    if result is not None: req['result']=result
                except Exception as exc:
                    req['error']=str(exc)
                finally:
                    self._publish()
                    req['done'].set()
            self._tick(time.monotonic(),min(.03,max(.001,tick-previous)))
            try: self._record_tick(time.monotonic())
            except Exception as exc:
                # Storage failure must never terminate the controller or disable.
                self.pause('录制保存失败；运动已停止，仍保持支撑')
                if self.recording: self.recording['save_failed']=True
                self.studio_note=str(exc)+'；请导出录制草稿后释放存储空间'
            previous=tick
            self._publish()
            if self.phase!=previous_phase:
                print(json.dumps({'event':'phase','time':time.time(),'side':self.side,
                                  'phase':self.phase,'armed':self.armed,'fault':self.fault},ensure_ascii=False),flush=True)
                previous_phase=self.phase
            time.sleep(max(0,.01-(time.monotonic()-tick)))
        if self.driver: self.driver.close()

    def close(self):
        if self.state()['armed']: raise ValueError('仍在支撑机械臂，请先落臂并失能')
        self.quit.set()
        self.thread.join(3)


def handler(controller,token,port):
    page=Path(__file__).with_name('index.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,fmt,*args): pass
        def host_ok(self):
            return bool(re.fullmatch(r'(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?',self.headers.get('Host','')))
        def reply(self,code,content,mime='application/json; charset=utf-8'):
            if not isinstance(content,bytes): content=json.dumps(content,ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(content)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(content)
        def do_GET(self):
            if not self.host_ok(): return self.reply(403,{'error':'Host 不允许'})
            path=urlsplit(self.path).path
            if path=='/': return self.reply(200,page,'text/html; charset=utf-8')
            if path=='/api/state': return self.reply(200,{**controller.state(),'token':token})
            if path=='/api/model': return self.reply(200,{'chains':controller.model.chains,'limits':controller.model.limits})
            if path=='/studio.js': return self.reply(200,Path(__file__).with_name('studio.js').read_bytes(),'text/javascript; charset=utf-8')
            if path=='/examples/offline-demo.json': return self.reply(200,Path(__file__).with_name('examples').joinpath('offline-demo.json').read_bytes())
            if path=='/api/library': return self.reply(200,controller.library.summary())
            if path=='/api/library/export': return self.reply(200,controller.library.export())
            if path.startswith('/api/library/item/'):
                try: return self.reply(200,controller.library.get(path.rsplit('/',1)[1]))
                except ValueError as exc: return self.reply(404,{'error':str(exc)})
            self.reply(404,{'error':'Not found'})
        def do_POST(self):
            if not self.host_ok() or self.headers.get('X-L1-Token')!=token:
                return self.reply(403,{'error':'未授权请求'})
            origin=self.headers.get('Origin')
            if origin and origin!=f'http://{self.headers.get("Host")}':
                return self.reply(403,{'error':'跨来源请求不允许'})
            if self.path!='/api/control': return self.reply(404,{'error':'Not found'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=4*1024*1024: raise ValueError('请求体大小无效')
                data=json.loads(self.rfile.read(size))
                if not isinstance(data,dict): raise ValueError('请求必须为对象')
                if size>4096 and data.get('action')!='studio_import': raise ValueError('普通控制请求不能超过 4 KiB')
                result=controller.rpc(data)
                self.reply(200,result)
            except (ValueError,TypeError) as exc: self.reply(400,{'error':str(exc)})
    return Handler


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--simulate',dest='simulate',action='store_true')
    mode.add_argument('--real',dest='simulate',action='store_false')
    parser.set_defaults(simulate=True)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--model',type=Path,default=Path(__file__).with_name('robot-bimanual.urdf'))
    parser.add_argument('--sdk-root',default='/home/ROBOT_USER/x_air')
    parser.add_argument('--data-dir',type=Path,default=Path(__file__).with_name('local-data'))
    args=parser.parse_args()
    # Only one real instance across ports; the file is independent of app cwd.
    lock=None
    if not args.simulate:
        if fcntl is None: parser.error('实机 CAN 后端仅支持 Linux；本地请使用 --simulate')
        lock=Path('/home/ROBOT_USER/robot-control/pc-teleop.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    model=Model(args.model)
    controller=Controller(model,args.simulate,args.sdk_root,library=Library(model,args.data_dir))
    server=ThreadingHTTPServer(('127.0.0.1',args.port),handler(controller,secrets.token_urlsafe(32),args.port))
    server.daemon_threads=True
    controller.start()
    signal.signal(signal.SIGTERM,lambda sig,frame:(_ for _ in ()).throw(KeyboardInterrupt()))
    print(f'L1 PC teleop: http://127.0.0.1:{args.port} mode={"simulation" if args.simulate else "robot"}; startup idle, no enable',flush=True)
    while True:
        try: server.serve_forever(poll_interval=.1)
        except KeyboardInterrupt:
            if controller.state()['armed']:
                controller.rpc({'action':'pause','client':'server-stop'})
                print('仍在支撑机械臂，已停止点动。请在网页缓慢落臂并失能，再退出服务。',flush=True)
                continue
            break
    controller.close()
    server.server_close()
    if lock: lock.close()


if __name__=='__main__': main()
