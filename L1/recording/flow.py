"""PICO recording workflow for the L1 kinematic simulation."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from l1_sim import ROOT,SIDES

class Flow:
    def __init__(self,parent=None):
        self.parent=Path(parent or ROOT/'datasets')
        self.work=self.parent/'.capture'
        self.work.mkdir(parents=True,exist_ok=True)
        self.lock=(self.work/'live.lock').open('a')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.file=None
        self.paused=False
        self.raw=None
        self.pending=None
        self.previous=None
        self.job=None
        self.can_delete=False
        self.message='待录制'
        self.count=0
        self.load_index()

    def load_index(self):
        info=self.parent/'l1_sim/meta/info.json'
        self.index=json.loads(info.read_text())['total_episodes'] if info.exists() else 0

    def status(self):
        self.poll()
        return {'message':self.message,'episode':self.index,'samples':self.count,'recording':bool(self.file) and not self.paused,'paused':self.paused,'busy':self.job is not None}

    def poll(self):
        if self.job is None or self.job.poll() is None: return
        ok=self.job.returncode==0
        self.job=None
        self.load_index()
        if ok:
            if self.operation!='delete':
                self.raw.unlink(missing_ok=True)
            self.can_delete=self.index>0 and (self.operation=='save' or self.operation=='delete')
            self.message={'save':f'已保存第 {self.index-1} 轮','discard':f'第 {self.index-1} 轮已标为丢弃','delete':f'已删除末轮，剩余 {self.index} 轮'}[self.operation]
        else:
            self.message='写盘失败；轨迹已保留，详见 '+str(self.log_path)
        self.count=0

    def command(self,op):
        if self.job is not None: return
        if op=='start' and not self.file:
            self.file=tempfile.NamedTemporaryFile(mode='w',dir=self.work,prefix='take-',suffix='.jsonl',delete=False)
            self.raw=Path(self.file.name)
            self.count=0
            self.can_delete=False
            self.paused=False
            self.message=f'正在录制第 {self.index} 轮'
            return
        if op=='delete':
            if self.file or self.pending or not self.can_delete: return
        elif op in ('save','discard') and self.file:
            self.file.close()
            self.file=None
            self.paused=False
            if not self.count:
                self.raw.unlink(missing_ok=True)
                self.message='空轮次已取消'
                return
        else: return
        self.operation=op
        self.log_path=self.work/(str(time.time_ns())+'.log')
        with self.log_path.open('w') as log:
            self.job=subprocess.Popen([str(ROOT/'recording/.venv/bin/python'),str(ROOT/'recording/export.py'),
                                      str(self.parent),op,str(self.raw or '')],stdout=log,stderr=subprocess.STDOUT,
                                      env={**os.environ,'OPENBLAS_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1'})
        self.message={'save':'正在保存视频和关节数据','discard':'正在保存丢弃标记','delete':'正在删除末轮'}[op]

    def key(self,key):
        self.poll()
        if self.pending or self.job: return
        if key=='c': self.command('save' if self.file else 'start')
        if key=='x' and self.file: self.command('discard')
        if key=='d': self.command('delete')

    def prepare(self,sim,frame,now):
        self.poll()
        buttons=(bool(frame.get('A')),bool(frame.get('B')),bool(frame['menu'] and frame.get('Y')))
        edges=[pressed and not old for pressed,old in zip(buttons,self.previous or buttons)]
        self.previous=buttons
        if self.job: return
        if self.pending is None:
            if edges[2]:
                self.command('delete')
                return
            if edges[0] or (edges[1] and self.file):
                self.pending=('save' if self.file else 'start') if edges[0] else 'discard'
                sim.hold('录制流程：返回初始姿态')
                self.start_time=now
                self.start_q=sim.data.qpos.copy()
                self.home=self.start_q.copy()
                for idx,fingers in zip(sim.indices,sim.fingers):
                    self.home[idx]=sim.arm_home[idx]
                    self.home[fingers]=sim.model.jnt_range[fingers,1]
                self.duration=max(3.,1.5*np.max(abs(self.home-self.start_q))/1.6)
                self.message='回初始姿态，左菜单＋右握把确认'+{'save':'保存','start':'开始','discard':'丢弃'}[self.pending]
        if self.pending:
            u=np.clip((now-self.start_time)/self.duration,0.,1.)
            sim.data.qpos[:]=self.start_q+(self.home-self.start_q)*u*u*(3.-2.*u)
            mujoco.mj_forward(sim.model,sim.data)
            sim.targets=sim.actual()

    @staticmethod
    def joints(sim):
        return [float(v) for k in range(2) for v in (*sim.data.qpos[sim.indices[k]],sim.data.qpos[sim.fingers[k][0]])]

    def observation(self,sim):
        if self.file or self.pending=='start':
            return self.joints(sim),np.column_stack((sim.data.xpos,sim.data.xquat)).tolist()

    def updated(self,sim,was_active,now,stamp,observation):
        if self.pending and sim.active and not was_active:
            operation,self.pending=self.pending,None
            self.command(operation)
        if not self.file or observation is None: return
        resumed=False
        if self.paused:
            if was_active or not sim.active: return
            self.paused=False
            resumed=self.count>0
            self.message=f'正在录制第 {self.index} 轮'

        q,bodies=observation
        eef=[]
        for k,side in enumerate(SIDES):
            # Export the commanded wrist origin. TCP includes a rotating tool offset.
            p,r=sim.targets[k]
            tcp_p,actual_r=sim.actual()[k]
            offset_local=actual_r.T@(tcp_p-sim.data.xanchor[sim.model.joint(f'xarm_{side}_joint7').id])
            eef.extend(p-r@offset_local)
            wrist_r=sim.data.xmat[sim.model.body(side+"_link7").id].reshape(3,3)
            eef.extend(Rotation.from_matrix(r@actual_r.T@wrist_r).as_quat(scalar_first=True))
        self.file.write(json.dumps(dict(t=now,pico_ns=int(stamp),segment_start=resumed,q=q,action=self.joints(sim),eef=eef,bodies=bodies),separators=(',',':'))+'\n')
        self.count+=1
        if self.count%25==0: self.file.flush()

    def lost(self):
        self.previous=None
        if self.pending: self.message='输入中断，等待重新开始'
        self.pending=None
        if self.file:
            self.paused=True
            self.file.flush()
            self.message=f'第 {self.index} 轮已暂停，左菜单＋右握把继续本轮'

    def close(self):
        self.lost()
        if self.file:
            self.file.close()
            self.file=None
            self.message=f'输入桥已关闭，第 {self.index} 轮草稿保留在 {self.raw}'
