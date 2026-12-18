"""Publish complete L1 episodes using the same LeRobot v2.1 exporter as G1."""
import ctypes
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import av
import numpy as np
from camera import Camera, WIDTH, HEIGHT

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'cus_gr00t_wbc'))
from gr00t_wbc.data.exporter import DataCollectionInfo, Gr00tDataExporter

FPS=30
VIDEO='observation.images.third_view'
SIDES=('left','right')
JOINTS=[j for s in SIDES for j in [*(f'xarm_{s}_joint{i}' for i in range(1,8)),f'{s}_finger_q1']]
EEF=[f'{s}_wrist_{axis}' for s in SIDES for axis in ('x','y','z','qw','qx','qy','qz')]
GROUPS={f'{s}_{g}':{'start':8*k+a,'end':8*k+b} for k,s in enumerate(SIDES) for g,a,b in [('arm',0,7),('gripper',7,8)]}
FEATURES={VIDEO:dict(dtype='video',shape=[HEIGHT,WIDTH,3],names=['height','width','channel']),
          **{k:dict(dtype='float64',shape=(16,),names=JOINTS) for k in ('observation.state','action')},
          'action.eef':dict(dtype='float64',shape=(14,),names=EEF),
          'observation.img_state_delta':dict(dtype='float32',shape=(1,),names='img_state_delta')}
MODALITY=dict(state=GROUPS,action=dict(GROUPS),video={'third_view':{'original_key':VIDEO}},
              annotation={'human.task_description':{'original_key':'task_index'}})
for k,s in enumerate(SIDES):
    for name,a,b in [('pos',0,3),('abs_quat',3,7)]:
        group=dict(start=7*k+a,end=7*k+b,original_key='action.eef')
        if name=='abs_quat': group['rotation_type']='quaternion'
        MODALITY['action'][f'{s}_wrist_{name}']=group

def sampled(path,breaks=None):
    # The G1 exporter timestamps frames as frame_index/fps. Hold the most recent
    # simulated scene at each tick; RGB and proprio always use the identical scene.
    with path.open() as file:
        rows=(json.loads(line) for line in file)
        current=next(rows,None)
        if current is None: raise ValueError('空轨迹')
        t0=current['t']
        index=0
        previous_frames=0
        for nxt in rows:
            if nxt.get('segment_start'):
                if t0+index/FPS<=current['t']+1e-8:
                    yield current
                    index+=1
                previous_frames+=index
                if breaks is not None: breaks.append(previous_frames)
                current=nxt
                t0=nxt['t']
                index=0
                continue
            if not current['t']<=nxt['t']<=current['t']+.251: raise ValueError('轨迹时间不连续')
            while t0+index/FPS < nxt['t']-1e-9:
                yield current
                index+=1
            current=nxt
        if t0+index/FPS<=current['t']+1e-8: yield current

def exchange(stage,dest):
    if not dest.exists():
        stage.rename(dest)
        return
    # Linux renameat2 exchanges two populated directory roots atomically.
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.renameat2(-100,os.fsencode(stage),-100,os.fsencode(dest),2):
        raise OSError(ctypes.get_errno(),'dataset exchange failed')

def transact(parent,operation,raw):
    parent.mkdir(parents=True,exist_ok=True)
    dest=parent/'l1_sim'
    with (parent/'.writer.lock').open('a') as lock,tempfile.TemporaryDirectory(dir=parent,prefix='.stage-') as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX)
        stage=Path(tmp)/'data'
        if dest.exists():
            prior=json.loads((dest/'meta/info.json').read_text())
            if operation!='delete' and raw.name in prior.get('l1_capture_ids',[]):
                return
            stage.mkdir()
            for d in ('data','videos','meta'):
                if (dest/d).is_dir():
                    shutil.copytree(dest/d,stage/d,copy_function=shutil.copy2 if d=='meta' else os.link)
        if operation=='delete' and not stage.exists(): raise ValueError('没有可删除的轮次')
        out=Gr00tDataExporter.create(save_root=stage,fps=FPS,features=FEATURES,modality_config=MODALITY,task='demo',
             robot_type='vlai_l1',data_collection_info=DataCollectionInfo(robot_type='vlai_l1'),
             script_config=dict(camera='fixed_third_view',joint_units='arm rad, finger slide m',fps=FPS))
        idx=out.meta.total_episodes
        try:
            if operation=='delete':
                for writer in out.video_writers.values(): writer.cancel()
                if idx==0 or not out.delete_episode(idx-1): raise ValueError('没有可删除的轮次')
                info=out.meta.info
                info['discarded_episode_indices']=[i for i in info.get('discarded_episode_indices',[]) if i<idx-1]
                info['total_chunks']=(idx-1+info['chunks_size']-1)//info['chunks_size']
                info['splits']={'train':f'0:{idx-1}'}
                (stage/'meta/info.json').write_text(json.dumps(info,indent=2))
            else:
                camera=Camera(ROOT/'viewer/model.json')
                count=0
                breaks=[]
                for f in sampled(raw,breaks):
                    out.add_frame({'observation.state':np.array(f['q'],dtype='float64'),'action':np.array(f['action'],dtype='float64'),
                                   'action.eef':np.array(f['eef'],dtype='float64'),'observation.img_state_delta':np.zeros(1,dtype='float32'),
                                   VIDEO:camera.render(f['bodies'])})
                    count+=1
                if operation=='discard': out.save_episode_as_discarded()
                else: out.save_episode()
                path=stage/out.meta.get_video_file_path(idx,VIDEO)
                with av.open(str(path)) as container:
                    frames=sum(1 for _ in container.decode(video=0))
                if frames!=count: raise ValueError(f'视频帧数 {frames}，关节帧数 {count}')
        finally:
            for writer in out.video_writers.values():
                if not writer._stopped: writer.cancel()
        # The upstream exporter opens the next video immediately after each save.
        next_path=stage/out.meta.get_video_file_path(out.meta.total_episodes,VIDEO)
        next_path.unlink(missing_ok=True)
        if operation=='delete':
            stale=stage/out.meta.get_video_file_path(idx,VIDEO)
            stale.unlink(missing_ok=True)
        info_path=stage/'meta/info.json'
        info=json.loads(info_path.read_text())
        ids=info.setdefault('l1_capture_ids',[])
        if operation=='delete':
            if ids: ids.pop()
            info.get('l1_resume_frames',{}).pop(str(idx-1),None)
        else:
            ids.append(raw.name)
            if breaks: info.setdefault("l1_resume_frames",{})[str(idx)]=breaks
        info_path.write_text(json.dumps(info,indent=2))
        exchange(stage,dest)

if __name__=='__main__':
    parent,operation,raw=sys.argv[1:]
    if operation not in ('save','discard','delete'): raise ValueError(operation)
    transact(Path(parent),operation,Path(raw))
