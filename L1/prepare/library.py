"""Bounded, atomic local pose/recording storage. No hardware access."""
from copy import deepcopy
import json
import math
from pathlib import Path
import threading
import time
import uuid

FORMAT='vlai-l1-studio'
MAX_FRAMES=2400


class Library:
    def __init__(self,model,directory=None):
        self.model=model
        self.path=Path(directory)/'library.json' if directory is not None else None
        self.lock=threading.RLock()
        self.items=[]
        self.revision=0
        if self.path and self.path.exists():
            if self.path.stat().st_size>4*1024*1024: raise ValueError('本地资料库过大')
            bundle=json.loads(self.path.read_text())
            self.items=self._parse_bundle(bundle,preserve_ids=True)

    def _vector(self,side,values,geometry=True):
        if not isinstance(values,list) or len(values)!=7 or not all(type(v) in (int,float) and math.isfinite(v) for v in values):
            raise ValueError('关节数据必须为七个有限数字，单位 rad')
        q=[float(v) for v in values]
        if geometry: self.model.check(side,q)
        return q

    def _item(self,data,kind,preserve_id=False):
        if not isinstance(data,dict): raise ValueError('资料项必须为对象')
        side=data.get('side')
        name=data.get('name')
        if side not in ('left','right'): raise ValueError('资料侧别必须为 left 或 right')
        if not isinstance(name,str) or not 1<=len(name.strip())<=40 or any(ord(c)<32 for c in name):
            raise ValueError('名称须为 1～40 个字符，不能包含控制字符')
        item={'id':uuid.uuid4().hex,'kind':kind,'name':name.strip(),'side':side,'created_at':time.time()}
        if preserve_id:
            old=data.get('id')
            if not isinstance(old,str) or len(old)!=32 or any(c not in '0123456789abcdef' for c in old):
                raise ValueError('资料 ID 无效')
            item['id']=old
        if kind=='pose':
            item['q']=self._vector(side,data.get('q'))
        else:
            frames=data.get('frames')
            if not isinstance(frames,list) or not 1<=len(frames)<=MAX_FRAMES: raise ValueError('录制须包含 1～2400 帧')
            clean=[]
            previous=-1.
            for i,f in enumerate(frames):
                if not isinstance(f,dict): raise ValueError('录制帧必须为对象')
                t=f.get('t')
                if type(t) not in (int,float) or not math.isfinite(t) or not 0<=t<=120 or t<=previous:
                    raise ValueError('录制时间须有限、递增，长度不超过两分钟')
                if i==0 and abs(t)>1e-6: raise ValueError('录制时间必须从零开始')
                q=self._vector(side,f.get('q'))
                cmd=self._vector(side,f.get('command',q))
                clean.append({'t':float(t),'q':q,'command':cmd,
                              'velocity':self._vector(side,f.get('velocity',[0.]*7),False),
                              'torque':self._vector(side,f.get('torque',[0.]*7),False)})
                previous=t
            item.update(frames=clean,duration_s=clean[-1]['t'],stop_reason=str(data.get('stop_reason','manual'))[:60])
        return item

    def _parse_bundle(self,bundle,preserve_ids=False):
        if not isinstance(bundle,dict) or bundle.get('format')!=FORMAT or bundle.get('version')!=1 or bundle.get('units')!='rad':
            raise ValueError('需要 vlai-l1-studio v1 格式，角度单位必须为 rad')
        items=[]
        for key,kind in [('poses','pose'),('recordings','recording')]:
            rows=bundle.get(key,[])
            if not isinstance(rows,list): raise ValueError('资料列表无效')
            if len(rows)>(50 if kind=='pose' else 10): raise ValueError('资料项数量超出上限')
            items.extend(self._item(row,kind,preserve_ids) for row in rows)
        self._capacity(items)
        return items

    def _capacity(self,items):
        if sum(i['kind']=='pose' for i in items)>50 or sum(i['kind']=='recording' for i in items)>10:
            raise ValueError('资料库上限：50 个姿态、10 段录制，请先删除旧资料')
        if sum(len(i.get('frames',[])) for i in items)>4800:
            raise ValueError('资料库录制帧数已满，请先导出并删除旧录制')
        if len({i['id'] for i in items})!=len(items): raise ValueError('重复的资料 ID')

    def _bundle(self,items):
        return {'format':FORMAT,'version':1,'units':'rad',
                'signal_units':{'q':'rad','command':'rad','velocity':'rad/s','torque':'N*m','t':'s'},
                'poses':[i for i in items if i['kind']=='pose'],
                'recordings':[i for i in items if i['kind']=='recording']}

    def _commit(self,items):
        self._capacity(items)
        payload=json.dumps(self._bundle(items),ensure_ascii=False,allow_nan=False,indent=2)
        if len(payload.encode())>4*1024*1024: raise ValueError('资料库大小超出 4 MiB')
        if self.path:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            tmp=self.path.with_suffix('.tmp')
            tmp.write_text(payload)
            tmp.replace(self.path)
        self.items=items
        self.revision+=1

    def add(self,kind,**data):
        if kind not in ('pose','recording'): raise ValueError('未知资料类型')
        item=self._item(data,kind)
        with self.lock: self._commit(self.items+[item])
        return deepcopy(item)

    def get(self,item_id):
        with self.lock:
            for item in self.items:
                if item['id']==item_id: return deepcopy(item)
        raise ValueError('资料不存在')

    def delete(self,item_id):
        with self.lock:
            self.get(item_id)
            self._commit([i for i in self.items if i['id']!=item_id])

    def summary(self):
        with self.lock:
            return {'revision':self.revision,'items':[
                {**{k:deepcopy(v) for k,v in i.items() if k!='frames'}, 'frame_count':len(i.get('frames',[]))}
                for i in self.items]}

    def export(self):
        with self.lock: return deepcopy(self._bundle(self.items))

    def merge(self,bundle):
        additions=self._parse_bundle(bundle)
        with self.lock: self._commit(self.items+additions)
        return len(additions)
