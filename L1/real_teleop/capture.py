from pathlib import Path
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from paths import HERE, L1
from rgb_capture import CAMERAS, CameraRing


class Capture:
    def __init__(self, dest):
        self.dest = dest
        self.depth = dest.name == 'l1_real_rgbd'
        self.rgb = self.depth or dest.name == 'l1_real_rgb'
        self.cameras = None
        self.work = dest.parent/('.'+dest.name+'-drafts')
        self.work.mkdir(parents=True, exist_ok=True)
        self.events = queue.Queue(512)
        self.message = '待录制'
        self.recording = False
        self.segment = True
        self.pending = None
        self.busy = False
        self.failed = False
        self.previous = (False, False, False)
        self.count = 0
        self.index = self.total()
        self.worker = threading.Thread(target=self.write,daemon=True)
        self.worker.start()

    def total(self):
        p = self.dest/'meta/info.json'
        return json.loads(p.read_text())['total_episodes'] if p.exists() else 0

    def event(self, op, data=None):
        try:
            self.events.put_nowait((op,data))
        except queue.Full:
            self.failed = True
            self.message = '写入队列拥塞，草稿保留'
            raise RuntimeError(self.message)

    def lost(self):
        if self.rgb and self.pending == 'start':
            self.event('cool')
        self.pending = None
        self.segment = True
        if self.recording and not self.failed:
            self.message = '本轮暂停，重新启用跟随后继续'

    def buttons(self, keys, toggle, allowed):
        edges = [a and not b for a,b in zip(keys,self.previous)]
        self.previous = keys
        if not allowed or self.busy or self.failed:
            return False
        if self.pending and toggle:
            if self.rgb and self.pending == 'start':
                problem = self.cameras.ready() if self.cameras else '相机正在启动'
                if problem:
                    self.message = problem+'；就绪后松开并重新确认'
                    if self.cameras and any(p.poll() is not None for p in self.cameras.children.values()):
                        self.event('cool')
                        self.event('warm')
                        self.message = problem+'；重新检查相机后，请松开并重新确认'
                    return False
            op, self.pending = self.pending, None
            if op == 'start':
                self.event('start')
                self.recording = self.segment = True
                self.count = 0
                self.message = f'正在录制第 {self.index+1} 轮'
            else:
                self.busy = True
                self.recording = False
                self.event(op)
                self.message = '正在写盘'
            return True
        if any(edges) and not self.pending:
            if edges[2] and not self.recording and self.index:
                self.pending = 'delete'
            elif edges[1] and self.recording:
                self.pending = 'discard'
            elif edges[0]:
                self.pending = 'save' if self.recording else 'start'
            if self.rgb and self.pending == 'start':
                self.event('warm')
            if self.pending:
                self.segment = True
                self.message = {'delete':'删除末轮','start':'开始','discard':'标为丢弃','save':'保存'}[self.pending]+'待确认：左菜单＋右握把'
        return False

    def frame(self, q, action, clocks):
        if self.recording and not self.pending and not self.failed:
            self.event('frame',dict(t=clocks[-1]/1e9,segment_start=self.segment,q=q,action=action,clocks=clocks))
            self.count += 1
            self.segment = False
            self.message = f'正在录制第 {self.index+1} 轮'

    def write(self):
        raw = None
        try:
            while True:
                op,row = self.events.get()
                if op == 'warm':
                    cameras = CameraRing(self.depth)
                    cameras.start()
                    self.cameras = cameras
                    continue
                if op == 'cool':
                    cameras, self.cameras = self.cameras, None
                    if cameras:
                        cameras.close()
                    continue
                if op=='start':
                    raw = tempfile.NamedTemporaryFile(mode='w',dir=self.work,prefix='take-',suffix='.jsonl',delete=False)
                    if self.rgb:
                        images = Path(raw.name).with_suffix('.rgb')
                        for key in CAMERAS:
                            (images/key).mkdir(parents=True)
                elif op=='frame':
                    if self.rgb:
                        row.update(self.cameras.match(row['clocks'][-1], images))
                    raw.write(json.dumps(row,allow_nan=False)+'\n')
                    raw.flush()
                else:
                    path = raw.name if raw else '-'
                    if self.cameras:
                        self.cameras.close()
                        self.cameras = None
                    if raw:
                        raw.close()
                        raw = None
                    if op!='delete' and not self.count:
                        self.message = '空轮次已取消'
                    else:
                        log = self.work/f'export-{time.time_ns()}.log'
                        with log.open('w') as stream:
                            result = subprocess.run([str(L1/'recording/.venv/bin/python'),str(HERE/'export_real.py'),
                                 str(self.dest),op,path],stdout=stream,stderr=subprocess.STDOUT)
                        if result.returncode:
                            raise RuntimeError('导出失败，草稿已保留，日志 '+str(log))
                        self.index = self.total()
                        self.message = {'save':'已保存','discard':'已标为丢弃','delete':'已删除末轮'}[op]
                        if path != '-':
                            os.unlink(path)
                    if self.rgb and path != '-':
                        shutil.rmtree(Path(path).with_suffix('.rgb'))
                    self.busy = False
        except Exception as error:
            self.failed = True
            self.message = str(error)
            if self.cameras:
                self.cameras.close()
            if raw:
                raw.close()
