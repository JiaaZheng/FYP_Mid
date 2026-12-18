"""Loopback-only web viewer and synthetic PICO control for one sandbox model."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import socket
import json
import threading
import time
import numpy as np
from l1_sim import ROOT,Session,synthetic

port=18765
sim=Session()
lock=threading.Lock()
clock=0.
previous=np.zeros(12)
last_request=0.

def make_frame(values,combo,head_only):
    lx,ly,lz,lr,rx,ry,rz,rr,hx,yaw,lt,rt=values
    kw=dict(left=(lx/100,ly/100,lz/100),left_rot=(0,0,lr),right=(rx/100,ry/100,rz/100),right_rot=(0,0,rr))
    f=synthetic(**kw,head=(hx/100,0,0),yaw=yaw,left_trigger=1. if combo=='cal' else lt/100,right_trigger=rt/100,
                menu=combo in ('cal','toggle'),left_grip=float(combo=='cal'),right_grip=float(combo=='toggle'))
    if head_only:
        base=synthetic(**kw)
        f['left'],f['right']=base['left'],base['right']
    return f
class Handler(SimpleHTTPRequestHandler):
    def log_message(self,*args): pass
    def stream_states(self, path):
        self.send_response(200)
        self.send_header('Content-Type','text/event-stream')
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        last_version=None
        last_send=0.
        try:
            while True:
                now=time.monotonic()
                try:
                    version=path.stat().st_mtime_ns
                    if version!=last_version or now-last_send>=1:
                        state=path.read_bytes().strip()
                        self.wfile.write(b'data: ['+str(time.time()).encode()+b','+state+b']\n\n')
                        self.wfile.flush()
                        last_version,last_send=version,now
                except FileNotFoundError:
                    if now-last_send>=1:
                        self.wfile.write(b'event: waiting\ndata: {}\n\n')
                        last_send=now
                time.sleep(.012)
        except (BrokenPipeError,ConnectionResetError,TimeoutError):
            pass

    def do_GET(self):
        streams={'/states.events':'pico-state.json','/g1/states.events':'g1/pico-state.json'}
        path=self.path.split('?',1)[0]
        if path in streams:
            return self.stream_states(ROOT/'viewer'/streams[path])
        if self.path.split('?',1)[0]=='/last-recording.mp4':
            root=ROOT/'datasets/l1_sim'
            try:
                info=json.loads((root/'meta/info.json').read_text())
                i=info['total_episodes']-1
                path=root/info['video_path'].format(episode_chunk=i//info['chunks_size'],episode_index=i,video_key='observation.images.third_view')
                video=path.open('rb')
            except (FileNotFoundError,KeyError):
                return self.send_error(404,'No saved recording')
            with video:
                import os,shutil
                self.send_response(200)
                self.send_header('Content-Type','video/mp4')
                self.send_header('Content-Length',str(os.fstat(video.fileno()).st_size))
                self.send_header('Cache-Control','no-store')
                self.end_headers()
                shutil.copyfileobj(video,self.wfile)
            return
        super().do_GET()
    def do_POST(self):
        port_in_origin=self.headers.get('Host','')
        if self.path not in ('/simulate','/record-key') or self.headers.get('Origin')!='http://'+port_in_origin or port_in_origin.split(':')[0] not in ('127.0.0.1','localhost'):
            return self.send_error(403)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<2048: raise ValueError()
            d=json.loads(self.rfile.read(n))
            if self.path=='/record-key':
                key=d.get('key')
                if key not in ('c','x','d'): raise ValueError()
                try:
                    with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as sender:
                        sender.settimeout(.1)
                        sender.sendto(key.encode(),str(ROOT/'datasets/.capture/keys.sock'))
                except OSError:
                    return self.send_error(503,'Recording bridge offline')
                self.send_response(204)
                self.end_headers()
                return
            values=np.asarray(d['values'],dtype=float)
            if values.shape!=(12,) or not np.isfinite(values).all(): raise ValueError()
            maxima=np.array([8,8,8,25,8,8,8,25,15,45,100,100])
            if np.any(abs(values)>maxima) or np.any(values[10:]<0): raise ValueError()
            global clock,last_request,previous
            with lock:
                arrival=time.monotonic()
                if arrival-last_request>5: sim.hold('模拟操作已暂停')
                last_request=arrival
                # Web sliders specify deterministic virtual samples. Network RTT is not an XR timestamp.
                increments=np.array([.15,.15,.15,.4,.15,.15,.15,.4,.15,.4,5.,5.])
                steps=max(1,int(np.ceil(np.max(abs(values-previous)/increments))))
                for v in np.linspace(previous,values,steps+1)[1:]:
                    clock+=.02
                    sim.step(make_frame(v,d.get('combo'),d.get('headOnly')),clock,clock)
                previous=values
                body=json.dumps(sim.snapshot(clock)).encode()
        except (ValueError,TypeError,KeyError):
            return self.send_error(400)
        self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)

if __name__=='__main__':
    ThreadingHTTPServer(('127.0.0.1',port),partial(Handler,directory=str(ROOT/'viewer'))).serve_forever()
