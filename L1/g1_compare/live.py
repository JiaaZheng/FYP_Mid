"""Consume only accepted PICO frames from the m11 simulator over a Unix datagram socket."""
import json
import os
from pathlib import Path
import socket
import time
from g1 import ROOT,G1

def run():
    sim=G1()
    path=Path(__file__).resolve().with_name('input.sock')
    path.unlink(missing_ok=True)
    dest=ROOT/'viewer/g1/pico-state.json'
    tmp=dest.with_suffix('.tmp')
    counts=dict(fresh=0,calibrate=0,enabled=0,disabled=0)
    inputs={}
    epoch=None
    active=False
    status='等待 PICO 发送'
    event='等待校准或启用'
    stamp=None
    reference_roll=sim.roll()
    with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as sock:
        sock.bind(str(path))
        sock.settimeout(.25)
        os.chmod(path,0o600)
        last_write=0.
        while True:
            try:
                packet=json.loads(sock.recv(16384))
                counts=packet['counts']
                inputs=packet['inputs']
                active=packet['active']
                stamp=packet['stamp']
                key=(packet['run'],counts['calibrate'],counts['enabled'])
                if epoch is None or key[:2]!=epoch[:2]:
                    sim.reset()
                    reference_roll=sim.roll()
                if active and (epoch is None or key!=epoch):
                    sim.anchor(packet['anchor'])
                    reference_roll=sim.roll()
                if active and not inputs['menu']:
                    sim.step(packet['hands'],[inputs[s+'_trigger'] for s in ('left','right')])
                epoch=key
                event='跟随中' if active else '跟随关闭'
                status='接收中'
            except TimeoutError:
                status='等待 PICO 发送'
                active=False
                event='输入暂停'
            if time.monotonic()-last_write>=.08:
                state=sim.snapshot()
                state.update(status=status,event=event,counts=counts,inputs=inputs,wall=time.time(),stamp=stamp,
                             active=[active]*2,shoulder_roll_delta=sim.roll()-reference_roll)
                tmp.write_text(json.dumps(state,ensure_ascii=False))
                tmp.replace(dest)
                last_write=time.monotonic()

if __name__=='__main__': run()
