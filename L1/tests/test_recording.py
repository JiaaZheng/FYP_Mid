"""End-to-end button workflow against an isolated dataset: motion, save, discard, delete."""
import json,os,sys,time
import tempfile
from pathlib import Path
import numpy as np
from l1_sim import Session,synthetic
from recording.flow import Flow

def run(parent):
    sim=Session()
    rec=Flow(parent)
    t=0.
    def send(frames=1,**kw):
        nonlocal t
        for _ in range(frames):
            t+=.04
            frame=synthetic(**kw)
            old=sim.active
            obs=rec.observation(sim)
            rec.prepare(sim,frame,t)
            sim.step(frame,t,t)
            rec.updated(sim,old,t,int(t*1e9),obs)
    def confirm():
        send(76)
        send(menu=True,right_grip=1.)
        send()
    def wait():
        until=time.monotonic()+150
        while rec.job:
            rec.poll()
            assert time.monotonic()<until,rec.log_path
            time.sleep(.05)
        assert '失败' not in rec.message,rec.log_path
    send()
    send(2,A=True)
    assert rec.pending=='start' and not rec.file
    confirm()
    assert rec.file and sim.active
    for u in np.linspace(0,1,32): send(right=(.07*u,0,.04*u),right_trigger=float(u))
    send(2,A=True)
    assert rec.pending=='save' and not sim.active
    confirm()
    wait()
    assert rec.index==1
    send(A=True);confirm();send(4);send(B=True);confirm()
    wait()
    info=parent/'l1_sim/meta/info.json'
    assert json.loads(info.read_text())['discarded_episode_indices']==[1]
    # Starting a new normal take enables deletion again, as in G1.
    send(A=True);confirm();send(4);send(A=True);confirm();wait()
    send(menu=True,Y=True);wait()
    send(menu=True,Y=True);assert rec.index==2
    send();send(menu=True,Y=True);wait()
    assert rec.index==1 and json.loads(info.read_text())['discarded_episode_indices']==[]
    print('PASS',parent,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:
        parent=Path(sys.argv[1])
        if parent.exists(): raise ValueError('Test requires a new temporary directory')
        run(parent)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp)/'dataset')
