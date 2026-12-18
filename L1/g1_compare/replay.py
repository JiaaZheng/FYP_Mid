"""Build identical timestamped test inputs in L1's env; solve them in G1's own env."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RESULT=ROOT/'results'
def reach_trajectory():
    for u in np.linspace(0,1,31)[1:]:
        yield 'out', u, (.25*u,0,.02*u), 0.
    for u in np.linspace(0,1,16)[1:]:
        yield 'turn', u, (.25,.08*u,.02), 40*u
    for u in np.linspace(1,0,31)[1:]:
        yield 'in', u, (.25*u,.08*u,.02*u), 40*min(1.,3*u)

def l1_replay():
    sys.path.insert(0,str(ROOT))
    from l1_sim import Session,synthetic,relative_poses
    RESULT.mkdir(exist_ok=True)
    sim=Session()
    sim.step(synthetic(),0,1)
    sim.step(synthetic(menu=True,right_grip=1.),.04,2)
    base=sim.data.qpos[sim.indices[1][1]]
    rows=[]
    packets=[]
    seq=[('start',0,(0,0,0),0),*reach_trajectory(),*[('hold',0,(0,0,0),0)]*15]
    for i,(phase,u,pos,yaw) in enumerate(seq):
        frame=synthetic(right=pos,right_rot=(0,0,yaw))
        t=.08+i*.04
        sim.step(frame,t,i+3)
        assert sim.active
        state=sim.snapshot(t)
        rows.append(dict(bodies=state['bodies'],sides=state['sides'],
                         shoulder_roll_delta=float(np.rad2deg(sim.data.qpos[sim.indices[1][1]]-base)),phase=phase))
        packets.append([(p.tolist(),r.tolist()) for p,r in relative_poses(frame)])
    (RESULT/'compare-hands.json').write_text(json.dumps(packets))
    (ROOT/'viewer/return-replay.json').write_text(json.dumps(rows,separators=(',',':')))

def g1_replay():
    from g1 import G1
    sim=G1()
    hands=json.loads((RESULT/'compare-hands.json').read_text())
    l1=json.loads((ROOT/'viewer/return-replay.json').read_text())
    rows=[]
    sim.anchor(hands[0]); base=sim.roll()
    for frame,ref in zip(hands,l1,strict=True):
        sim.step(frame,[0.,0.])
        rows.append(dict(**sim.snapshot(),phase=ref['phase'],shoulder_roll_delta=sim.roll()-base))
    (ROOT/'viewer/g1/return-replay.json').write_text(json.dumps(rows,separators=(',',':')))
    assert len(rows)>70 and max(abs(r['shoulder_roll_delta']) for r in rows)>.1
    for i,(a,b) in enumerate(zip(l1,rows)):
        if a['phase']=='in' and (i in (53,60,69,76) or l1[i+1]['phase']=='hold'):
            print(i, 'right shoulder roll from start (L1,G1)',a['shoulder_roll_delta'],b['shoulder_roll_delta'],
                  'right endpoint error mm',a['sides'][1]['err_mm'],b['sides'][1]['err_mm'])

if __name__=='__main__':
    {'l1':l1_replay,'g1':g1_replay}[sys.argv[1]]()
