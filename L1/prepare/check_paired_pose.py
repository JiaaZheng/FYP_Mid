"""Replay the saved read-only snapshot. No physical driver is constructed."""
import json
import math
from pathlib import Path
from model import Model
from paired_pose import PairedPose, SIDES

def sample(q):
    return {'q': list(q), 'fresh': True, 'velocity':[0.]*7, 'torque':[0.]*7}

def main():
    root = Path(__file__).resolve().parent
    measured = json.loads((root.parent/'viewer/feedback.json').read_text())['sides']
    model = Model(root/'robot-bimanual.urdf')
    initial = {side:sample(measured[side]['q']) for side in SIDES}
    p = PairedPose(model, initial)
    state = initial
    dt = .025
    first = p.step(dt, state)
    assert all(first[s] == tuple(initial[s]['q']) for s in SIDES)
    for _ in range(math.ceil((p.duration+3.)/dt)):
        previous = p.command
        cmd = p.step(dt, state)
        state = {s:sample(cmd[s]) for s in SIDES}
        for s in SIDES:
            v = [(a-b)/dt for a,b in zip(cmd[s],previous[s])]
            assert max(map(abs,v)) <= .040001
            state[s]['velocity'] = v
        if p.phase == 'frozen': raise AssertionError(p.reason)
    assert p.phase == 'holding'
    for s in SIDES:
        assert max(abs(q-t) for q,t in zip(cmd[s],p.plans[s].target)) < 1e-8
    print('hold',round(p.duration,2),'s', [round(math.degrees(cmd[s][3]),2) for s in SIDES])
    for side in SIDES:
        for cause in ('missing','lag'):
            p = PairedPose(model, initial)
            bad = {s:sample(initial[s]['q']) for s in SIDES}
            if cause == 'missing': bad[side]['fresh'] = False
            else: bad[side]['q'][3] += .16
            before = p.command.copy()
            assert p.step(dt,bad) == before and p.phase == 'frozen'
            assert p.step(dt,initial) == before and p.phase == 'frozen'
            print(side,cause,p.reason)

if __name__ == '__main__':
    main()
