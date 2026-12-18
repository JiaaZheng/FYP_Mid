"""Replay the frozen PnP test set in paired light, using the original deployed policy."""
from pathlib import Path
import hashlib
import json
import sys
import os
import numpy as np
import mujoco
from PIL import Image

BASE = Path(os.environ.get("L1_ROOT", "/path/to/L1-sim"))
sys.path[:0] = [str(BASE / name) for name in ("pnp50", "pi05_runtime", ".")]
from collect import ROOT, TASK, HEIGHT, WIDTH, write_json
from scene import build_scene, CAMERAS
from expert import RobotIO, ObjectChecks, advance_frame
from deploy import Deployed
from evaluate import HORIZON, REPLAN, GROUP
OUT = Path(sys.argv[1])
OUT.mkdir(exist_ok=True, parents=True)
EXPECTED = "c4634412267f25d927757d97d9ad94a1870e36e14b086b6690333231b10bda7d"
FACTOR = 0.25

class Trial:
    def __init__(self, slot, scale):
        meta = json.loads((ROOT / 'test' / f'{slot:02d}' / 'manifest.json').read_text())
        assert meta['expert_feasibility']['success']
        self.slot = slot
        self.name = f"{'nominal' if scale == 1 else 'dim'}_{slot:02d}"
        self.layout = meta['layout']
        for key in ['diffuse','ambient']:
            self.layout[key] = [v * scale for v in self.layout[key]]
        self.m,self.d = build_scene(layout=self.layout)
        self.io = RobotIO(self.m)
        self.check = ObjectChecks(self.m,self.d)
        self.home = self.io.state(self.d)
        self.render = mujoco.Renderer(self.m,HEIGHT,WIDTH)
        self.rows = []
        self.streak = 0
        self.flag = False
        self.hashes = []
    def observe(self):
        obs = {'state': self.io.state(self.d).astype('f4')}
        for name in CAMERAS:
            self.render.update_scene(self.d,camera=name)
            obs[name] = self.render.render().copy()
        if not self.rows:
            Image.fromarray(obs['head']).save(OUT / (self.name+'.png'))
        self.hashes.append(hashlib.sha256(b''.join(obs[k].tobytes() for k in obs)).hexdigest())
        return obs
    def step(self,f,action):
        self.rows.append(np.r_[self.io.state(self.d),action])
        self.d.ctrl[:] = self.io.controls(action)
        advance_frame(self.m,self.d,f)
        self.flag |= any(w.number for w in self.d.warning) or abs(self.d.time-(f+1)/30)>1e-6
        self.check.observe(self.m,self.d,'release')
        err = abs(self.io.state(self.d)-self.home)
        returned = np.max(np.delete(err,[7,15]))<=.05 and np.max(err[[7,15]])<=.003
        self.streak = self.streak+1 if self.check.stable_frames>=15 and returned else 0
    def finish(self):
        self.render.close()
        result = self.check.result(self.d)
        result.update(slot=self.slot, layout=self.layout, placed=bool(result['success']),
            lifted=bool(result['contact_lift_m']>=.04), completed=bool(result['success'] and self.streak>=15),
            solver_flagged=bool(self.flag), home_streak=self.streak, obs_hash=self.hashes)
        np.savez_compressed(OUT / (self.name+'.npz'), state_action=np.asarray(self.rows,dtype='f4'))
        write_json(OUT / (self.name+'.json'),result)
        return result

model = Deployed()
assert model.info['checkpoint_sha256']==EXPECTED
assert (GROUP, HORIZON, REPLAN) == (4,660,20)
write_json(OUT/'protocol.json',dict(checkpoint=model.info,base=model.base.info,paired_seed=model.base.seed,
    prompt=TASK,scale=FACTOR,change='multiply main-light diffuse and ambient RGB by 0.25',group=GROUP,
    frames=HORIZON,replan=REPLAN,slots=20,mujoco=mujoco.__version__))
for first in range(0,20,GROUP):
    for scale in (1,FACTOR):
        model.reset()
        trials = [Trial(i,scale) for i in range(first,first+GROUP)]
        for frame in range(0,HORIZON,REPLAN):
            samples = [t.observe() for t in trials]
            batch = {k:np.stack([o[k] for o in samples]) for k in samples[0]}
            batch['task'] = np.asarray(TASK)
            pred = model.infer(batch)
            assert pred.shape==(GROUP,50,16) and np.isfinite(pred).all()
            for k in range(REPLAN):
                for t, actions in zip(trials,pred):
                    t.step(frame+k,actions[k])
        results = [t.finish() for t in trials]
        print(first,scale,[(r['lifted'],r['placed'],r['completed'],r['solver_flagged']) for r in results],flush=True)
print('DONE',flush=True)
