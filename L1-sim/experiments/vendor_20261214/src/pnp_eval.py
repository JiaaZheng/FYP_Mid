"""Apply the original two-light test to the joint model and the original base."""
import os,sys
from pathlib import Path
L1=Path(os.environ.get('L1_ROOT',str(Path(__file__).resolve().parents[3])))
sys.path.insert(0,str(L1))
sys.path.insert(0,str(L1/'pnp50'))
import argparse,hashlib,time,json
os.environ.setdefault('MUJOCO_GL','egl')
import numpy as np
import mujoco
from collect import ROOT as ORIGINAL, TASK, HEIGHT, WIDTH
from scene import build_scene,CAMERAS
from expert import RobotIO,ObjectChecks,advance_frame
from evaluate import HORIZON,REPLAN,GROUP
from dataset import ROOT,read,write,PICK
from rollouts import infer,actor_model
assert (HORIZON,REPLAN,GROUP,TASK)==(660,20,4,PICK)
class Trial:
    def __init__(self, slot, scale):
        meta = json.loads((ORIGINAL / 'test' / f'{slot:02d}' / 'manifest.json').read_text())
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
        result.update(model=name,weight_sha256=config['checkpoint_sha256'],slot=self.slot, layout=self.layout, placed=bool(result['success']),
            lifted=bool(result['contact_lift_m']>=.04), completed=bool(result['success'] and self.streak>=15),
            solver_flagged=bool(self.flag), home_streak=self.streak, obs_hash=self.hashes)
        np.savez_compressed(OUT / (self.name+'.npz'), state_action=np.asarray(self.rows,dtype='f4'))
        write(OUT / (self.name+'.json'),result)
        return result

ap=argparse.ArgumentParser()
ap.add_argument('name',choices=['multi','base','tuned'])
name=ap.parse_args().name
OUT=ROOT/'pick'/name
OUT.mkdir(exist_ok=True,parents=True)
if name=='multi' and (OUT/'protocol.json').is_file():
    from dataset import sha
    expected=[OUT/('%s_%02d.json'%(domain,slot)) for domain in ('nominal','dim') for slot in range(20)]
    if all(k.is_file() and k.with_suffix('.npz').is_file() for k in expected):
        digest=sha(ROOT/'fits/multi/expert.safetensors')
        assert digest==read(ROOT/'fits/multi/config.json')['checkpoint_sha256']==read(OUT/'protocol.json')['weight_sha256']
        assert all(read(k)['weight_sha256']==digest and read(k)['model']==name for k in expected)
        print('Verified complete original pick-and-place retest',len(expected),flush=True)
        sys.exit(0)
model,config=actor_model(name)
write(OUT/'protocol.json',dict(model=name,weight_sha256=config['checkpoint_sha256'],seed=model.seed,frames=HORIZON,group=GROUP,slots=20,replan=REPLAN,scale=.25,prompt=TASK))
for first in range(0,20,GROUP):
    for scale in (1,.25):
        model.reset()
        trials=[Trial(i,scale) for i in range(first,first+GROUP)]
        from finetune import prep,learn,torch
        for f in range(0,HORIZON,REPLAN):
            obs=[t.observe() for t in trials]
            batch,_=prep(model,config['stats'],np.stack([o['state'] for o in obs]),{k:np.stack([o[k] for o in obs]) for k in CAMERAS},[TASK]*GROUP)
            with torch.inference_mode():
                act=learn.physical(model.policy.predict_action_chunk(batch)[:,:,:16].float().cpu().numpy(),config['stats']['action'])
            assert act.shape==(GROUP,50,16) and np.isfinite(act).all()
            for k in range(REPLAN):
                for t,a in zip(trials,act):t.step(f+k,a[k])
        print(name,first,scale,[t.finish()['completed'] for t in trials],flush=True)
