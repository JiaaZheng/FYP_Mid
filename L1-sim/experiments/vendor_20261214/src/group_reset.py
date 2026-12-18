"""Reproduce initial observations with all five simultaneous EGL render contexts."""
from reset_test import *
from tasks import PROMPTS
from contextlib import ExitStack
key='drawer_ood_91201'
folder=ROOT/'reset_test'/key
expect={read(ROOT/'results/raw'/(key+'_'+a+'.json'))['observation_sha256'][0] for a in ('base','tuned')}
with ExitStack() as c:
    views=[]
    for task in PROMPTS:
        w=Rollout(scene(task,'ood',91201));views.append(w);c.callback(w.renderer.close)
    for t in views:
        obs=t.observe()
        print(t.spec['task'],t.hashes[-1][:10],flush=True)
        if t.spec['task']=='drawer':np.savez_compressed(folder/(t.hashes[-1]+'.npz'),**obs)
    for i in range(50):
        if expect.issubset({p.stem for p in folder.glob('*.npz')}):break
        obs=views[1].observe()
        path=folder/(views[1].hashes[-1]+'.npz')
        if not path.exists():np.savez_compressed(path,**obs)
print('observed original',len(expect&{p.stem for p in folder.glob('*.npz')}))
