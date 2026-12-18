"""Build a fixed train-only index for the L1 5+1 protocol. Evaluation directories are never sampled."""
from pathlib import Path
import os, json, hashlib
import numpy as np
from tasks import PROMPTS, SEEDS, CAMERAS, layout
from capture import first_seed
HERE=Path(__file__).resolve().parent
L1=Path(os.environ.get('L1_ROOT',str(Path(__file__).resolve().parents[3])))
ROOT=Path(os.environ.get('SIX_ROOT',str(HERE.parent)))
PNP=L1/'experiments/pnp50_v1'
PICK='Pick up the object with the right gripper, place it in the blue tray, and return to the starting pose.'
ALL={**PROMPTS,'pnp':PICK}
BATCH=12
SEED=4107
def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def read(path):
    return json.loads(path.read_text())
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def episode(task,i):
    return (PNP/'train' if task=='pnp' else ROOT/'training'/task)/f'{i:02d}'
def camera_rows(folder,steps):
    if (folder/'rgb.npz').is_file():
        with np.load(folder/'rgb.npz') as z:
            return {k:z[k][steps] for k in CAMERAS}
    return {k:np.load(folder/(k+'.npy'),mmap_mode='r')[steps] for k in CAMERAS}
def get_stats(channels):
    stats={}
    for k,values in channels.items():
        a=np.concatenate(values)
        lo,hi=np.min(a,axis=0).astype('f8'),np.max(a,axis=0).astype('f8')
        scale=(hi-lo)/2
        if k=='state':
            scale=np.maximum(scale,np.tile([.025]*7+[.0015],2))
        stats[k]=dict(center=((hi+lo)/2).tolist(),scale=scale.tolist())
    return stats
def check(task,slot):
    ep=episode(task,slot)
    manifest=read(ep/'manifest.json')
    spec=manifest['layout']
    seed=spec['seed']
    if manifest['task']!=ALL[task] or not manifest['result']['success'] or manifest['result'].get('solver_flagged',False):
        raise ValueError(str(ep))
    if task=='pnp':
        assert spec['split']=='train' and spec['slot']==slot and 10000<=seed<15000
    else:
        assert first_seed(task,slot)<=seed<first_seed(task,slot)+100
        assert spec['domain']=='nominal' and spec['task']==task and seed not in SEEDS
        ref=layout(task,'nominal',seed)
        np.testing.assert_allclose(spec['origin_xy'],ref['origin_xy'],rtol=0,atol=1e-14)
        ref['origin_xy']=spec['origin_xy']
        assert ref==spec
    n=469 if task=='pnp' else 300
    with np.load(ep/'trajectory.npz',allow_pickle=False) as tr:
        arrays={k:tr[k] for k in ('action','state')}
        assert all(x.shape==(n,16) and np.isfinite(x).all() for x in arrays.values())
        if task!='pnp':assert tr['metrics'][-1,6]>=(30 if task=='lift' else 15)
    for v in camera_rows(ep,[0,n//2,n-1]).values():
        assert v.shape==(3,168,224,3) and v.dtype==np.uint8 and v.std()>3
    return arrays,dict(slot=slot,task=task,seed=seed,frames=n,prompt=ALL[task],trace_sha256=sha(ep/'trajectory.npz'),
                       action_sha256=hashlib.sha256(arrays['action'].astype('<f4').tobytes()).hexdigest())
def plan(include_pick=True):
    rows=[]
    channels={'state':[],'action':[]}
    for t in (ALL if include_pick else PROMPTS):
        for i in range(50):
            tr,meta=check(t,i)
            rows.append(meta)
            for k in channels:channels[k].append(tr[k])
    assert len({r['seed'] for r in rows})==len(rows)
    assert len({r['action_sha256'] for r in rows})==len(rows)
    return dict(episodes=rows,total_frames=sum(r['frames'] for r in rows),train_only_stats=get_stats(channels))
def schedule(t,steps=1800,batch=BATCH):
    # 2 examples per skill in a six-skill batch, shuffled decks include every demonstration.
    rng=np.random.default_rng(SEED)
    tasks=list(ALL) if t=='multi' else [t]
    assert batch%len(tasks)==0
    count=batch//len(tasks)
    pools={task:np.concatenate([rng.permutation(50) for _ in range((steps*count+49)//50)]) for task in tasks}
    for k in range(steps):
        yield [(key,int(i)) for key in tasks for i in pools[key][k*count:(k+1)*count]]
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--new-only',action='store_true')
    args=p.parse_args()
    dest=ROOT/('new_index.json' if args.new_only else 'index.json')
    doc=plan(not args.new_only)
    if dest.exists() and doc!=read(dest):raise ValueError('Dataset changed. Select a new SIX_ROOT.')
    write(dest,doc)
    print(dest,len(doc['episodes']),doc['total_frames'],sha(dest))
