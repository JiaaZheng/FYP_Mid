"""Use the pinned m11 PnP50 runtime. Cache three-camera prefixes once for all six runs."""
import os,sys,math,time,argparse,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from dataset import (ALL, ROOT, SEED, BATCH, L1, episode, camera_rows, read, write, sha, schedule, PROMPTS)
sys.path.extend([str(L1/'pnp50'),str(L1),str(L1/'pi05_runtime')])
import torch
from safetensors.torch import save_file,load_file
from transformers.cache_utils import DynamicCache
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
from pi05_runtime import BasePolicy, MODEL_VIEWS, REVISION, WEIGHTS_SHA256
import learn
STEPS=1800
CACHE=ROOT/'prefix'
FITS=ROOT/'fits'
STRIDE=int(os.environ.get('L1_STRIDE','8'))
assert 1<=STRIDE<=24
def fresh():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(2)
    model=BasePolicy(L1/'pi05_runtime', SEED)
    assert model.info['sha256']==WEIGHTS_SHA256 and model.info['revision']==REVISION
    return model

def prep(base,stats,states,images,instructions):
    norm=np.pad(learn.normalize(states,stats['state']),((0,0),(0,16)))
    nums=np.digitize(norm,np.linspace(-1,1,257)[:-1])-1
    texts=[f"Task: {cmd}, State: {' '.join(map(str,row))};\nAction: " for cmd,row in zip(instructions,nums,strict=True)]
    tok=base.tokenizer.encode(texts,add_bos=True)
    n=base.policy.config.tokenizer_max_length
    if max(map(len,tok))>n:raise ValueError('Truncated state or command')
    batch={OBS_LANGUAGE_TOKENS:torch.tensor([x+[0]*(n-len(x)) for x in tok],device='cuda'),
           OBS_LANGUAGE_ATTENTION_MASK:torch.arange(n,device='cuda')[None,:]<torch.tensor(list(map(len,tok)),device='cuda')[:,None]}
    for cam,view in MODEL_VIEWS.items():
        batch['observation.images.'+view]=torch.from_numpy(np.ascontiguousarray(images[cam])).to('cuda').permute(0,3,1,2).float()/255
    return batch,[hashlib.sha256(np.array(t,dtype='<i4').tobytes()).hexdigest() for t in tok]
def cpath(key):
    return CACHE/key[0]/f"{key[1]:02d}.pt"
def fetch(key,indexsha):
    c=torch.load(cpath(key),mmap=True,weights_only=True,map_location='cpu')
    assert c['index_sha256']==indexsha and c['stride']==STRIDE and c['prompt']==ALL[key[0]] and c['slot']==key[1]
    assert len(c['kv'])==len(c['frames'])==len(c['pad'])==len(c['target'])
    return c
def prefix(base,row,indexsha,stats):
    key=(row['task'],row['slot'])
    dest=cpath(key)
    if dest.is_file():
        fetch(key,indexsha)
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    ep=episode(*key)
    assert sha(ep/'trajectory.npz')==row['trace_sha256']
    with np.load(ep/'trajectory.npz') as tr:
        states,actions=tr['state'],tr['action']
    frames=np.arange(key[1]%STRIDE,len(actions),STRIDE)
    chunks=np.minimum(frames[:,None]+np.arange(50)[None,:],len(actions)-1)
    target=np.pad(learn.normalize(actions[chunks],stats['action']),((0,0),(0,0),(0,16))).astype('f4')
    imgs=camera_rows(ep,frames)
    pieces,pads=[],[]
    for j in range(0,len(frames),6):
        sl=slice(j,j+6)
        batch,_=prep(base,stats,states[frames[sl]],{k:v[sl] for k,v in imgs.items()},[ALL[key[0]]]*len(frames[sl]))
        pad,kv=learn.prefix(base,batch)
        tensor=torch.stack([torch.stack([a,b],dim=1) for a,b in kv.to_legacy_cache()],dim=1)
        if not torch.isfinite(tensor).all():raise RuntimeError('Non-finite prefix')
        pieces.append(tensor.cpu().contiguous())
        pads.append(pad.cpu())
    temp=dest.with_suffix('.partial')
    torch.save(dict(kv=torch.cat(pieces),pad=torch.cat(pads),target=torch.from_numpy(target),
                frames=frames.tolist(),prompt=ALL[key[0]],index_sha256=indexsha,stride=STRIDE,slot=key[1]),temp)
    temp.replace(dest)
    print('cached',key,len(frames),dest.stat().st_size,flush=True)

def fit(name,base,stats,indexsha):
    run=FITS/name
    if (run/'config.json').is_file():
        validate(name)
        return
    run.mkdir(exist_ok=True,parents=True)
    tasks=list(ALL) if name=='multi' else [name]
    cache={(k,i):fetch((k,i),indexsha) for k in tasks for i in range(50)}
    policy=base.policy
    policy.requires_grad_(False)
    params=learn.action_parameters(policy)
    assert sum(p.numel() for p in params.values())==693422112
    for p in params.values():
        p.data=p.data.float()
        p.requires_grad_(True)
    m=policy.model
    m.paligemma_with_expert.gemma_expert.train()
    opt=torch.optim.AdamW(params.values(),lr=5e-5,betas=(.9,.95),weight_decay=.01,fused=True)
    rng=np.random.default_rng(SEED+17)
    window=[]
    samples=Counter()
    base.reset()
    start=time.time()
    with (run/'loss.jsonl').open('w',buffering=1) as log:
        for step,keys in enumerate(schedule(name,STEPS),1):
            samples.update(keys)
            offsets=[rng.integers(len(cache[k]['frames'])) for k in keys]
            def gather(label):
                return torch.stack([cache[k][label][i] for k,i in zip(keys,offsets)]).to('cuda')
            kv=gather('kv')
            past=DynamicCache.from_legacy_cache(tuple((kv[:,i,0],kv[:,i,1]) for i in range(kv.shape[1])))
            pad,actions=gather('pad'),gather('target')
            t=m.sample_time(BATCH,'cuda')
            noise=m.sample_noise(actions.shape,'cuda')
            xt=t[:,None,None]*noise+(1-t[:,None,None])*actions
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=m.denoise_step(pad,past,xt,t)
            loss=torch.nn.functional.mse_loss(pred.float(),noise-actions)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
            frac=max(0,(step-90)/(STEPS-90))
            lr=5e-5*min(1.,step/90)*(.1+.9*(1+math.cos(math.pi*frac))/2)
            opt.param_groups[0]['lr']=lr
            opt.step()
            window.append(loss.item())
            if step==1 or step%25==0:
                row=dict(step=step,loss=float(np.mean(window)),lr=lr,grad_norm=norm.item(),elapsed_s=round(time.time()-start,3))
                print(__import__('json').dumps(row,allow_nan=False),file=log)
                print(name,row,flush=True)
                window=[]
    assert set(samples)==set(cache) and len(set(samples.values()))==1
    tmp=run/'expert.partial'
    save_file({n:p.detach().cpu().contiguous() for n,p in params.items()},str(tmp))
    target=run/'expert.safetensors'
    tmp.replace(target)
    write(run/'config.json',dict(model_id='local/l1-vendor-'+name,revision=REVISION,base=base.info,checkpoint_sha256=sha(target),
          index_sha256=indexsha,seed=SEED,step=STEPS,batch=BATCH,stride=STRIDE,chunk=50,replan=20,stats=stats,
          calibration='shared min/max from training split only, six tasks',tasks=tasks,train_episodes=len(cache),
          episode_exposures={k:[samples[(k,i)] for i in range(50)] for k in tasks},
          trainable_parameters=sum(p.numel() for p in params.values()),training_contexts=sum(len(c['pad']) for c in cache.values()),
          method='Frozen PaliGemma, train action expert, projections and time MLP by flow matching',elapsed_s=time.time()-start))

def validate(name):
    root=FITS/name
    config=read(root/'config.json')
    assert config['index_sha256']==sha(ROOT/'index.json') and config['step']==STEPS and config['base']['sha256']==WEIGHTS_SHA256
    assert config['tasks']==(list(ALL) if name=='multi' else [name])
    assert config['checkpoint_sha256']==sha(root/'expert.safetensors')
    return config
def load_fit(name):
    config=validate(name)
    base=fresh()
    params=learn.action_parameters(base.policy)
    tuned=load_file(str(FITS/name/'expert.safetensors'))
    assert params.keys()==tuned.keys()
    with torch.no_grad():
        for n,p in params.items():
            assert p.shape==tuned[n].shape
            p.copy_(tuned[n])
    base.policy.eval()
    base.reset()
    return base,config

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['prefix','fit','verify'])
    ap.add_argument('--name',choices=[*PROMPTS,'multi'])
    ap.add_argument('--rank',type=int,default=0)
    ap.add_argument('--workers',type=int,default=1)
    args=ap.parse_args()
    doc=read(ROOT/'index.json')
    indexsha=sha(ROOT/'index.json')
    assert len(doc['episodes'])==300 and doc['total_frames']==98450 and 0<=args.rank<args.workers
    if args.stage=='prefix':
        base=fresh()
        for r in doc['episodes'][args.rank::args.workers]:
            prefix(base,r,indexsha,doc['train_only_stats'])
    elif args.stage=='fit':
        assert args.name
        fit(args.name,fresh(),doc['train_only_stats'],indexsha)
    else:
        for name in [*PROMPTS,'multi']:print(validate(name)['checkpoint_sha256'])
