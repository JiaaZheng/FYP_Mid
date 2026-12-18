"""Matched evaluation. Never use action scripts to steer a policy."""
import os
if __import__('sys').platform.startswith('linux'):
    os.environ.setdefault('MUJOCO_GL','egl')
import argparse,time
from pathlib import Path
import numpy as np
from dataset import ROOT,ALL,PROMPTS,SEEDS,read,write
from run_transfer import Rollout,layout,REPLAN,FRAMES,BASE_SHA,TUNED_SHA
PRIMARY=['nominal','ood']
EXTRA=['position','light','physics','color']
FIELDS={'button':'stiffness','drawer':'drawer_damping','lever':'lever_damping','push':'puck_friction','lift':'block_mass'}
def scene(task,domain,seed):
    if domain in PRIMARY:return layout(task,domain,seed)
    assert domain in EXTRA
    a=layout(task,'nominal',seed)
    b=layout(task,'ood',seed)
    if domain=='color':
        # The button and lift prompts name the object's colour. Multiplicative scaling preserves the named hue.
        a['target_rgb_scale']=0.5
    else:
        attr=dict(position='origin_xy',light='illumination',physics=FIELDS[task])[domain]
        a[attr]=b[attr]
    a['domain']=domain
    return a
def configure(trial):
    if 'target_rgb_scale' in trial.spec:trial.m.geom('target').rgba[:3]*=trial.spec['target_rgb_scale']
def infer(base,stats,obs,texts,ids):
    from finetune import prep,learn,torch,MODEL_VIEWS
    states=np.stack([v['state'] for v in obs])
    views={k:np.stack([v[k] for v in obs]) for k in MODEL_VIEWS}
    batch,tok=prep(base,stats,states,views,texts)
    # Recreate the same [5,50,32] Gaussian sample per seed/query as in the frozen baseline.
    # Preserve each task's original noise row, including in specialist batches of five scenes.
    assert len(ids)==len(texts)==5
    noise_by_seed={}
    cfg=base.policy.config
    with torch.inference_mode():
        for seed,idx in ids:
            if seed not in noise_by_seed:
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                noise_by_seed[seed]=base.policy.model.sample_noise((5,cfg.chunk_size,cfg.max_action_dim),"cuda")
        noise=torch.stack([noise_by_seed[seed][idx] for seed,idx in ids])
        raw=base.policy.predict_action_chunk(batch,noise=noise)[:,:,:16].float().cpu().numpy()
    act=learn.physical(raw,stats['action'])
    if act.shape!=(len(obs),50,16) or not np.isfinite(act).all():raise RuntimeError('Bad policy output')
    return act,tok
def actor_model(name):
    from finetune import load_fit, fresh, learn
    from dataset import PNP,sha
    if name in ['base','tuned']:
        base=fresh()
        stats=read(Path(__file__).parent/'pnp50_calibration.json')
        if name=='tuned':
            from safetensors.torch import load_file
            artifact=PNP/'policy/expert.safetensors'
            assert sha(artifact)==TUNED_SHA
            tensors=load_file(str(artifact))
            params=learn.action_parameters(base.policy)
            assert set(tensors)==set(params)
            for k,p in params.items():p.data.copy_(tensors[k])
            assert stats==read(PNP/'policy/config.json')['stats']
        base.reset()
        base.policy.eval()
        return base,{'model_id':'local/archived-'+name,'checkpoint_sha256':TUNED_SHA if name=='tuned' else BASE_SHA,'stats':stats}
    return load_fit(name)
def batches(name,domains):
    if name in ('multi','base','tuned'):
        return [[(t,dom,s) for t in PROMPTS] for s in SEEDS for dom in domains]
    return [[(name,dom,s) for s in SEEDS[i:i+5]] for i in range(0,len(SEEDS),5) for dom in domains]

def run(name,domains,out,rank,workers,stop_when=None):
    actor=name if name in ['base','tuned','multi'] else 'single'
    raw=out/'raw'
    raw.mkdir(parents=True,exist_ok=True)
    # Completed individual evaluations can be reused only in this experiment root
    # with byte-verified weights and the same train index, robot, scene and model group.
    if actor=='single':
        import tasks
        from dataset import sha
        model_root=ROOT/'fits'/name
        config=read(model_root/'config.json')
        files=[raw/f'{t}_{d}_{s}_{actor}.json' for group in batches(name,domains)[rank::workers] for t,d,s in group]
        if files and all(path.is_file() and path.with_suffix('.npz').is_file() for path in files):
            assert sha(model_root/'expert.safetensors')==config['checkpoint_sha256']
            assert sha(ROOT/'index.json')==config['index_sha256']
            for path in files:
                doc=read(path)
                assert doc['robot_xml_sha256']==tasks.VENDOR and doc['model_group']==name
                assert doc['weight_sha256']==config['checkpoint_sha256'] and doc['trace']==path.with_suffix('.npz').name
            print('Verified completed evaluation for',name,len(files),flush=True)
            return
    base,config=actor_model(name)
    weight=config['checkpoint_sha256']
    for group in batches(name,domains)[rank::workers]:
        if stop_when is not None and stop_when.exists():return
        paths=[raw/f'{t}_{d}_{s}_{actor}.json' for t,d,s in group]
        done=[]
        for file in paths:
            if file.exists():
                old=read(file)
                if old['weight_sha256']!=weight:raise RuntimeError(f'Stale output {file}')
                if old.get('model_group')==name and file.with_suffix('.npz').is_file():done.append(file)
        if len(done)==len(paths):continue
        start=time.monotonic()
        base.reset()
        trials=[Rollout(scene(*key)) for key in group]
        indices=[list(PROMPTS).index(t) for t,_,_ in group]
        try:
            for t in trials:configure(t)
            tokens=[[] for _ in group]
            noise=[[] for _ in group]
            for f in range(0,FRAMES,REPLAN):
                ids=[(seed*100+f//REPLAN,k) for (_,_,seed),k in zip(group,indices)]
                obs=[t.observe() for t in trials]
                act,tok=infer(base,config['stats'],obs,[t.prompt for t in trials],ids)
                for j,tr in enumerate(trials):
                    tokens[j].append(tok[j])
                    noise[j].append(ids[j][0])
                    for delta in range(REPLAN):tr.step(f+delta,act[j,delta])
            elapsed=time.monotonic()-start
            for j,(tr,k,path) in enumerate(zip(trials,indices,paths)):
                tr.save(raw,actor,weight,k,noise[j],tokens[j],elapsed)
                meta=read(path)
                meta.update(robot_xml_sha256=__import__("tasks").VENDOR,policy=config['model_id'],model_group=name,
                            calibration='PnP50' if actor in ['base','tuned'] else 'joint-training-split',
                            noise_row=k,forward_row=j,forward_batch=group)
                write(path,meta)
        finally:
            for tr in trials:tr.renderer.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',choices=[*PROMPTS,'multi','base','tuned'])
    p.add_argument('--extra',action='store_true')
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    opts=p.parse_args()
    assert 0<=opts.rank<opts.workers
    run(opts.name,EXTRA if opts.extra else PRIMARY,ROOT/('factors' if opts.extra else 'results'),opts.rank,opts.workers)
