"""Check isolated-factor rollouts against the original vendor study. Invoke from vendor_20261214 with PYTHONPATH=src."""
import sys, os, json, time, csv, concurrent.futures as cf, itertools
from pathlib import Path
import comparison as c
import tasks
from dataset import sha,read
from collections import Counter
vec = {'button':'stiffness','drawer':'drawer_damping','lever':'lever_damping','push':'puck_friction','lift':'block_mass'}
spec0=c.specification
def expected(task,domain,seed):
    a=spec0(task,'nominal',seed)
    b=spec0(task,'ood',seed)
    k={'position':'origin_xy','light':'illumination','physics':vec[task]}[domain]
    a[k]=b[k]
    a['domain']=domain
    return a
c.specification=expected
root=Path("report_factors_20261215")
raw=root/'raw'
ck=read(Path('fits/multi/config.json'))['checkpoint_sha256']
def examine(key):
    t,d,s=key
    f=raw/f'{t}_{d}_{s}_multi.json'
    rec=read(f)
    assert rec['model_group']=='multi' and rec['robot_xml_sha256']==tasks.VENDOR
    assert rec['weight_sha256']==ck and rec['forward_row']==c.TASKS.index(t)
    base=read(Path('results/raw')/f'{t}_nominal_{s}_multi.json')
    assert rec['query_noise_seeds']==base['query_noise_seeds'] and rec['weight_sha256']==base['weight_sha256']
    row=c.trial(raw,t,d,s,'multi',True)
    row['trace_sha256']=sha(f.with_suffix('.npz'))
    row['same_initial_observation']=int(base['observation_sha256'][0]==row['first_observation_sha256'])
    return row
def main():
    assert sha(Path('fits/multi/expert.safetensors'))==ck
    keys=list(itertools.product(c.TASKS,('position','light','physics'),c.SEEDS))
    done={}
    start=time.monotonic()
    with cf.ProcessPoolExecutor(max_workers=3) as pool:
        while len(done)<len(keys):
            if time.monotonic()-start>1500:raise TimeoutError
            jobs=[]
            for k in keys:
                if k in done: continue
                p=raw/f'{k[0]}_{k[1]}_{k[2]}_multi.json'
                if p.exists() and time.time()-p.stat().st_mtime>1: jobs.append(k)
            if jobs:
                for k,r in zip(jobs,pool.map(examine,jobs)):done[k]=r
                print('Independently rescored',len(done),flush=True)
                with open(root/'audit.partial','w') as f:
                    w=csv.DictWriter(f,fieldnames=next(iter(done.values())).keys())
                    w.writeheader()
                    for k in keys:
                        if k in done:w.writerow(done[k])
                (root/'audit.partial').replace(root/'factors.csv')
            if not jobs:time.sleep(6)
    assert len(done)==300
    print('Solver flags',sum(r['solver_flagged'] for r in done.values()))
    print('DONE',sha(root/'factors.csv'),flush=True)
if __name__=='__main__':main()

