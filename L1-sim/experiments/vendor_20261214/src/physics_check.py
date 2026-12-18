"""Read-only checks on saved physics states, in a separate CPU process, written in small batches."""
import concurrent.futures as cf, time, itertools, json, hashlib
from comparison import trial, TASKS, DOMAINS, SEEDS
from dataset import ROOT,sha,read,write
from tasks import VENDOR
RAW=ROOT/'results'/'raw'
DEST=ROOT/'checked'
def examine(key):
    task,domain,seed,actor=key
    p=RAW/f'{task}_{domain}_{seed}_{actor}.json'
    meta=read(p)
    assert meta['robot_xml_sha256']==VENDOR
    assert meta['model_group']==(task if actor=='single' else actor)
    if actor in ('multi','single'):
        fit=read(ROOT/'fits'/meta['model_group']/'config.json')
        assert fit['checkpoint_sha256']==meta['weight_sha256']
    row=trial(RAW,*key,True)
    row.update(meta_hash=sha(p),trajectory_hash=sha(p.with_suffix('.npz')),robot_xml_sha256=VENDOR)
    write(DEST/p.name,row)
    return p.name
if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    expected={f'{t}_{d}_{s}_{a}.json':(t,d,s,a) for t,d,s,a in itertools.product(TASKS,DOMAINS,SEEDS,['base','tuned','multi','single'])}
    remaining=set(expected)-{p.name for p in DEST.glob('*.json')}
    t=time.time()
    with cf.ProcessPoolExecutor(max_workers=4) as workers:
        while remaining:
            now=time.time()
            if now-t>10800:raise TimeoutError
            items=[expected[q] for q in sorted(remaining) if (RAW/q).exists() and now-(RAW/q).stat().st_mtime>5]
            for name in workers.map(examine,items):
                remaining.remove(name)
                if len(remaining)%25==0:print('validated',800-len(remaining),flush=True)
            if len(items)<5:time.sleep(10)
    print('COMPLETE')
