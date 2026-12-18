"""Cross-check all raw policies, independently recomputed metrics and media before packaging."""
from pathlib import Path
from collections import Counter
import numpy as np
import csv,json,os,itertools
from dataset import read,write,sha,ROOT,PROMPTS,PNP,L1,SEEDS
from tasks import VENDOR
from run_transfer import BASE_SHA,TUNED_SHA
assert sha(L1/'assets/xarm/xarm_bimanual.xml')==VENDOR
assert sha(L1/'scene.py')==sha(ROOT/'src/scene.py')==read(ROOT/'identity.json')['scene_sha256']
i=read(ROOT/'index.json')
assert Counter(v['task'] for v in i['episodes'])=={t:50 for t in [*PROMPTS,'pnp']}
assert len(set(x['seed'] for x in i['episodes'])&set(SEEDS))==0
assert read(ROOT/'audit/summary.json')['successful_replays']==250
fits={}
for t in [*PROMPTS,'multi']:
    folder=ROOT/'fits'/t
    m=read(folder/'config.json')
    loss=[json.loads(k) for k in (folder/'loss.jsonl').read_text().splitlines()]
    assert m['index_sha256']==sha(ROOT/'index.json') and m['base']['sha256']==BASE_SHA
    assert m['step']==1800 and m['batch']==12 and m['stride']==8 and m['stats']==i['train_only_stats']
    assert m['tasks']==([t] if t!='multi' else [*PROMPTS,'pnp'])
    assert m['train_episodes']==50*len(m['tasks'])
    assert loss[-1]['step']==1800 and all(np.isfinite(l['loss']) for l in loss)
    assert m['episode_exposures']=={k:[432//len(m['tasks'])]*50 for k in m['tasks']}
    fits[t]=dict(sha=m['checkpoint_sha256'],history=len(loss),tasks=m['tasks'],examples=m['train_episodes'],loss_first=loss[0]['loss'],loss_last=loss[-1]['loss'],steps=1800)
assert len({r['sha'] for r in fits.values()})==6
def weight(k,t=''):
    if k=='base':return BASE_SHA
    if k=='tuned':return TUNED_SHA
    return fits['multi' if k=='multi' else t]['sha']
raw=ROOT/'results/raw'
seen=read(ROOT/'comparison/comparison.json')
rows=list(csv.DictReader(open(ROOT/'comparison/episodes.csv')))
assert len(rows)==len(list((ROOT/'checked').glob('*.json')))==seen['audit']['judge_agreement']==800
trials={}
pressures={}
for r in rows:
    t,d,a=r['task'],r['domain'],r['actor']
    path=raw/r['trace']
    mark=path.with_suffix('.json')
    info=read(mark)
    check=read(ROOT/'checked'/mark.name)
    assert check['trajectory_hash']==sha(path) and check['meta_hash']==sha(mark)
    assert check['weight_sha256']==info['weight_sha256']==r['weight_sha256']==weight(a,t)
    assert info['robot_xml_sha256']==check['robot_xml_sha256']==VENDOR
    assert info['success']==check['success']==int(r['success'])
    trials[t,d,int(r['seed']),a]=info
    if t=='button':
        peak=float(np.load(path)['metrics'][:,0].max())
        g=pressures.setdefault(a+'_'+d,dict(over_18mm=0,wins_over_18mm=0,max_mm=0))
        g['max_mm']=max(g['max_mm'],round(peak*1000,3))
        if peak>.018:g['over_18mm']+=1;g['wins_over_18mm']+=int(r['success'])
assert len(trials)==800
picks=[]
for a in ('base','tuned','multi'):
    for d in ('nominal','dim'):
        runs=[]
        for k in range(20):
            p=ROOT/'pick'/a/(d+'_%02d.json'%k)
            r=read(p)
            assert r['weight_sha256']==weight(a) and r['slot']==k and r['model']==a
            assert r['completed']==(r['placed'] and r['home_streak']>=15)
            assert len(r['obs_hash'])==33
            z=np.load(p.with_suffix('.npz'))['state_action']
            assert z.shape==(660,32) and np.isfinite(z).all()
            runs.append(r)
        picks.append(dict(policy=a,light=d,n=20,**{field:sum(int(r[field]) for r in runs) for field in ('placed','lifted','completed','solver_flagged')}))
different=[]
for d,s in itertools.product(('nominal','dim'),range(20)):
    inits=[read(ROOT/'pick'/a/(d+'_%02d.json'%s)) for a in ('base','tuned','multi')]
    assert all(e['layout']==inits[0]['layout'] for e in inits)
    if len({r['obs_hash'][0] for r in inits})!=1:different.append([d,s])
summary=dict(vendor=VENDOR,verified_new_demos=250,fits=fits,episodes=len(rows),physics_checks=len(rows),flags=seen['audit']['solver_flags'],unequal_image_resets=len(seen['audit']['observation_mismatches']),buttons=pressures,original_pick=picks,original_unequal_image_resets=different)
write(ROOT/'crosscheck.json',summary)
print('checked',len(rows),'five-task episodes and',20*len(picks),'pick episodes')
print(picks)
print(pressures)
