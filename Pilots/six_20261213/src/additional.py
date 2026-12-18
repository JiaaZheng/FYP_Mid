"""Additional single-shift and original grasp comparisons, independent of the five-skill headline."""
from dataset import read,write,ROOT,SEEDS,PROMPTS
from rollouts import EXTRA,scene
from comparison import score_trace
from pathlib import Path
import argparse,csv,numpy as np
ap=argparse.ArgumentParser()
ap.add_argument('--baseline',type=Path,required=True)
a=ap.parse_args()
main=read(ROOT/'comparison/comparison.json')
assert main['audit']['n']==800
def output(name,rows):
    with (ROOT/'comparison'/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def row(t,actor,change,pairs,flags):
    x=np.asarray(pairs,dtype=int)
    assert x.shape==(20,2)
    return dict(task=t,actor=actor,change=change,n=len(x),nominal=int(x[:,0].sum()),shifted=int(x[:,1].sum()),
                lost=int((x[:,0]>x[:,1]).sum()),gained=int((x[:,0]<x[:,1]).sum()),flagged=flags)
rows=[]
factor_trials=[]
first_views={}
pick_trials=[]
view_mismatches=[]
for actor in main['actors']:
    base=(a.baseline/'matched' if actor in ['base','tuned'] else ROOT/'results')/'raw'
    extra=ROOT/'factors/raw'
    for t in PROMPTS:
        for change in EXTRA:
            pairs=[]
            flags=0
            for seed in SEEDS:
                first=read(base/f'{t}_nominal_{seed}_{actor}.json')
                key=f'{t}_{change}_{seed}_{actor}'
                second=read(extra/(key+'.json'))
                expected=scene(t,change,seed)
                for k,v in expected.items():
                    if k=='origin_xy':np.testing.assert_allclose(second[k],v,rtol=0,atol=1e-14)
                    else:assert second[k]==v
                for k in ['actor','prompt','query_noise_seeds','weight_sha256','batch_index','frames','replan','fps']:assert first[k]==second[k]
                with np.load(extra/second['trace']) as tr:
                    assert score_trace(t,expected,tr,key)[0]==second['success']
                flags+=int(second['solver_flagged'])+int(first['solver_flagged'])
                view=second['observation_sha256'][0]
                slot=(t,change,seed)
                if first_views.setdefault(slot,view)!=view:view_mismatches.append([*slot,actor])
                factor_trials.append(dict(task=t,seed=seed,actor=actor,change=change,
                    nominal=int(first['success']),shifted=int(second['success']),
                    nominal_flag=int(first['solver_flagged']),shifted_flag=int(second['solver_flagged']),
                    contact=int(second['any_pad_contact']),bilateral=int(second['any_bilateral_contact']),
                    first_obs_sha256=view,weight_sha256=second['weight_sha256'],trace=second['trace'],prompt=second['prompt']))
                pairs.append([first['success'],second['success']])
            rows.append(row(t,actor,change,pairs,flags))
assert len(factor_trials)==1600 and len(first_views)==400
output('factors.csv',rows)
output('factor_trials.csv',factor_trials)
pick=[]
for actor,path in [('base',ROOT/'pick/base'),('pnp50',a.baseline/'light'),('multi',ROOT/'pick/multi')]:
    pairs=[]
    flags=0
    protocol=read(path/'protocol.json')
    assert protocol.get('paired_seed',protocol.get('seed'))==4107
    assert [protocol[k] for k in ['group','slots','scale','frames','replan','prompt']]==[4,20,.25,660,20,read(a.baseline/'light/protocol.json')['prompt']]
    for i in range(20):
        nominal,dim=(read(path/f'{d}_{i:02d}.json') for d in ['nominal','dim'])
        old=read(a.baseline/'light'/f'nominal_{i:02d}.json')
        assert nominal['layout']==old['layout']
        for k,v in nominal['layout'].items():
            assert dim['layout'][k]==([x*.25 for x in v] if k in ['ambient','diffuse'] else v)
        flags+=sum(int(r['solver_flagged']) for r in [nominal,dim])
        pairs.append([nominal['completed'],dim['completed']])
        for kind,r in [('nominal',nominal),('dim',dim)]:
            assert len(r['obs_hash'])==33
            old=read(a.baseline/'light'/f'{kind}_{i:02d}.json')
            if r['obs_hash'][0]!=old['obs_hash'][0]:view_mismatches.append(['pick_place',kind,i,actor])
            pick_trials.append(dict(actor=actor,slot=i,light=kind,lifted=int(r['lifted']),placed=int(r['placed']),
                completed=int(r['completed']),flagged=int(r['solver_flagged']),first_obs_sha256=r['obs_hash'][0]))
    pick.append(row('pick_place',actor,'main_light_quarter',pairs,flags))
output('pick_place.csv',pick)
assert len(pick_trials)==120
output('pick_trials.csv',pick_trials)
write(ROOT/'comparison/additional_audit.json',dict(factor_rescored=len(factor_trials),pick_trials=len(pick_trials),
     initial_view_mismatches=view_mismatches,flags_in_factors=sum(r['shifted_flag'] for r in factor_trials),
     flags_in_pick=sum(r['flagged'] for r in pick_trials),flagged_column='number of flagged rollouts on both sides of each comparison combined'))
print(pick)
