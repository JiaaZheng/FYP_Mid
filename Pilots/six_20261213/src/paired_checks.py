"""Compare specialists with the joint model. Work only from immutable primary trial rows."""
from pathlib import Path
from breakdown import bootstrap,emit_csv
import json,csv,sys,itertools
root=Path(sys.argv[1])
out=root/'breakdown'
info=json.loads((root/'comparison/comparison.json').read_text())
tasks,seeds,domains=map(info.get,('tasks','seeds','domains'))
actors=info['actors']
rows={(r['task'],r['domain'],int(r['seed']),r['actor']):r for r in csv.DictReader((root/'comparison/episodes.csv').open())}
assert len(rows)==800
bad=[]
for t,d,s in itertools.product(tasks,domains,seeds):
    a=[rows[t,d,s,k] for k in actors]
    assert len({r['first_state_sha256'] for r in a})==1
    if len({r['first_observation_sha256'] for r in a})!=1:bad.append((t,d,s))
assert set(bad)=={(v['task'],v['domain'],v['seed']) for v in info['audit']['observation_mismatches']}
def value(t,d,s,k):return int(rows[t,d,s,k]['success'])
def selection(which,t,d,s):
    if which=='equal_observations':return (t,d,s) not in bad
    if which=='both_conditions_equal':return all((t,c,s) not in bad for c in domains)
    if which.startswith('except_'):return t!=which.removeprefix('except_')
    return True
report=[]
for rule in ['all','equal_observations','both_conditions_equal']+['except_'+t for t in tasks]:
    for d in domains:
        valid=[(t,s) for t,s in itertools.product(tasks,seeds) if selection(rule,t,d,s)]
        c={k:sum(value(t,d,s,k) for t,s in valid) for k in actors}
        gap=(c['multi']-c['single'])*100/len(valid)
        report.append(dict(selection=rule,domain=d,n=len(valid),**c,shared_minus_specialist_pp=gap))
emit_csv(out/'sensitivity.csv',report)
contrast=[]
dd={}
for d in domains:
    dd[d]=[sum(value(t,d,s,'multi')-value(t,d,s,'single') for t in tasks) for s in seeds]
dd['ood_minus_nominal']=[o-n for n,o in zip(dd['nominal'],dd['ood'])]
for key,diffs in dd.items():
    lo,hi=bootstrap(diffs,len(tasks))
    contrast.append(dict(shared_minus_specialist=key,estimate_pp=sum(diffs)*100/(len(tasks)*len(seeds)),low_pp=lo,high_pp=hi))
emit_csv(out/'contrasts.csv',contrast)
print(contrast, 'mismatched layouts:',len(bad))
# Apply exclusions only when comparing observations within one condition across actors.
# Different conditions intentionally have different images.
if (root/'comparison/factor_trials.csv').is_file():
    controls=[]
    for table in ['factor_trials','pick_trials']:
        rows=list(csv.DictReader((root/f'comparison/{table}.csv').open()))
        for col in (['position','light','color','physics'] if table=='factor_trials' else ['nominal','dim']):
            pick=table=='pick_trials'
            key=lambda r: (r['slot'],) if pick else (r['task'],r['seed'])
            sample=[r for r in rows if r['light' if pick else 'change']==col]
            same={}
            for r in sample:same.setdefault(key(r),set()).add(r['first_obs_sha256'])
            matched=[r for r in sample if len(same[key(r)])==1]
            for actor in sorted({v['actor'] for v in sample}):
                keep=[r for r in matched if r['actor']==actor]
                wins=sum(int(r['completed' if pick else 'shifted']) for r in keep)
                controls.append(dict(dataset=table,condition=col,actor=actor,original_n=len(same),matched_n=len(keep),wins=wins,matched_pct=round(100*wins/len(keep),2)))
    emit_csv(out/'control_sensitivity.csv',controls)
