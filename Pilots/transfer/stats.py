from pathlib import Path
from collections import Counter
from math import comb, sqrt
import json,csv,itertools,sys
base=Path(__file__).parent
root=base/'incoming' if (base/'incoming').is_dir() else base
tasks=['button','drawer','lever','push','lift']
domains=['nominal','ood']
seeds=list(range(91201,91221))
def read(p):
    return json.loads(p.read_text())
def wilson(x,n):
    z=1.95996398454
    p=x/n
    m=(p+z*z/(2*n))/(1+z*z/n)
    d=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [round(100*max(0,m-d),1),round(100*min(1,m+d),1)]
def paired(a,b):
    assert len(a)==len(b)
    both=sum(i and j for i,j in zip(a,b))
    lost=sum(a)-both
    gain=sum(b)-both
    discord=lost+gain
    p=min(1,2*sum(comb(discord,j) for j in range(min(lost,gain)+1))/2**discord)
    return dict(first=sum(a),second=sum(b),n=len(a),both=both,first_only=lost,second_only=gain,
                neither=len(a)-both-lost-gain,delta_pp=round((gain-lost)/len(a)*100,2),exact_mcnemar_p=round(p,6))
def inspect(entries):
    n=len(entries)
    valid=[r for r in entries if not r['solver_flagged']]
    return dict(n=n,wins=sum(r['success'] for r in entries),rate=sum(r['success'] for r in entries)/n,
                ci=wilson(sum(r['success'] for r in entries),n),valid=len(valid),valid_wins=sum(r['success'] for r in valid),
                touch=sum(r['contact_300hz_steps']>0 for r in entries),
                both=sum(r['bilateral_300hz_steps']>0 for r in entries),
                reached=sum(r['max_end_streak_frames']>=(30 if r['task']=='lift' else 15) for r in entries))
def process():
    all_runs={}
    for group,name in [('matched','base'),('matched','tuned'),('swapped','tuned')]:
        key='swap' if group=='swapped' else name
        records={}
        for path in (root/group/'raw').glob('*_'+name+'.json'):
            r=read(path)
            ident=(r['task'],r['domain'],r['seed'])
            assert ident not in records and r['actor']==name and r['frames']==300
            records[ident]=r
        assert set(records)==set(itertools.product(tasks,domains,seeds)),(key,len(records))
        all_runs[key]=records
    by_approach={}
    pairs={}
    for mode,runs in all_runs.items():
        by_approach[mode]={}
        for t in tasks+['total']:
            by_approach[mode][t]={}
            for d in domains:
                values=[r for (task,domain,seed),r in runs.items() if (t=='total' or t==task) and d==domain]
                by_approach[mode][t][d]=inspect(values)
            ordered=[(task,seed) for task in tasks if task==t or t=='total' for seed in seeds]
            pairs[mode+'_'+t]=paired(*[[runs[task,d,seed]['success'] for task,seed in ordered] for d in domains])
    for t in tasks:
        for d in domains+['all']:
            order=[(t,dom,s) for dom in domains if d==dom or d=='all' for s in seeds]
            for first,second in [('base','tuned'),('tuned','swap')]:
                pairs[first+'_'+second+'_'+t+'_'+d]=paired(*[[all_runs[k][idx]['success'] for idx in order] for k in (first,second)])
    for k,r in all_runs['tuned'].items():
        ctrl=all_runs['swap'][k]
        assert r['prompt']!=ctrl['prompt'] and r['prompt_tokens_sha256'][0]!=ctrl['prompt_tokens_sha256'][0]
        for attr in ['batch_index','query_noise_seeds','weight_sha256','origin_xy','illumination','stiffness','drawer_damping','lever_damping','puck_friction','block_mass']:
            assert r[attr]==ctrl[attr],(attr,k)
    light={d:[read(root/'light'/f'{d}_{i:02d}.json') for i in range(20)] for d in ['nominal','dim']}
    for a,b in zip(light['nominal'],light['dim']):
        for k in a['layout']:
            if k in ['diffuse','ambient']:
                assert [v*.25 for v in a['layout'][k]]==b['layout'][k]
            else: assert a['layout'][k]==b['layout'][k]
        assert a['obs_hash'][0]!=b['obs_hash'][0]
    lcomp={k:paired(*[[r[k] for r in records] for records in light.values()]) for k in ['lifted','placed','completed']}
    lcomp['solver_flags']=sum(r['solver_flagged'] for v in light.values() for r in v)
    combined=dict(arms=by_approach,paired=pairs,light=lcomp)
    (root/'comparisons.json').write_text(json.dumps(combined,indent=2))
    with (base/'expert'/'expert_episodes.csv').open(newline='') as f:
        expert = list(csv.DictReader(f))
    assert len(expert)==200 and {(x['task'],x['domain'],int(x['seed'])) for x in expert}==set(itertools.product(tasks,domains,seeds))
    with (root/'success_rates.csv').open('w',newline='') as target:
        out=csv.writer(target)
        out.writerow(['task','condition','n_each','tuned_wins','tuned_pct','tuned_95_low_pct','tuned_95_high_pct','base_wins','base_pct','swapped_prompt_wins','swapped_prompt_pct','tuned_contact','tuned_bilateral','script_wins','script_clipped_wins','script_arm_only_wins','script_finger_only_wins'])
        for t in tasks+['total']:
            for d in domains:
                f,b,w=[by_approach[k][t][d] for k in ['tuned','base','swap']]
                ref=[r for r in expert if r['domain']==d and (t=='total' or r['task']==t)]
                assert len(ref)==f['n']==b['n']==w['n']
                def score(record):
                    return [record['wins'], round(record['rate'] * 100,2)]
                out.writerow([t,d,f['n'],*score(f),*(f['ci'] if t!='total' else ['','']),*score(b),*score(w),f['touch'],f['both'],
                              *[sum(int(r[k+'_success']) for r in ref) for k in ['original','clipped','arm_only','finger_only']]])
    print('Primary',[(k,[by_approach[k]['total'][d]['wins'] for d in domains]) for k in by_approach])
    for t in tasks:
        print(t,*[(k,[by_approach[k][t][d]['wins'] for d in domains]) for k in by_approach],pairs['tuned_'+t])
    print('light',lcomp,'prompt',pairs['tuned_swap_button_all'])
if __name__=='__main__':
    process()
