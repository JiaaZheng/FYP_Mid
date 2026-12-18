"""Check locally packaged metadata against scores; no GPU, simulator or checkpoints needed."""
import csv, hashlib, json, sys
from collections import Counter
from pathlib import Path
R=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent.parent
def read(p):return json.loads(p.read_text())
def sheet(p):return list(csv.DictReader(p.open()))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
C=R/'comparison'
info=read(C/'comparison.json')
weights=info['weights']
assert len(sheet(C/'episodes.csv'))==info['audit']['n']==info['audit']['judge_agreement']==800
assert len(read(R/'index.json')['episodes'])==300
for t in [*info['tasks'],'multi']:
    c=read(R/'fits'/t/'config.json')
    assert c['index_sha256']==digest(R/'index.json')
    assert c['checkpoint_sha256']==weights['multi' if t=='multi' else 'single']['button' if t=='multi' else t]
    assert c['step']==1800 and c['batch']==12
    assert c['train_episodes']==(300 if t=='multi' else 50)
    assert {n for g in c['episode_exposures'].values() for n in g}=={72 if t=='multi' else 432}
rows=sheet(C/'factor_trials.csv')
assert len(rows)==1600
tally=Counter()
observations={}
for row in rows:
    t,d,a,s=row['task'],row['change'],row['actor'],int(row['seed'])
    fx=R/'factors/raw'/f'{t}_{d}_{s}_{a}.json'
    rec=read(fx)
    assert (rec['task'],rec['domain'],rec['actor'],rec['seed'])==(t,d,a,s)
    assert rec['prompt']==row['prompt'] and rec['trace']==row['trace']==fx.stem+'.npz'
    assert rec['weight_sha256']==row['weight_sha256']==weights[a][t]
    assert rec['base_sha256']==weights['base'][t]
    assert rec['query_noise_seeds']==[s*100+i for i in range(15)]
    assert rec['observation_sha256'][0]==row['first_obs_sha256']
    assert rec['success']==int(row['shifted']) and rec['solver_flagged']==int(row['shifted_flag'])
    assert rec['any_pad_contact']==int(row['contact']) and rec['any_bilateral_contact']==int(row['bilateral'])
    key=t,d,a,s
    assert key not in observations
    observations[key]=row
    tally[a,t,d]+=int(row['shifted'])
assert len(tally)==80
for row in sheet(C/'factors.csv'):
    k=row['actor'],row['task'],row['change']
    assert int(row['n'])==20 and tally[k]==int(row['shifted'])
    assert int(row['nominal'])==info['arms'][k[0]][k[1]]['nominal']['wins']
    assert int(row['shifted'])-int(row['nominal'])==int(row['gained'])-int(row['lost'])
assert len(sheet(C/'pick_trials.csv'))==120
for row in sheet(C/'pick_trials.csv'):
    a=row['actor']
    if a=='pnp50':src=R.parent/'Transfer/light'
    else:src=R/'pick'/a
    rec=read(src/('%s_%02d.json'%(row['light'],int(row['slot']))))
    for k in ['lifted','placed','completed']:assert rec[k]==int(row[k])
    assert rec['obs_hash'][0]==row['first_obs_sha256']
for t in info['tasks']:
    audit=read(R/'movies/audit'/f'{t}.json')
    assert audit['seed']==91201 and not audit['archive_test'] and len(audit['panels'])==4
    for item in audit['panels']:
        path=R/'results/raw'/item['stem']
        assert digest(path.with_suffix('.json'))==item['json_sha256']
        assert digest(path.with_suffix('.npz'))==item['trace_sha256']
        assert item['success']==read(path.with_suffix('.json'))['success']
print('Verified 6 model records, 1,600 one-factor records, 120 pick-and-place records and 20 matched video sources.')
