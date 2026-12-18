"""Validate replay noise and flow outputs against the input batch used in the archived evaluation."""
from rollouts import actor_model, infer
from run_transfer import Rollout,layout
from dataset import ROOT,read,write,PROMPTS
import numpy as np, torch,sys
from pathlib import Path
old=Path(sys.argv[1])/'matched'/'raw'
seed=91201
trials=[Rollout(layout(t,'nominal',seed)) for t in PROMPTS]
try:
    obs=[t.observe() for t in trials]
    model,config=actor_model('base')
    ids=[(seed*100,i) for i in range(5)]
    act,tokens=infer(model,config['stats'],obs,list(PROMPTS.values()),ids)
    rows=[]
    for i,(k,tr) in enumerate(zip(PROMPTS,trials)):
        row=read(old/f'{k}_nominal_{seed}_base.json')
        with np.load(old/row['trace']) as z:
            delta=float(np.max(np.abs(act[i,:20]-z['action'][:20])))
        rows.append(dict(task=k,rgb_state_prompt_match=row['observation_sha256'][0]==tr.hashes[0],
                       token_match=row['prompt_tokens_sha256'][0]==tokens[i],max_delta=delta))
    print(rows,flush=True)
    write(ROOT/'inference_sanity.json',rows)
    assert all(r['token_match'] and r['rgb_state_prompt_match'] and r['max_delta']<1e-5 for r in rows)
finally:
    for t in trials:t.renderer.close()
