"""Feasibility check for each identical evaluation seed, isolated factors and joint OOD."""
from rollouts import scene,configure,PRIMARY,EXTRA
from tasks import Score,commands,build,PROMPTS,SEEDS
from expert import advance_frame
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import csv,sys,hashlib,types
from pathlib import Path
from dataset import ROOT,write
def check(key):
    task,domain,seed=key
    spec=scene(task,domain,seed)
    m,d,io=build(spec)
    configure(types.SimpleNamespace(m=m,spec=spec))
    score=Score(spec,m,d)
    path=commands(spec,m,d,io)
    warning=False
    for i,a in enumerate(path):
        d.ctrl[:]=io.controls(a)
        advance_frame(m,d,i)
        score.observe(m,d)
        warning |= any(d.warning.number)
    return dict(task=task,condition=domain,seed=seed,script_wins=int(score.passed()),
                solver_flags=int(warning),end_streak=score.streak,action_digest=hashlib.sha256(path.tobytes()).hexdigest())
if __name__=='__main__':
    pairs=[(task,domain,s) for task in PROMPTS for domain in PRIMARY+EXTRA for s in SEEDS]
    with ProcessPoolExecutor(max_workers=3) as p:
        results=list(p.map(check,pairs,chunksize=10))
    out=ROOT/'feasibility'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'cases.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,list(results[0]))
        w.writeheader()
        w.writerows(results)
    summary={k:{d:sum(r['script_wins'] for r in results if (r['task'],r['condition'])==(k,d)) for d in PRIMARY+EXTRA} for k in PROMPTS}
    print(summary,flush=True)
    write(out/'totals.json',dict(n=len(results),passes=sum(x['script_wins'] for x in results),solver_flags=sum(x['solver_flags'] for x in results),counts=summary))
