"""Associate MuJoCo diagnostic messages with the immediately following completed trial."""
import json
import re
from pathlib import Path
import numpy as np

def audit_solver(root,rows):
    flagged=set()
    events=[]
    for actor in ["expert","model"]:
        pending=[]
        for line in (root/"logs"/f"{actor}.log").read_text().splitlines():
            if "WARNING:" in line:
                pending.append(line.strip())
            match=re.fullmatch(r"(\w+)_(nominal|ood)_(\d+)_(expert|model) (True|False) [\d.]+",line)
            if not match: continue
            task,domain,seed,source=match.groups()[:4]
            key=(task,source,domain,int(seed))
            assert key in rows and source==actor
            for msg in pending:
                events.append(dict(task=task,domain=domain,seed=int(seed),actor=actor,message=msg))
                flagged.add(key)
            pending=[]
        if pending: raise ValueError(f"Unassigned solver warning: {pending}")
    for key,r in rows.items():
        if r["task"] not in ("push","lift"): continue
        metrics=np.load(root/"raw"/r["trace"])["metrics"]
        dz=metrics[:,3]
        # A freely falling object teleporting back to the table is observable in stored positions.
        jumps=np.flatnonzero((dz[:-1]<-1)&(dz[1:]>-.1)&(np.diff(dz)>1))
        if len(jumps):
            flagged.add(key)
            events.append(dict(task=r["task"],actor=r["actor"],domain=r["domain"],seed=r["seed"],
                evidence="abrupt return from below tabletop",poststep_frame_indices=(jumps+1).tolist()))
    groups=[]
    for t,a,d in sorted(set(k[:3] for k in rows)):
        subset=[(k,r) for k,r in rows.items() if k[:3]==(t,a,d)]
        valid=[r for k,r in subset if k not in flagged]
        groups.append(dict(task=t,actor=a,domain=d,attempts=len(subset),solver_flagged=len(subset)-len(valid),
                           valid_trials=len(valid),valid_successes=sum(r["success"] for r in valid)))
    (root/"solver_diagnostics.json").write_text(json.dumps(dict(completed_trials=len(rows),expected_trials=100,events=events,groups=groups),indent=2)+"\n")
    return flagged
