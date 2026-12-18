"""Replay fixed expert actions under three train-only calibration choices. No learned inference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import itertools
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from expert import advance_frame
from tasks import FPS, FRAMES, PROMPTS, SEEDS, Score, build, commands, layout

HERE = Path(__file__).resolve().parent
CAL = HERE/"pnp50_calibration.json"
FIELDS = ["unrestricted", "pnp50", "global", "per_skill"]
CHANNELS = [f"{arm}_{name}" for arm in ("L","R") for name in ("J1","J2","J3","J4","J5","J6","J7","finger")]
FINGERS = [7,15]
ARMS = [i for i in range(16) if i not in FINGERS]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(a):
    return hashlib.sha256(a.astype("<f4",copy=False).tobytes()).hexdigest()


def minmax(values):
    return values.min(axis=0).astype("f8"),values.max(axis=0).astype("f8")


def effective_bounds(lo,hi):
    # Match dataset.get_stats and PnP50 learn.physical: fit in float64, then cast
    # center and scale separately before decoding the normalized endpoints.
    center = ((hi+lo)/2).astype("f4")
    scale = ((hi-lo)/2).astype("f4")
    return np.stack([center-scale, center+scale])


def training_ranges(root, slots):
    stats = json.loads(CAL.read_text())["action"]
    center,scale = [np.asarray(stats[k],dtype="f8") for k in ("center","scale")]
    endpoints = [np.stack([center-scale,center+scale])]
    bounds = {"pnp50":effective_bounds(*endpoints[0])}
    provenance = []
    for index,task in enumerate(PROMPTS):
        episodes = []
        for slot in range(slots):
            folder = root/task/f"{slot:02d}"
            meta = json.loads((folder/"manifest.json").read_text())
            seed = meta["layout"]["seed"]
            expected = 510000+10000*index+slot*100
            check(expected<=seed<expected+100 and seed not in SEEDS and meta["layout"]==layout(task,"nominal",seed),
                  f"Unexpected training layout {folder}")
            check(meta["split"]=="train" and meta["task"]==PROMPTS[task] and meta["slot"]==slot
                  and meta["result"]["success"] and not meta["result"]["solver_flagged"],f"Bad episode {folder}")
            with np.load(folder/"trajectory.npz",allow_pickle=False) as z:
                a = z["action"]
                check(a.shape==(FRAMES,16) and a.dtype==np.float32 and np.isfinite(a).all(),f"Bad actions {folder}")
                check(z["metrics"][-1,6] >= (30 if task=="lift" else 15),f"Unsuccessful {folder}")
            episodes.append(a)
            provenance.append(dict(task=task,slot=slot,seed=seed,action_sha256=fingerprint(a)))
        lo,hi = minmax(np.concatenate(episodes))
        endpoints.append(np.stack([lo,hi]))
        bounds[task] = effective_bounds(lo,hi)
    bounds["global"] = effective_bounds(*minmax(np.concatenate(endpoints)))
    for k in ("seed","action_sha256"):
        check(len({r[k] for r in provenance})==len(provenance), f"Duplicate training {k}")
    return bounds,provenance


def play(spec, act):
    m,d,io = build(spec)
    judge = Score(spec,m,d)
    flagged = False
    for i,a in enumerate(act):
        d.ctrl[:] = io.controls(a)
        advance_frame(m,d,i)
        flagged |= abs(d.time-(i+1)/FPS)>1e-6 or any(d.warning.number)
        metrics = judge.observe(m,d)
    return dict(success=int(judge.passed()),solver_flagged=int(flagged),contact=int(judge.contact),
                bilateral=int(judge.both),end_streak=judge.streak,final_mechanism=float(metrics[0]),
                final_dx_m=float(metrics[1]),final_dy_m=float(metrics[2]),final_dz_m=float(metrics[3]))


def trial(item):
    task,domain,seed,bounds,ref = item
    spec=layout(task,domain,seed)
    m,d,io=build(spec)
    original=commands(spec,m,d,io)
    digest=fingerprint(original)
    check(digest==ref["action_sha256"],f"Expert action hash mismatch {task} {domain} {seed}")
    rows=[]
    for label in FIELDS:
        if label=="unrestricted":
            act=original
        else:
            limits=bounds[task if label=="per_skill" else label]
            act=np.clip(original,*limits)
        diff=np.abs(act-original)
        result=play(spec,act)
        if label in ("unrestricted","pnp50"):
            expected=ref["original_success" if label=="unrestricted" else "clipped_success"]
            check(result["success"]==int(expected),f"Published baseline mismatch {task} {domain} {seed} {label}")
        rows.append(dict(task=task,domain=domain,seed=seed,condition=label,**result,
                         source_sha256=digest,applied_sha256=fingerprint(act),
                         clipped_frames=int(diff.any(axis=1).sum()),clipped_values=int((diff>0).sum()),
                         changed_channels="|".join(CHANNELS[k] for k in np.flatnonzero(diff.any(axis=0))),
                         max_joint_change_rad=float(diff[:,ARMS].max()),max_finger_change_m=float(diff[:,FINGERS].max())))
    return rows


def grouped(rows):
    result={}
    for label in FIELDS:
        group=[r for r in rows if r["condition"]==label]
        success={r["seed"] for r in group if r["success"]}
        reference={r["seed"] for r in rows if r["condition"]=="pnp50" and r["success"]}
        result[label]=dict(n=len(group),successful=sum(r["success"] for r in group),
                           failures=[r["seed"] for r in group if not r["success"]],
                           gained_vs_pnp50=sorted(success-reference),lost_vs_pnp50=sorted(reference-success),
                           solver_flags=sum(r["solver_flagged"] for r in group),
                           any_clipping=sum(r["clipped_frames"]>0 for r in group),
                           max_joint_change_rad=max(r["max_joint_change_rad"] for r in group),
                           max_finger_change_m=max(r["max_finger_change_m"] for r in group))
    return result


def write_table(dest,rows):
    temp=dest.with_suffix(".partial")
    with temp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(dest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True,help="five nominal task folders")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True,help="prior expert/expert_episodes.csv")
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--slots",type=int,default=50,choices=range(1,51),metavar="1..50",help="limit train slots for smoke tests")
    p.add_argument("--seeds",type=int,default=20,choices=range(1,21),metavar="1..20",help="limit matched test seeds for smoke tests")
    args=p.parse_args()
    check(list(SEEDS)==list(range(91201,91221)),"Incorrect frozen seed set")
    bounds,provenance=training_ranges(args.root,args.slots)
    with args.reference.open() as f:
        prior=list(csv.DictReader(f))
    lookup={(r["task"],r["domain"],int(r["seed"])):r for r in prior}
    domains=("nominal","ood")
    check(len(lookup)==len(prior)==200 and set(lookup)==set(itertools.product(PROMPTS,domains,SEEDS)),
          "Incomplete reference layout set")
    keys=list(itertools.product(PROMPTS,domains,SEEDS[:args.seeds]))
    jobs=[(*key,bounds,lookup[key]) for key in keys]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[row for group in pool.map(trial,jobs,chunksize=3) for row in group]
    previous={r["source_sha256"] for r in rows}
    check(len(previous)==len(keys) and not previous.intersection(r["action_sha256"] for r in provenance),
          "Expert scripts overlap or repeat")
    summary=[]
    for t,d in itertools.product(PROMPTS,domains):
        group=[r for r in rows if (r["task"],r["domain"])==(t,d)]
        agg=grouped(group)
        summary.append(dict(task=t,domain=d,**agg))
        print(t,d,*[agg[label]["successful"] for label in FIELDS],flush=True)
    totals={}
    for label in FIELDS:
        group=[r for r in rows if r["condition"]==label]
        totals[label]=dict(successes=sum(r["success"] for r in group),n=len(group),
                           solver_flags=sum(r["solver_flagged"] for r in group),
                           max_joint_change_rad=max(r["max_joint_change_rad"] for r in group),
                           max_finger_change_m=max(r["max_finger_change_m"] for r in group))
    # Platform-specific IK rounding can change puck settling. Require exact agreement
    # with this platform's independent reference rather than a hardcoded pass count.
    for label,field in [('unrestricted','original_success'),('pnp50','clipped_success')]:
        expected=sum(int(lookup[key][field]) for key in keys)
        check(totals[label]["successes"]==expected,"Inconsistent scripted reference")
    result=dict(full_run=args.slots==50 and args.seeds==20,model_inference=False,train_per_skill=args.slots,
                global_episode_count=50+len(provenance),new_action_hashes=len(provenance),unique_training_seeds=len(provenance),
                scene_seeds=SEEDS[:args.seeds],matched_scenes=len(keys),total_replays=len(rows),
                train_vs_test_action_hash_overlap=0,original_scripts_sha256_matches=len(keys),
                software=dict(mujoco=mj.__version__,numpy=np.__version__),channels=CHANNELS,
                bounds_method="Fit train extrema as float64. Use float32 center plus or minus float32 scale at deployment.",
                pnp50_calibration_sha256=hashlib.sha256(CAL.read_bytes()).hexdigest(),
                reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                effective_bounds={k:dict(lower=v[0].tolist(),upper=v[1].tolist()) for k,v in bounds.items()},
                totals=totals,groups=summary)
    args.out.mkdir(parents=True,exist_ok=True)
    write_table(args.out/"episodes.csv",rows)
    write_table(args.out/"training_actions.csv",provenance)
    temp=args.out/"summary.json.partial"
    temp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    temp.replace(args.out/"summary.json")
    print(json.dumps(totals),flush=True)


if __name__=="__main__":
    main()
