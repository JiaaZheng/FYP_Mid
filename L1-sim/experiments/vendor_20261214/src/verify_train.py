"""Check L1 demonstrations without rendering and replay their saved actions in MuJoCo."""
import argparse
import concurrent.futures
import contextlib
import csv
import hashlib
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from tasks import CAMERAS, FPS, FRAMES, PROMPTS, SEEDS, Score, build, commands, layout

TASKS = ("button", "drawer", "lever", "push", "lift")
TEST_SEEDS = set(SEEDS) | set(range(91201,91221))
TEST_XY = {tuple(layout("button",d,s)["origin_xy"]) for s in TEST_SEEDS for d in ("nominal","ood")}


def check(test, message):
    if not test:
        raise ValueError(message)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view("u1")).hexdigest()


def replay(spec, trace):
    # Rebuild the model and integrate logged commands. Never set sim state from the recording.
    model, sim, io = build(spec)
    planned = commands(spec,model,sim,io)
    judge = Score(spec,model,sim)
    arrays = {
        "state": np.empty((FRAMES,16),dtype="f4"), "action": planned,
        "qpos": np.empty((FRAMES,model.nq)), "qvel": np.empty((FRAMES,model.nv)),
        "metrics": np.empty((FRAMES,7))
    }
    check(trace["action"].dtype==trace["state"].dtype==np.float32,"non-float32 training sample")
    check(np.array_equal(planned,trace["action"]), "saved actions differ from planned expert trajectory")
    for i, action in enumerate(trace["action"]):
        arrays["state"][i] = io.state(sim)
        arrays["qpos"][i] = sim.qpos
        arrays["qvel"][i] = sim.qvel
        sim.ctrl[:] = io.controls(action)
        mj.mj_step(model,sim,nstep=10)
        mj.mj_forward(model,sim)
        check(not any(sim.warning.number) and abs(sim.time-(i+1)/FPS)<1e-6,
              f"solver warning or numerical reset at frame {i}")
        arrays["metrics"][i] = judge.observe(model,sim)
    check(judge.passed(),"replayed episode fails the terminal criterion")
    arrays.update(terminal_qpos=sim.qpos,terminal_qvel=sim.qvel)
    errors = {}
    for k,a in arrays.items():
        check(trace[k].shape==a.shape and np.isfinite(trace[k]).all(), f"bad {k} data")
        errors[k+"_max_error"] = float(np.max(np.abs(a-trace[k])))
        check(errors[k+"_max_error"] <= 1e-7, f"replay drift in {k}")
    return errors


def image_checks(folder, state):
    # A temporal consistency statistic, not a claim of pixelwise re-rendering.
    speed = np.linalg.norm(np.diff(state[:,8:15],axis=0),axis=1)
    results = {}
    archive = folder/"rgb.npz"
    source = np.load(archive,allow_pickle=False) if archive.exists() else contextlib.nullcontext()
    with source as streams:
        if streams is not None:
            check(sorted(streams.files)==sorted(CAMERAS),"unexpected camera keys")
        for cam in CAMERAS:
            rgb = streams[cam] if streams is not None else np.load(folder/(cam+".npy"),mmap_mode="r",allow_pickle=False)
            check(rgb.shape==(FRAMES,168,224,3) and rgb.dtype==np.uint8,f"bad RGB format for {cam}")
            thumb = rgb[:,::5,::5,:].astype("f4")
            contrast = thumb.std(axis=(1,2,3))
            motion = np.abs(np.diff(thumb,axis=0)).mean(axis=(1,2,3))
            check(contrast.min()>3 and motion.max()>0, f"blank or frozen {cam}")
            correlation = float(np.corrcoef(speed,motion)[0,1])
            check(correlation>.3, f"poor motion alignment for {cam}: {correlation:.3f}")
            results[cam+"_sha256"] = digest(rgb)
            results[cam+"_min_pixel_std"] = float(contrast.min())
            results[cam+"_motion_correlation"] = correlation
            del rgb
    return results


def verify(item):
    root,task,slot = item
    folder = root/task/f"{slot:02d}"
    try:
        meta=json.loads((folder/"manifest.json").read_text())
        attempt=meta["attempt"]
        check(0<=attempt<100,"training attempt outside assigned range")
        seed=610000+TASKS.index(task)*10000+slot*100+attempt
        spec=layout(task,"nominal",seed)
        check(meta["split"]=="train" and meta["slot"]==slot and meta["layout"]==spec,"incorrect layout")
        check(meta["task"]==PROMPTS[task] and meta["frames"]==FRAMES and meta["fps"]==FPS,"task or time mismatch")
        check(meta["cameras"]==list(CAMERAS) and meta["camera_size_wh"]==[224,168],"wrong camera specification")
        check(seed not in TEST_SEEDS and tuple(spec["origin_xy"]) not in TEST_XY,"test scene overlap")
        result=meta["result"]
        check(result["success"] and not result["solver_flagged"],"unvalidated demonstration")
        history=[json.loads(t) for t in (folder/"attempts.jsonl").read_text().splitlines()]
        check(len(history)==attempt+1 and history[-1]==dict(layout=spec,result=result)
              and all(not h["result"]["success"] for h in history[:-1]),"bad rejection history")
        with np.load(folder/"trajectory.npz",allow_pickle=False) as z:
            trace = {k:z[k] for k in z.files}
        errors = replay(spec,trace)
        metrics=trace["metrics"]
        check(np.array_equal(result["final_metrics"],metrics[-1]) and result["end_streak_frames"]==metrics[-1,6]
              and result["any_pad_contact"]==bool(metrics[:,4].any())
              and result["any_bilateral_contact"]==bool(metrics[:,5].any()),"manifest and contact log conflict")
        return dict(task=task,slot=slot,seed=seed,rejected_attempts=attempt,success=1,
                    solver_flagged=0,final_streak=int(metrics[-1,6]),action_sha256=digest(trace["action"]),
                    state_sha256=digest(trace["state"]),**errors,**image_checks(folder,trace["state"]))
    except Exception as exc:
        raise ValueError(f"Invalid training episode at {folder}: {exc}") from exc


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--task",choices=TASKS,help="limit to one task for smoke tests")
    ap.add_argument("--slots",type=int,default=50,choices=range(1,51),metavar="1..50")
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    start=time.monotonic()
    tasks=[args.task] if args.task else TASKS
    items=[(args.root,t,s) for t in tasks for s in range(args.slots)]
    if args.slots==50:
        for t in tasks:
            slots={p.name for p in (args.root/t).iterdir() if p.is_dir() and not p.name.startswith(".")}
            check(slots=={f"{s:02d}" for s in range(50)},f"incomplete or extra slots for {t}")
    rows=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(verify,items):
            rows.append(row)
            if len(rows)%25==0:
                print(f"Replayed {len(rows)}/{len(items)} episodes",flush=True)
    n=len(rows)
    check(len({r["seed"] for r in rows})==n,"duplicate seeds")
    check(len({r["action_sha256"] for r in rows})==n,"duplicate action streams")
    check(len({r[c+"_sha256"] for r in rows for c in CAMERAS})==n*3,"duplicate RGB streams")
    summary=dict(full_dataset=n==250,episodes=n,counts={t:sum(r["task"]==t for r in rows) for t in tasks},
                 successful_replays=n,solver_flags=0,rejected_attempts=sum(r["rejected_attempts"] for r in rows),
                 unique_train_seeds=n,unique_action_streams=n,unique_rgb_streams=n*3,
                 evaluation_seeds_checked=sorted(TEST_SEEDS),seed_overlap=0,exact_xy_overlap=0,
                 control_steps=n*FRAMES,physics_steps=n*FRAMES*10,rgb_frames=n*FRAMES*3,
                 max_replay_errors={k:max(r[k] for r in rows) for k in rows[0] if k.endswith("_max_error")},
                 min_pixel_std={c:min(r[c+"_min_pixel_std"] for r in rows) for c in CAMERAS},
                 min_motion_correlation={c:min(r[c+"_motion_correlation"] for r in rows) for c in CAMERAS},
                 alignment_check="Per-frame contrast and motion correlation with the right arm, sampled every fifth pixel. No rendering or frame-exact camera registration inferred.",
                 mujoco=mj.__version__,elapsed_seconds=round(time.monotonic()-start,3))
    args.out.mkdir(parents=True,exist_ok=True)
    pending=args.out/"episodes.csv.partial"
    with pending.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(args.out/"episodes.csv")
    pending=args.out/"summary.json.partial"
    pending.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    pending.replace(args.out/"summary.json")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
