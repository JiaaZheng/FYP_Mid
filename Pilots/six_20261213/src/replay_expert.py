"""Replay 200 frozen L1 layouts with and without PnP50 arm and finger bounds."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--suite", type=Path, default=HERE.parent/"suite", help="directory containing tasks.py")
parser.add_argument("--output", type=Path, default=HERE)
args = parser.parse_args()
sys.path.insert(0, str(args.suite.resolve()))
from tasks import FRAMES, PROMPTS, Score, build, commands, layout
from expert import advance_frame

SEEDS = list(range(91201, 91221))
DOMAINS = ("nominal", "ood")
CHANNELS = [f"{side}_{k}" for side in ("L","R") for k in ("J1","J2","J3","J4","J5","J6","J7","finger")]
FINGERS = [7,15]
JOINTS = [i for i in range(16) if i not in FINGERS]
stats = json.loads((args.suite/"pnp50_calibration.json").read_text())["action"]
center, scale = [np.asarray(stats[k], dtype="f4") for k in ("center","scale")]
low, high = center-scale, center+scale


def evaluate(spec, actions):
    m, d, robot = build(spec)
    judge = Score(spec,m,d)
    reset = False
    for i, action in enumerate(actions):
        d.ctrl[:] = robot.controls(action)
        advance_frame(m,d,i)
        reset |= abs(d.time-(i+1)/30)>1e-6
        metrics = judge.observe(m,d)
    return dict(success=int(judge.passed()), contact=int(judge.contact), bilateral=int(judge.both),
                solver_flag=int(reset or any(d.warning.number)), final_mechanism=float(metrics[0]),
                final_dx_m=float(metrics[1]), final_dy_m=float(metrics[2]), final_dz_m=float(metrics[3]),
                final_streak=int(judge.streak))


def trial(spec):
    m,d,io = build(spec)
    row = {k:spec[k] for k in ("task","domain","seed")}
    try:
        targets = commands(spec,m,d,io)
    except ValueError as exc:
        row.update(planning_error=str(exc), action_sha256="", changed_channels="", changed_frames=0,
                   max_arm_change_rad=0., max_finger_change_m=0.)
        for name in ("original","clipped","arm_only","finger_only"):
            row.update({name+"_"+k:0 for k in ("success","contact","bilateral","solver_flag")})
        return row
    if targets.shape != (FRAMES,16) or not np.isfinite(targets).all():
        raise ValueError(f"Invalid planned controls for {spec}")
    limited = np.clip(targets, low, high)
    delta = np.abs(targets-limited)
    row.update(planning_error="", action_sha256=hashlib.sha256(targets.tobytes()).hexdigest(),
               changed_channels="|".join(CHANNELS[i] for i in np.flatnonzero(delta.any(axis=0))),
               changed_frames=int(delta.any(axis=1).sum()), max_arm_change_rad=float(delta[:,JOINTS].max()),
               max_finger_change_m=float(delta[:,FINGERS].max()))
    # Each condition starts from the original object and robot configuration.
    for name, channels in (("original",[]),("clipped",list(range(16))),("arm_only",JOINTS),("finger_only",FINGERS)):
        act = targets.copy()
        act[:,channels] = limited[:,channels]
        result = evaluate(spec,act)
        row.update({name+"_"+key:value for key,value in result.items()})
    return row


def main():
    args.output.mkdir(parents=True,exist_ok=True)
    rows = []
    groups = []
    for task,domain in itertools.product(PROMPTS,DOMAINS):
        group = [trial(layout(task,domain,s)) for s in SEEDS]
        rows.extend(group)
        summary = dict(task=task,domain=domain,n=len(group),
                       planning_failures=sum(bool(r["planning_error"]) for r in group),
                       any_clipping=sum(r["changed_frames"]>0 for r in group),
                       changed_channels=sorted({c for r in group for c in r["changed_channels"].split("|") if c}))
        for variant in ("original","clipped","arm_only","finger_only"):
            summary[variant] = sum(r[variant+"_success"] for r in group)
            summary[variant+"_flagged"] = sum(r[variant+"_solver_flag"] for r in group)
        groups.append(summary)
        print(task,domain,*[summary[k] for k in ("original","clipped","arm_only","finger_only","planning_failures")],flush=True)
    result = dict(seeds=SEEDS, scenes=len(rows), mujoco=mj.__version__, numpy=np.__version__,
                  channel_order=CHANNELS, lower=low.tolist(), upper=high.tolist(),
                  bounds="float32 center ± scale from the PnP50 action calibration",
                  groups=groups)
    for name in ("original","clipped","arm_only","finger_only"):
        result[name+"_successes"] = sum(r[name+"_success"] for r in rows)
        result[name+"_flagged"] = sum(r[name+"_solver_flag"] for r in rows)
    for file in ("expert_episodes.csv","expert_summary.json"):
        target = args.output/file
        tmp = target.with_suffix(".partial")
        if file.endswith(".csv"):
            with tmp.open("w",newline="") as f:
                writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                writer.writeheader()
                writer.writerows(rows)
        else:
            tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        tmp.replace(target)


if __name__=="__main__":
    main()
