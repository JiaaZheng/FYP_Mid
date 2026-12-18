"""Collect 50 successful, nominal, training-only demonstrations per L1 task."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import zipfile

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np

from expert import advance_frame
from tasks import CAMERAS, FPS, FRAMES, PROMPTS, Score, build, commands, layout

HEIGHT, WIDTH = 168, 224
RGB_SHAPE = (FRAMES, HEIGHT, WIDTH, 3)
TASKS = ("button", "drawer", "lever", "push", "lift")
if tuple(PROMPTS) != TASKS or (FRAMES, FPS) != (300, 30):
    raise RuntimeError("Unexpected task suite or recording cadence")


def first_seed(task, slot):
    return 610000 + TASKS.index(task)*10000 + slot*100


def validate(folder, task, slot):
    info = json.loads((folder/"manifest.json").read_text())
    seed = info["layout"]["seed"]
    if (not first_seed(task, slot) <= seed < first_seed(task, slot)+100
            or info["layout"] != layout(task, "nominal", seed)
            or info["task"] != PROMPTS[task] or not info["result"]["success"]
            or info["result"]["solver_flagged"]):
        raise ValueError(f"Incompatible capture in {folder}")
    with np.load(folder/"trajectory.npz", allow_pickle=False) as trace:
        for name, dim in [("state",16), ("action",16), ("metrics",7),
                          ("qpos",25 if task in ("push","lift") else 19)]:
            a = trace[name]
            if a.shape != (FRAMES,dim) or not np.isfinite(a).all():
                raise ValueError(f"Invalid {name} in {folder}")
            if name in ("state","action") and a.dtype != np.float32:
                raise ValueError(f"Invalid {name} dtype")
        if trace["metrics"][-1,6] < (30 if task=="lift" else 15):
            raise ValueError("Incomplete terminal streak")
    def check_stream(cam, rgb):
        if rgb.shape != RGB_SHAPE or rgb.dtype != np.uint8 or min(rgb[i].std() for i in (0,150,299)) < 3:
            raise ValueError(f"Invalid {cam} images in {folder}")
    if (folder/"rgb.npz").is_file():
        with np.load(folder/"rgb.npz",allow_pickle=False) as streams:
            for cam in CAMERAS:
                check_stream(cam,streams[cam])
    else:
        for cam in CAMERAS:
            check_stream(cam,np.load(folder/f"{cam}.npy",mmap_mode="r",allow_pickle=False))


def capture(spec, folder, compress):
    m,d,io = build(spec)
    try:
        action = commands(spec,m,d,io).astype("f4",copy=False)
    except ValueError as exc:
        return dict(success=False, reason=str(exc))
    if action.shape != (FRAMES,16) or not np.isfinite(action).all():
        raise ValueError("Invalid scripted action sequence")
    score = Score(spec,m,d)
    state = np.empty((FRAMES,16),dtype="f4")
    qpos = np.empty((FRAMES,m.nq))
    qvel = np.empty((FRAMES,m.nv))
    metrics = np.empty((FRAMES,7))
    if compress:
        images = {cam:np.empty(RGB_SHAPE,dtype="u1") for cam in CAMERAS}
    else:
        images = {cam:np.lib.format.open_memmap(folder/f"{cam}.npy",mode="w+",dtype="u1",shape=RGB_SHAPE)
                  for cam in CAMERAS}
    renderer = mj.Renderer(m,height=HEIGHT,width=WIDTH)
    try:
        for i,a in enumerate(action):
            state[i] = io.state(d)
            qpos[i], qvel[i] = d.qpos, d.qvel
            for cam,stream in images.items():
                renderer.update_scene(d,camera=cam)
                renderer.render(out=stream[i])
            d.ctrl[:] = io.controls(a)
            advance_frame(m,d,i)
            if any(d.warning.number) or abs(d.time-(i+1)/FPS)>1e-6:
                return dict(success=False, solver_flagged=True, frame=i,
                            warnings=d.warning.number.tolist(), time=float(d.time))
            metrics[i] = score.observe(m,d)
    finally:
        renderer.close()
    result = dict(success=bool(score.passed()), solver_flagged=False, end_streak_frames=int(score.streak),
                  any_pad_contact=score.contact, any_bilateral_contact=score.both,
                  max_contact_joint_value=score.peak, max_height_gain_m=score.peak_z,
                  final_metrics=metrics[-1].tolist())
    if result["success"]:
        if compress:
            with zipfile.ZipFile(folder/"rgb.npz","w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
                for cam,stream in images.items():
                    with archive.open(cam+".npy","w") as out:
                        np.lib.format.write_array(out,stream,allow_pickle=False)
        else:
            for stream in images.values():
                stream.flush()
        np.savez(folder/"trajectory.npz",state=state,action=action,qpos=qpos,qvel=qvel,metrics=metrics,
                 terminal_qpos=d.qpos.copy(),terminal_qvel=d.qvel.copy())
    return result


def collect(root, task, slot, compress=False):
    dest = root/task/f"{slot:02d}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Keep independent workers from publishing the same slot if jobs overlap.
    with (dest.parent/f".{slot:02d}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if dest.exists():
            validate(dest,task,slot)
            return
        started = time.monotonic()
        with tempfile.TemporaryDirectory(dir=dest.parent,prefix=f".{slot:02d}.") as work:
            tmp = Path(work)
            for attempt in range(100):
                seed = first_seed(task,slot)+attempt
                spec = layout(task,"nominal",seed)
                result = capture(spec,tmp,compress)
                with (tmp/"attempts.jsonl").open("a") as f:
                    f.write(json.dumps(dict(layout=spec,result=result),allow_nan=False)+"\n")
                if not result["success"]:
                    print("rejected",task,slot,seed,result,flush=True)
                    continue
                manifest = dict(robot="xarm_bimanual.xml",vendor_sha256=__import__("tasks").VENDOR,layout=spec, task=PROMPTS[task], result=result, split="train", slot=slot,
                                frames=FRAMES, fps=FPS, cameras=list(CAMERAS), camera_size_wh=[WIDTH,HEIGHT],
                                mujoco=mj.__version__, attempt=attempt, rgb_storage="rgb.npz" if compress else "per_camera_npy",
                                alignment="RGB, state, qpos and qvel precede action. Metrics follow each action.")
                (tmp/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
                validate(tmp,task,slot)
                tmp.rename(dest)
                print("train",task,slot,seed,round(time.monotonic()-started,2),flush=True)
                return
        raise RuntimeError(f"No successful demonstration for {task}/{slot:02d}")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--task",choices=TASKS,required=True)
    ap.add_argument("--start",type=int,default=0)
    ap.add_argument("--stride",type=int,default=1)
    ap.add_argument("--compress",action="store_true",help="write a lossless rgb.npz with three camera keys")
    args = ap.parse_args()
    if not 0 <= args.start < 50 or args.stride < 1:
        ap.error("Require a start in 0..49 and a positive stride")
    for slot in range(args.start,50,args.stride):
        collect(args.root,args.task,slot,args.compress)
