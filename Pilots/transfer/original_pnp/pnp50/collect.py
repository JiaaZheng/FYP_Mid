"""Balanced L1 PnP capture with a predeclared, separate evaluation split."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from expert import rollout
from scene import CAMERAS

ROOT = Path(__file__).resolve().parents[1] / "experiments/pnp50_v1"
TASK = "Pick up the object with the right gripper, place it in the blue tray, and return to the starting pose."
SHAPES = [
    ("cube", "box", (.016, .016, .016)),
    ("brick", "box", (.022, .013, .014)),
    ("cylinder", "cylinder", (.016, .021)),
    ("puck", "cylinder", (.020, .012)),
    ("tall_block", "box", (.013, .014, .023)),
]
COLORS = [[.87,.15,.08],[.90,.56,.07],[.13,.66,.28],[.63,.22,.66],[.08,.60,.65]]
HEIGHT, WIDTH = 168, 224


def layout_for(split, slot, attempt=0):
    seed = {"train":10000, "test":9000000}[split] + slot * 100 + attempt
    rng = np.random.default_rng(seed)
    name, geom, size = SHAPES[slot % len(SHAPES)]
    obj = rng.uniform([.295,-.311], [.362,-.251])
    tray = rng.uniform([.345,-.170], [.412,-.137])
    direction = np.r_[rng.uniform(-.55,.55,2), -1.]
    tint = rng.uniform(.83,1.04,3)
    return dict(split=split, slot=slot, seed=seed, object=name, multiccd=(name == "puck"), geom=geom, size=list(size),
                object_xy=obj.tolist(), tray_xy=tray.tolist(), yaw=rng.uniform(-.35,.35),
                color=COLORS[int(rng.integers(len(COLORS)))],
                light_dir=(direction/np.linalg.norm(direction)).tolist(),
                diffuse=(rng.uniform(.48,.91)*tint).tolist(), ambient=(rng.uniform(.16,.35)*tint).tolist())


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def capture(layout, dest):
    renderer = None
    states, actions, phases = [], [], []
    images = {}
    def frame(model, data, state, action, phase):
        nonlocal renderer
        if renderer is None:
            renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
            for cam in CAMERAS:
                images[cam] = np.lib.format.open_memmap(dest/f"{cam}.npy", mode="w+", dtype="u1",
                                                         shape=(469,HEIGHT,WIDTH,3))
        for cam in CAMERAS:
            renderer.update_scene(data, camera=cam)
            images[cam][len(states)] = renderer.render()
        states.append(state.astype("f4"))
        actions.append(action)
        phases.append(phase)
    try:
        result = rollout(seed=layout["seed"], layout=layout, on_frame=frame)
    finally:
        if renderer is not None:
            renderer.close()
    if not result["success"] or len(states) != 469:
        raise RuntimeError(f"Capture replay changed: {result}")
    for cam, arr in images.items():
        if min(arr[t].std() for t in [0,200,468]) < 3:
            raise ValueError(f"Invalid RGB stream {cam}")
        arr.flush()
    np.savez(dest/"trajectory.npz", state=states, action=actions, phase=phases)
    write_json(dest/"manifest.json", dict(layout=layout, result=result, task=TASK))


def collect(split, slot):
    dest = ROOT/split/f"{slot:02d}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if (dest/"manifest.json").exists():
        return
    tmp = dest.with_name(dest.name+".working")
    tmp.mkdir(exist_ok=True)
    for attempt in range(100):
        layout = layout_for(split, slot, attempt)
        try:
            result = rollout(seed=layout["seed"], layout=layout)
        except RuntimeError as exc:
            result = dict(success=False, error=str(exc))
        with (tmp/"attempts.jsonl").open("a") as f:
            f.write(json.dumps(dict(layout=layout, result=result))+"\n")
        if result["success"]:
            if split == "train":
                capture(layout, tmp)
            else:
                write_json(tmp/"manifest.json", dict(layout=layout, expert_feasibility=result, task=TASK))
            tmp.rename(dest)
            print(split, slot, layout["seed"], flush=True)
            return
    raise RuntimeError(f"No feasible scene for slot {slot}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["train","test"])
    ap.add_argument("start", type=int)
    ap.add_argument("step", type=int)
    args = ap.parse_args()
    for slot in range(args.start, 50 if args.split == "train" else 20, args.step):
        collect(args.split, slot)
