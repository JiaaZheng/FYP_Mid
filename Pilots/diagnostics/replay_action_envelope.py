"""Replay each scripted demonstration twice using its saved 16-dimensional commands."""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "simulation"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SIM / "reproduce"))
from expert import advance_frame
from tasks import FRAMES, PROMPTS, SEEDS, Score, build

CHANNELS = [f"{arm}_J{j}" if j < 8 else f"{arm}_finger" for arm in ("L", "R") for j in range(1, 9)]


def replay(spec, actions):
    model, data, robot = build(spec)
    judge = Score(spec, model, data)
    states, measurements = [], []
    for frame, action in enumerate(actions):
        states.append(robot.state(data).astype("f4"))
        data.ctrl[:] = robot.controls(action)
        advance_frame(model, data, frame)
        measurements.append(judge.observe(model, data))
    return bool(judge.passed()), np.array(states), np.array(measurements)


def trial(spec, low, high):
    stem = f"{spec['task']}_{spec['domain']}_{spec['seed']}_expert"
    metadata = json.loads((SIM / "raw" / f"{stem}.json").read_text())
    if any(metadata[k] != v for k,v in spec.items()):
        raise ValueError(f"{stem}: layout differs from the predefined manifest")
    with np.load(SIM / "raw" / f"{stem}.npz") as recorded:
        actions = recorded["action"]
        if actions.shape != (FRAMES, 16) or not np.isfinite(actions).all():
            raise ValueError(f"{stem}: invalid actions")
        original_success, states, metrics = replay(spec, actions)
        state_error = np.max(np.abs(states - recorded["state"]))
        metric_error = np.max(np.abs(metrics - recorded["metrics"]))
        if original_success != metadata["success"] or state_error > 1e-7 or metric_error > 1e-7:
            raise ValueError(f"{stem}: original replay disagrees: {state_error=} {metric_error=}")
    # policy.py produces float32 targets after applying its data-derived physical range.
    clipped = np.clip(actions.astype("f8"), low, high).astype("f4")
    changed = actions != clipped
    difference = np.abs(actions - clipped)
    success, _, new_metrics = replay(spec, clipped)
    if not changed.any() and (success != original_success or not np.array_equal(metrics, new_metrics)):
        raise ValueError(f"{stem}: identical commands yielded different outcomes")
    arm_channels = [i for i in range(16) if i not in (7, 15)]
    row = dict(task=spec["task"],domain=spec["domain"],seed=spec["seed"],
               source_success=int(metadata["success"]),replay_success=int(original_success),
               clipped_success=int(success),changed_frames=int(changed.any(axis=1).sum()),
               changed_channels="|".join(CHANNELS[i] for i in np.flatnonzero(changed.any(axis=0))),
               max_joint_correction_rad=float(difference[:,arm_channels].max()),
               max_single_finger_correction_m=float(difference[:,[7,15]].max()),
               state_replay_max_abs_error=float(state_error),metric_replay_max_abs_error=float(metric_error))
    for prefix, trace in (("replay",metrics),("clipped",new_metrics)):
        mech, dx, dy, dz, _, _, streak = trace[-1]
        row.update({f"{prefix}_end_streak_frames":int(streak),f"{prefix}_end_mechanism_m_or_rad":mech,
                    f"{prefix}_end_dx_m":dx,f"{prefix}_end_dy_m":dy,f"{prefix}_end_dz_m":dz,
                    f"{prefix}_any_pad_contact":int(trace[:,4].any()),
                    f"{prefix}_any_bilateral_contact":int(trace[:,5].any())})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "action_envelope_episodes.csv")
    args = parser.parse_args()
    calibration = SIM / "reproduce" / "pnp50_calibration.json"
    stat = json.loads(calibration.read_text())["action"]
    center, scale = np.asarray(stat["center"]), np.asarray(stat["scale"])
    if (center.shape != (16,) or scale.shape != (16,) or not np.all(np.isfinite(center))
            or not np.all(np.isfinite(scale)) or not np.all(scale >= 0)):
        raise ValueError("Expected 16 finite action calibration centers and nonnegative scales")
    specs = json.loads((SIM / "design.json").read_text())["scripted_and_model_conditions"]
    expected = {(task,domain,seed) for task in PROMPTS for domain in ("nominal","ood") for seed in SEEDS}
    keys = {(s["task"],s["domain"],s["seed"]) for s in specs}
    if keys != expected or len(keys) != len(specs):
        raise ValueError("The predefined set of unique scenes is incomplete")
    rows = [trial(s, center-scale, center+scale) for s in specs]
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=args.output.parent,
                                     prefix=".action-envelope-", delete=False) as f:
        temp = Path(f.name)
        try:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(args.output)
    for task in PROMPTS:
        for domain in ("nominal","ood"):
            group = [r for r in rows if r["task"]==task and r["domain"]==domain]
            print(task, domain, sum(r["replay_success"] for r in group),
                  sum(r["clipped_success"] for r in group), len(group))
    print(f"Saved {len(rows)} paired episodes to {args.output}")


if __name__=="__main__":
    main()
