"""Summarize isolated MuJoCo FK output and compare it to the matching raw input."""
import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import quantiles


def angular_distance(a, b):
    dot = abs(sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x*x for x in a) * sum(y*y for y in b)))
    return math.degrees(2 * math.acos(min(1., dot)))


def p95(values):
    return quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]


def excursion(positions):
    return max(math.dist(positions[0], pos) for pos in positions) * 1000


def summarize(log, input_path):
    frames = [json.loads(s[6:]) for s in log.read_text().splitlines() if s.startswith("FRAME ")]
    raw = {r["host_monotonic_ns"]/1e9: r for r in map(json.loads, input_path.read_text().splitlines())}
    groups = []
    for active, segment in itertools.groupby(frames, key=lambda f: tuple(f["active"])):
        rows = list(segment)
        if not any(active) or len(rows) < 2:
            continue
        sides = {}
        for i, side in enumerate(("left", "right")):
            states = [f["sides"][i] for f in rows]
            inputs = [raw[f["t"]]["poses_raw"][side] for f in rows]
            sides[side] = dict(
                hand_excursion_mm=excursion([p[:3] for p in inputs]),
                tcp_excursion_mm=excursion([s["pos"] for s in states]),
                tcp_max_up_mm=1000*max(s["pos"][2]-states[0]["pos"][2] for s in states),
                hand_rotation_deg=max(angular_distance(inputs[0][3:], p[3:]) for p in inputs),
                tcp_rotation_deg=max(angular_distance(states[0]["quat"], s["quat"]) for s in states),
                target_error_p95_mm=p95([s["err_mm"] for s in states]),
                target_angle_error_p95_deg=p95([s["err_deg"] for s in states]))
        groups.append(dict(grips=active, frames=len(rows), sides=sides))
    return dict(fresh_frames=len(frames), all_finite_and_within_joint_limits=bool(frames) and all(
        f["valid"] for f in frames), segments=groups, finger_range_mm={
            side: [1000*op(f["sides"][i]["finger_m"] for f in frames) for op in (min,max)]
            for i,side in enumerate(("left","right")) if frames})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.log, args.raw), indent=2))
