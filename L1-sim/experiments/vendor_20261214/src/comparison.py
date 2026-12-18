"""Audit five L1 tasks and compare checkpoints. Reads traces without editing them.

Only NumPy is required. --physics additionally checks the saved states using
MuJoCo and the adjacent audit_results.py and tasks.py, without re-integration.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import sys
from pathlib import Path
import numpy as np

PROMPTS = {
    "button": "Press the yellow spring button down with the right gripper, then release it.",
    "drawer": "Grasp the drawer handle with the right gripper and pull the drawer open toward the robot.",
    "lever": "Turn the blue lever counterclockwise with the right gripper.",
    "push": "Push the puck across the green line along the lane without lifting it.",
    "lift": "Lift the red block vertically with the right gripper and hold it above its starting point.",
}
TASKS = list(PROMPTS)
DOMAINS = ("nominal", "ood")
SEEDS = list(range(91201, 91221))
ORIGINAL = {"base": "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f",
            "tuned": "c4634412267f25d927757d97d9ad94a1870e36e14b086b6690333231b10bda7d"}
METRICS = ["mechanism_q_m_or_rad", "dx_m", "dy_m", "dz_m", "pad_contact", "bilateral", "end_streak_frames"]


def check(cond, label):
    if not cond:
        raise ValueError(label)


def is_hash(h):
    return isinstance(h, str) and re.fullmatch(r'[a-f0-9]{64}', h) is not None


def specification(task, domain, seed):
    shift = domain == "ood"
    xy = np.array([.326, -.28]) + np.random.default_rng(seed).uniform(-.006, .006, 2)
    if shift:
        xy += [.026, .022]
    return dict(task=task, domain=domain, seed=seed, origin_xy=xy.tolist(),
                illumination=[.54, .63, .85] if shift else [.87, .85, .80],
                stiffness=180 if shift else 90, drawer_damping=4.5 if shift else 2.,
                lever_damping=.022 if shift else .009, puck_friction=.85 if shift else .38,
                block_mass=.070 if shift else .035)


def score_trace(task, spec, data, stem):
    """Reconstruct every qualifying frame, using recorded 30 Hz fingertip flags."""
    q, x, y, z, touch, bilateral, streak = data["metrics"].T
    check(np.isin([touch, bilateral], [0, 1]).all() and (bilateral <= touch).all(),
          stem + ": pad flags")
    if task in ("lift", "push"):
        origin = [*spec["origin_xy"], .380 + (.016 if task == "lift" else .012) + .0001]
        delta = data["qpos"][:, 18:21] - origin
        check(np.allclose(delta, data["metrics"][:, 1:4], rtol=0, atol=1e-8), stem + ": xyz")
    else:
        check(np.array_equal(q, data["qpos"][:, 18]), stem + ": mechanism")
    touch = touch.astype(bool)
    bilateral = bilateral.astype(bool)
    ever = np.logical_or.accumulate(touch)
    if task == "button":
        ok = np.logical_or.accumulate(touch & (q >= .008)) & ~touch & (abs(q) < .002)
    elif task == "drawer":
        ok = np.logical_or.accumulate(bilateral) & (q >= .045) & ~touch
    elif task == "lever":
        ok = ever & (q >= np.deg2rad(48)) & ~touch
    elif task == "push":
        speed = np.linalg.norm(data["qvel"][:, 18:21], axis=1)
        ok = (ever & (y >= .050) & (abs(x) <= .025) & (np.maximum.accumulate(z) < .010)
              & ~touch & (speed < .010) & (abs(z) < .004))
    else:
        ok = bilateral & (z >= .050) & (np.hypot(x, y) <= .035)
    indices = np.arange(1, len(ok)+1)
    consecutive = indices - np.maximum.accumulate(np.where(ok, 0, indices))
    check(np.array_equal(streak, consecutive), stem + ": reconstructed streak mismatch")
    threshold = 30 if task == "lift" else 15
    return bool(consecutive[-1] >= threshold), int(consecutive.max() >= threshold)


def trial(raw, task, domain, seed, actor, physics):
    stem = f"{task}_{domain}_{seed}_{actor}"
    meta = json.loads((raw / (stem + ".json")).read_text())
    spec = specification(task, domain, seed)
    check(np.allclose(meta["origin_xy"], spec["origin_xy"], rtol=0, atol=1e-15), stem + ": origin")
    spec["origin_xy"] = meta["origin_xy"]
    fixed = dict(**spec, actor=actor, prompt=PROMPTS[task], fps=30, frames=300, replan=20,
                 sim_hz=300, base_sha256=ORIGINAL["base"], batch_index=TASKS.index(task),
                 batch_order=TASKS, metric_columns=METRICS, trace=stem+".npz",
                 query_noise_seeds=[seed*100+i for i in range(15)])
    if actor in ORIGINAL:
        fixed["weight_sha256"] = ORIGINAL[actor]
    for k, v in fixed.items():
        check(meta[k] == v, f"{stem}: {k} differs from fixed design")
    check(is_hash(meta["weight_sha256"]), stem + ": weight digest")
    for k in ("observation_sha256", "prompt_tokens_sha256"):
        check(len(meta[k]) == 15 and all(is_hash(h) for h in meta[k]), stem + ": " + k)
    with np.load(raw / fixed["trace"], allow_pickle=False) as saved:
        data = {k: saved[k] for k in saved.files}
    free = task in ("lift", "push")
    for k, dim in (("state", 16), ("action", 16), ("metrics", 7), ("contact_substeps", 10),
                   ("qpos", 25 if free else 19), ("qvel", 24 if free else 19)):
        check(data[k].shape == (300, dim) and np.isfinite(data[k]).all(), stem + ": " + k)
    sub, met = data["contact_substeps"], data["metrics"]
    check(np.isin(sub, [0, 1, 2]).all(), stem + ": substep codes")
    check(np.array_equal(met[-1], meta["final_metrics"]), stem + ": final metrics")
    success, reached = score_trace(task, spec, data, stem)
    derived = dict(success=success, any_pad_contact=bool(met[:, 4].any()),
                   any_bilateral_contact=bool(met[:, 5].any()),
                   contact_frames=int(met[:, 4].sum()), bilateral_frames=int(met[:, 5].sum()),
                   contact_300hz_steps=int((sub > 0).sum()), bilateral_300hz_steps=int((sub == 2).sum()),
                   end_streak_frames=int(met[-1, 6]), max_end_streak_frames=int(met[:, 6].max()),
                   solver_flagged=bool(meta["solver_events"]))
    for k, v in derived.items():
        check(meta[k] == v, f"{stem}: inconsistent {k} in saved trace")
    if physics:
        from audit_results import rescore
        rescore(spec, data, meta)
    row = dict(task=task, actor=actor, domain=domain, seed=seed, success=int(success),
               judge_agreement=1, solver_flagged=int(meta["solver_flagged"]),
               contact_30hz=int(derived["any_pad_contact"]), bilateral_30hz=int(derived["any_bilateral_contact"]),
               contact_300hz=int(sub.max()>0), bilateral_300hz=int(sub.max()==2),
               contact_steps=derived["contact_300hz_steps"], bilateral_steps=derived["bilateral_300hz_steps"],
               reached=reached, longest_streak=derived["max_end_streak_frames"],
               final_streak=derived["end_streak_frames"], weight_sha256=meta["weight_sha256"],
               first_observation_sha256=meta["observation_sha256"][0],
               first_token_sha256=meta["prompt_tokens_sha256"][0],
               first_state_sha256=hashlib.sha256(data["state"][0].astype("<f4").tobytes()).hexdigest(),
               batch_index=meta["batch_index"], trace=meta["trace"])
    return row


def wilson(w, n):
    z = 1.959963984540054
    center = (w + z*z/2) / (n+z*z)
    half = z * math.sqrt(w*(1-w/n)+z*z/4) / (n+z*z)
    return [round(100*max(center-half, 0), 2), round(100*min(center+half, 1), 2)]


def summarize(rs, pooled):
    n = len(rs)
    wins = sum(x["success"] for x in rs)
    valid = [x for x in rs if not x["solver_flagged"]]
    return dict(n=n, wins=wins, rate=wins/n, pct=round(100*wins/n, 2),
                ci=None if pooled else wilson(wins,n), flagged=n-len(valid),
                valid=len(valid), valid_wins=sum(x["success"] for x in valid),
                touch=sum(x["contact_300hz"] for x in rs), both=sum(x["bilateral_300hz"] for x in rs),
                reached=sum(x["reached"] for x in rs), judge_agreement=sum(x["judge_agreement"] for x in rs))


def paired(first, second, task, domain, pairs):
    check(len(pairs) == 20, "incomplete matched group")
    a = sum(x["success"] for x, y in pairs)
    b = sum(y["success"] for x, y in pairs)
    both = sum(x["success"] and y["success"] for x, y in pairs)
    k, m = a-both, b-both
    p = min(1., 2 * sum(math.comb(k+m, i) for i in range(min(k,m)+1)) / 2**(k+m))
    return dict(first_label=first, second_label=second, task=task, domain=domain,
                first=a, second=b, n=len(pairs), both=both, first_only=k, second_only=m,
                neither=len(pairs)-a-b+both, delta_pp=round(100*(b-a)/len(pairs), 2), exact_mcnemar_p=p)


def write_csv(path, records):
    partial = path.with_suffix(".partial")
    with partial.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    partial.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True, help="Transfer/matched (contains raw/)")
    choice = ap.add_mutually_exclusive_group(required=True)
    choice.add_argument("--current", type=Path, help="results (contains raw/)")
    choice.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--physics", action="store_true", help="also rebuild each state in MuJoCo")
    opts = ap.parse_args()
    actors = list(ORIGINAL) + ([] if opts.baseline_only else ["single", "multi"])
    sources = {a: (opts.baseline if a in ORIGINAL else opts.current)/"raw" for a in actors}
    check(not any(opts.out.resolve() in (raw.resolve(),raw.parent.resolve()) for raw in sources.values()),
          "Choose a separate output folder to protect source files")
    if (opts.out/"comparison.json").exists():
        prev=json.loads((opts.out/"comparison.json").read_text())
        check(prev["actors"]==actors, "Use different output folders for baseline and full results")
    rows, initial_warnings, weights = {}, [], {}
    for actor, raw in sources.items():
        for ext in ("json", "npz"):
            expected = {f"{t}_{d}_{s}_{actor}.{ext}" for t,d,s in itertools.product(TASKS,DOMAINS,SEEDS)}
            seen = {p.name for p in raw.glob(f"*_{actor}.{ext}")}
            check(expected == seen, f"{actor} {ext} files missing {len(expected-seen)}, extra {len(seen-expected)}")
        weights[actor] = {}
        for task, domain, seed in itertools.product(TASKS,DOMAINS,SEEDS):
            r = trial(raw, task, domain, seed, actor, opts.physics)
            check(weights[actor].setdefault(task,r["weight_sha256"]) == r["weight_sha256"],
                  f"{actor}: checkpoint changed in {task}")
            rows[actor,task,domain,seed] = r
        check(len(set(weights[actor].values())) == (len(TASKS) if actor=="single" else 1),
              f"{actor}: unexpected number of checkpoints")
    check(len({h for by_task in weights.values() for h in by_task.values()}) == (2 if opts.baseline_only else 8),
          "Different methods reused a weight digest")
    for task, domain, seed in itertools.product(TASKS,DOMAINS,SEEDS):
        group = [rows[a,task,domain,seed] for a in actors]
        check(len({r["first_state_sha256"] for r in group}) == 1, "Reset state mismatch")
        if len({r["first_observation_sha256"] for r in group}) != 1:
            initial_warnings.append(dict(task=task,domain=domain,seed=seed,
                                         hashes={r["actor"]:r["first_observation_sha256"] for r in group}))
    if initial_warnings:
        print("WARNING: reset observation digests differ on", len(initial_warnings),
              "of 200 scenes. Inspect comparison.json.", file=sys.stderr)
    for actor, task in itertools.product(actors,TASKS):
        check(len({rows[actor,task,d,s]["first_token_sha256"] for d,s in itertools.product(DOMAINS,SEEDS)}) == 1,
              f"{actor}/{task}: inconsistent initial task tokens")
    for actor in actors:
        check(len({rows[actor,t,"nominal",SEEDS[0]]["first_token_sha256"] for t in TASKS})==5,
              f"{actor}: duplicate token hashes across tasks")
    arms, wide, pairs = {a:{} for a in actors}, [], {}
    for task, domain in itertools.product(TASKS+["total"], DOMAINS):
        selected = TASKS if task == "total" else [task]
        row = dict(task=task, domain=domain, n_each=len(selected)*len(SEEDS))
        for actor in actors:
            runs = [rows[actor,t,domain,s] for t,s in itertools.product(selected,SEEDS)]
            cell = summarize(runs, task=="total")
            arms[actor].setdefault(task,{})[domain] = cell
            for metric in ("wins","pct","touch","both","reached","flagged","valid","valid_wins"):
                row[f"{actor}_{metric}"] = cell[metric]
            row[f"{actor}_95_low_pct"], row[f"{actor}_95_high_pct"] = cell["ci"] or ("","")
        wide.append(row)
    for task in TASKS:
        for actor in actors:
            cases = [(rows[actor,task,"nominal",s],rows[actor,task,"ood",s]) for s in SEEDS]
            pairs[f"{actor}_{task}"] = paired("nominal","ood",task,actor,cases)
        for domain in DOMAINS:
            for a,b in itertools.combinations(actors,2):
                cases = [(rows[a,task,domain,s],rows[b,task,domain,s]) for s in SEEDS]
                pairs[f"{a}_{b}_{task}_{domain}"] = paired(a,b,task,domain,cases)
    audit = dict(n=len(rows), judge_agreement=sum(r["judge_agreement"] for r in rows.values()),
                 frames_rescored=len(rows)*300, substeps_checked=len(rows)*3000,
                 mujoco_state_rescore=opts.physics, observation_mismatches=initial_warnings,
                 solver_flags=[r["trace"] for r in rows.values() if r["solver_flagged"]])
    result = dict(actors=actors, tasks=TASKS, domains=DOMAINS, seeds=SEEDS, weights=weights, audit=audit,
                  notes=["tuned denotes frozen PnP50 transfer on these five held-out skills.",
                         "All runs count. valid excludes solver flags. touch and both count trials with any contact or simultaneous contact at 300 Hz. reached means a qualifying streak at any point.",
                         "ci is a Wilson 95% interval in percentage points. Pooled sums are descriptive only, since tasks share seeds.",
                         "delta_pp is second minus first. Two-sided exact McNemar p-values are exploratory and unadjusted.",
                         "For scene shifts, domain in paired.csv identifies the fixed actor. For actor comparisons it identifies the fixed domain.",
                         "Reset observation hashes cover RGB, state and raw prompt. State encoding can change across actors, so token hashes need not agree between checkpoints."],
                  arms=arms, paired=pairs)
    opts.out.mkdir(parents=True,exist_ok=True)
    write_csv(opts.out/"episodes.csv",list(rows.values()))
    write_csv(opts.out/"paired.csv", [dict(contrast=k,**v) for k,v in pairs.items()])
    write_csv(opts.out/"success_rates.csv",wide)
    partial=opts.out/"comparison.partial"
    partial.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    partial.replace(opts.out/"comparison.json")
    print("episodes",audit["n"],"judge agreement",audit["judge_agreement"],"solver flags",len(audit["solver_flags"]))
    for actor in actors:
        print(actor, "nominal / OOD", *(str(arms[actor]["total"][d]["wins"])+"/100" for d in DOMAINS))


if __name__ == "__main__":
    main()
