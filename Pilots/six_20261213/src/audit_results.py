"""Audit the fixed task-by-scene design, score saved trajectories and tabulate paired outcomes."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from run_transfer import BASE_SHA, TUNED_SHA, REPLAN, FIELDS, write_json
from tasks import FPS, FRAMES, PROMPTS, Score, layout, build

DOMAINS = ("nominal", "ood")
VARIANTS = {"base": BASE_SHA, "tuned": TUNED_SHA}
KEYS = ("success", "contact_30hz", "bilateral_30hz", "contact_300hz", "bilateral_300hz")


def require(value, label):
    if not value:
        raise ValueError(label)


def interval(wins, n):
    z = 1.959963984540054
    p = wins / n
    center = p + z*z / (2*n)
    half = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n)
    return [round(max(0., (center-half)/(1+z*z/n)), 6),
            round(min(1., (center+half)/(1+z*z/n)), 6)]


def summarise(rows):
    valid = [r for r in rows if not r["solver_flagged"]]
    n = len(rows)
    wins = sum(r["success"] for r in rows)
    return dict(n=n, successes=wins, rate=wins/n,
                valid_n=len(valid), valid_successes=sum(r["success"] for r in valid),
                solver_flagged=n-len(valid), **{k:sum(r[k] for r in rows) for k in KEYS[1:]},
                extra_300hz=sum(r["contact_300hz"] and not r["contact_30hz"] for r in rows),
                median_min_tcp_distance_mm=round(float(np.median([r["min_tcp_mm"] for r in rows])), 2))


def matched(pairs):
    def cells(k):
        return {name:sum((bool(a[k]),bool(b[k]))==bits for a,b in pairs) for name,bits in
                [("both",(True,True)),("first_only",(True,False)),("second_only",(False,True)),("neither",(False,False))]}
    return dict(n=len(pairs), **{k:cells(k) for k in KEYS})


def rescore(spec, data, stored):
    """Recompute the 30 Hz criterion at saved states, independent of CPU integration drift."""
    model, sim, io = build(spec)
    score = Score(spec, model, sim)
    for i in range(FRAMES):
        np.testing.assert_allclose(io.state(sim).astype("f4"), data["state"][i], rtol=0, atol=1e-7)
        sim.ctrl[:] = io.controls(data["action"][i])
        sim.qpos[:] = data["qpos"][i]
        sim.qvel[:] = data["qvel"][i]
        mj.mj_forward(model, sim)
        np.testing.assert_allclose(score.observe(model,sim), data["metrics"][i], rtol=1e-7, atol=1e-8)
    require(bool(score.passed())==stored["success"], "independent scoring mismatch")


def replay(spec, data):
    """Replay only the saved actions. Report drift separately from the recorded outcomes."""
    model, sim, io = build(spec)
    score = Score(spec, model, sim)
    errors = []
    contact_differences = 0
    for i, act in enumerate(data["action"]):
        sim.ctrl[:] = io.controls(act)
        for sub in range(10):
            mj.mj_step(model, sim)
            pads = set()
            for c in sim.contact:
                if c.efc_address >= 0 and c.dist <= .0001 and score.target in (c.geom1, c.geom2):
                    pads.update([c.geom1, c.geom2])
            contact_differences += int(len(pads & score.pads) != data["contact_substeps"][i, sub])
        mj.mj_forward(model, sim)
        errors.append(float(np.max(np.abs(sim.qpos-data["qpos"][i]))))
        score.observe(model,sim)
    return dict(success=bool(score.passed()), max_abs_qpos_error=max(errors),
                differing_300hz_contact_steps=contact_differences,
                any_pad_contact=score.contact, any_bilateral_contact=score.both)


def audit_trial(raw, task, domain, seed, actor, run_replay):
    stem = f"{task}_{domain}_{seed}_{actor}"
    meta = json.loads((raw/(stem+".json")).read_text())
    spec = layout(task, domain, seed)
    # Uniform samples may differ by one ULP across CPU architectures. Replay m11 coordinates exactly.
    np.testing.assert_allclose(spec["origin_xy"],meta["origin_xy"],atol=1e-15,rtol=0)
    spec["origin_xy"] = meta["origin_xy"]
    expected = dict(**spec, actor=actor, prompt=PROMPTS[task], weight_sha256=VARIANTS[actor],
                    base_sha256=BASE_SHA, fps=FPS, frames=FRAMES, replan=REPLAN, sim_hz=300,
                    batch_index=list(PROMPTS).index(task), batch_order=list(PROMPTS), metric_columns=FIELDS,
                    trace=stem+".npz", query_noise_seeds=[seed*100+i for i in range(FRAMES//REPLAN)])
    for k,v in expected.items():
        require(meta[k]==v, f"{stem}: bad metadata {k}")
    for k in ("observation_sha256","prompt_tokens_sha256"):
        require(len(meta[k])==FRAMES//REPLAN and all(len(h)==64 for h in meta[k]), f"{stem}: {k}")
    with np.load(raw/meta["trace"], allow_pickle=False) as saved:
        data = {k:saved[k] for k in saved.files}
    for k,dim in [("metrics",7),("state",16),("action",16),("contact_substeps",10),
                  ("qpos",25 if task in ("lift","push") else 19),
                  ("qvel",24 if task in ("lift","push") else 19)]:
        require(data[k].shape==(FRAMES,dim) and np.isfinite(data[k]).all(), f"{stem}: {k}")
    met = data["metrics"]
    sub = data["contact_substeps"]
    require(np.isin(sub,[0,1,2]).all(),f"{stem}: contact codes")
    np.testing.assert_allclose(met[-1], meta["final_metrics"], atol=0, rtol=0)
    checks = dict(any_pad_contact=bool(met[:,4].any()), any_bilateral_contact=bool(met[:,5].any()),
                  contact_frames=int(met[:,4].sum()), bilateral_frames=int(met[:,5].sum()),
                  contact_300hz_steps=int(np.count_nonzero(sub)), bilateral_300hz_steps=int((sub==2).sum()),
                  end_streak_frames=int(met[-1,6]), max_end_streak_frames=int(met[:,6].max()),
                  success=bool(met[-1,6]>=(30 if task=="lift" else 15)), solver_flagged=bool(meta["solver_events"]))
    for k,v in checks.items():
        require(meta[k]==v, f"{stem}: {k} disagrees with saved data")
    jumps = np.flatnonzero((met[:-1,3]<-1) & (met[1:,3]>-.1) & (np.diff(met[:,3])>1))
    require(not jumps.size or meta["solver_flagged"], f"{stem}: unreported return from below the table")
    rescore(spec, data, meta)
    replay_result = replay(spec, data) if run_replay else None
    if replay_result is not None:
        replay_result.update(stem=stem, success_matches=replay_result["success"]==meta["success"])
    row = dict(task=task, actor=actor, domain=domain, seed=seed, success=int(meta["success"]),
               solver_flagged=int(meta["solver_flagged"]), contact_30hz=int(meta["any_pad_contact"]),
               bilateral_30hz=int(meta["any_bilateral_contact"]), contact_300hz=int(sub.max()>0),
               bilateral_300hz=int(sub.max()==2), contact_frames=meta["contact_frames"],
               bilateral_frames=meta["bilateral_frames"], contact_steps=meta["contact_300hz_steps"],
               bilateral_steps=meta["bilateral_300hz_steps"], min_tcp_mm=meta["min_tcp_object_distance_m"]*1000,
               peak_joint_at_contact=meta["max_contact_joint_value"], max_dz_m=meta["max_height_gain_m"],
               final_q=met[-1,0], final_dx_m=met[-1,1], final_dy_m=met[-1,2], final_dz_m=met[-1,3],
               longest_streak=meta["max_end_streak_frames"], final_streak=meta["end_streak_frames"],
               trace=meta["trace"])
    initial = dict(state=data["state"][0].tobytes(), prompt=meta["prompt_tokens_sha256"][0],
                   rgb_state=meta["observation_sha256"][0], noise=meta["query_noise_seeds"])
    return row, initial, replay_result, meta["solver_events"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--variant",choices=list(VARIANTS))
    parser.add_argument("--replay",action="store_true",help="also integrate every action again on the auditing machine")
    parser.add_argument("--swapped",action="store_true",help="audit the cyclic instruction-swap control")
    parser.add_argument("--seeds",type=int,choices=[5,20],default=20,help="fixed seed count per condition")
    opts = parser.parse_args()
    seeds = list(range(91201,91201+opts.seeds))
    if opts.swapped:
        texts = list(PROMPTS.values())
        for task, prompt in zip(list(PROMPTS),texts[1:]+texts[:1],strict=True):
            PROMPTS[task] = prompt
        opts.variant = opts.variant or "tuned"
    actors = [opts.variant] if opts.variant else list(VARIANTS)
    raw = opts.root/"raw"
    rows, initial, replays, solver = {}, {}, [], []
    for key in itertools.product(PROMPTS, DOMAINS, seeds, actors):
        row, init, rep, events = audit_trial(raw,*key,opts.replay)
        rows[key], initial[key] = row,init
        if rep is not None:
            replays.append(rep)
        if events:
            solver.append(dict(trace=row["trace"],events=events))
    for actor in actors:
        for ext in ("json","npz"):
            actual = {p.stem for p in raw.glob(f"*_{actor}.{ext}")}
            wanted = {"_".join(map(str,k)) for k in rows if k[-1]==actor}
            require(wanted==actual, f"unexpected or missing {actor} files")
    for task,seed in itertools.product(PROMPTS,seeds):
        ref = initial[task,"nominal",seed,actors[0]]
        for domain in DOMAINS:
            for actor in actors:
                entry = initial[task,domain,seed,actor]
                require(all(entry[k]==ref[k] for k in ("state","prompt","noise")), "unpaired state/prompt/noise")
    for actor,domain,seed in itertools.product(actors,DOMAINS,seeds):
        require(len({initial[t,domain,seed,actor]["prompt"] for t in PROMPTS})==5, "duplicate task tokens")
    inconsistent = []
    if len(actors)==2:
        for task,domain,seed in itertools.product(PROMPTS,DOMAINS,seeds):
            if initial[task,domain,seed,"base"]["rgb_state"] != initial[task,domain,seed,"tuned"]["rgb_state"]:
                inconsistent.append([task,domain,seed])
    groups, totals, paired = [], [], []
    for actor in actors:
        for domain in DOMAINS:
            totals.append(dict(actor=actor,domain=domain,**summarise([r for r in rows.values()
                                                    if r["actor"]==actor and r["domain"]==domain])))
            for task in PROMPTS:
                runs = [rows[task,domain,s,actor] for s in seeds]
                result = summarise(runs)
                groups.append(dict(task=task,actor=actor,domain=domain,**result,
                                   wilson95=interval(result["successes"],result["n"])))
        for task in PROMPTS:
            pairs = [(rows[task,"nominal",s,actor],rows[task,"ood",s,actor]) for s in seeds]
            paired.append(dict(actor=actor,task=task,first="nominal",second="ood",**matched(pairs)))
    if len(actors)==2:
        for domain,task in itertools.product(DOMAINS,PROMPTS):
            pairs = [(rows[task,domain,s,"base"],rows[task,domain,s,"tuned"]) for s in seeds]
            paired.append(dict(domain=domain,task=task,first="base",second="tuned",**matched(pairs)))
    result=dict(n=len(rows), prompts=dict(PROMPTS), swapped=opts.swapped, fps=FPS, frames=FRAMES, sim_hz=300, replan=REPLAN, seeds=seeds,
                state_prompt_noise_matches=True, base_tuned_initial_image_hash_mismatches=inconsistent,
                rescored_frames=len(rows)*FRAMES, independent_replay=bool(opts.replay),
                integration_machine_mujoco=mj.__version__, totals=totals, groups=groups,
                paired=paired, solver_events=solver, replays=replays)
    dest = opts.root/"episodes.csv"
    with dest.with_suffix(".partial").open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows.values())
    dest.with_suffix(".partial").replace(dest)
    write_json(opts.root/"summary.json",result)
    print(json.dumps(dict(n=len(rows), image_hash_mismatches=len(inconsistent), totals=totals,
                          replay_success_disagreements=sum(not x["success_matches"] for x in replays),
                          replay_contact_disagreements=sum(x["differing_300hz_contact_steps"]>0 for x in replays)),
                     indent=2))


if __name__=="__main__":
    main()
