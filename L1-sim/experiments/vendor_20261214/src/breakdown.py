"""Split task outcomes and resample matched layout seeds. Python 3, standard library only."""
import argparse
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path


def require(test, message):
    if not test:
        raise ValueError(message)


def load_comparison(data):
    info = json.loads(data.read_text(encoding="utf-8"))
    actors, tasks, seeds, domains = (info[k] for k in ("actors","tasks","seeds","domains"))
    require(actors in (["base","tuned"],["base","tuned","single","multi"]), "Unexpected actors")
    require(tasks == ["button","drawer","lever","push","lift"], "Unexpected tasks")
    require(domains == ["nominal","ood"] and seeds == list(range(91201,91221)), "Unexpected test matrix")
    rows = {}
    with data.with_name("episodes.csv").open(encoding="utf-8", newline="") as src:
        for r in csv.DictReader(src):
            a,t,d,s = r["actor"],r["task"],r["domain"],int(r["seed"])
            key = (a,t,d,s)
            require(key not in rows, f"Duplicate {key}")
            for name in ("success","contact_300hz","contact_30hz","solver_flagged","judge_agreement"):
                require(r[name] in ("0","1"), f"Non-binary {name} at {key}")
                r[name] = int(r[name])
            require(r["judge_agreement"] == 1, f"Disputed label at {key}")
            require(0 <= int(r["contact_steps"]) <= 3000 and
                    r["contact_300hz"] == int(int(r["contact_steps"])>0), f"Contact count mismatch at {key}")
            require(r["weight_sha256"] == info["weights"][a][t], f"Checkpoint mismatch at {key}")
            rows[key] = r
    require(set(rows) == set(product(actors,tasks,domains,seeds)), "Incomplete trial matrix")
    require(len(rows) == info["audit"]["n"] == info["audit"]["judge_agreement"], "Audit count mismatch")
    require(sorted(r["trace"] for r in rows.values() if r["solver_flagged"]) ==
            sorted(info["audit"]["solver_flags"]), "Solver flags inconsistent with audit")
    return info, rows


def group_counts(rows, cell, label):
    # Tuple order: contact, success. Each trial belongs to exactly one cell.
    counts = Counter((r["contact_300hz"],r["success"]) for r in rows)
    wins = counts[1,1] + counts[0,1]
    flagged = sum(r["solver_flagged"] for r in rows)
    require((len(rows), wins, counts[1,1]+counts[1,0], flagged) ==
            (cell["n"], cell["wins"], cell["touch"], cell["flagged"]), f"Aggregate mismatch at {label}")
    return dict(n=len(rows), no_contact_fail=counts[0,0], contact_fail=counts[1,0],
                contact_success=counts[1,1], no_contact_success=counts[0,1],
                successes=wins, solver_flags=flagged)


def bootstrap(differences, tasks):
    """Exact percentile distribution of sums of n empirical draws with replacement."""
    n, freq = len(differences), Counter(differences)
    totals = {0:1}
    for _ in range(n):
        nxt = Counter()
        for cumulative, multiplicity in totals.items():
            for value, occurrences in freq.items():
                nxt[cumulative + value] += multiplicity * occurrences
        totals = nxt
    mass = n**n
    require(sum(totals.values()) == mass, "Bootstrap mass error")
    require(sum(k*v for k,v in totals.items()) == mass * sum(differences), "Bootstrap mean error")
    def q(numerator):
        running = 0
        for value in sorted(totals):
            running += totals[value]
            if 40 * running >= numerator * mass:
                return 100 * value / (n*tasks)
    return q(1),q(39)


def calculate(info, rows):
    tasks, seeds, domains = info["tasks"],info["seeds"],info["domains"]
    failures, shifts, blocks, anomalies = [],{},[],[]
    for a in info["actors"]:
        for t in tasks+["total"]:
            for d in domains:
                group = [rows[a,k,d,s] for k in (tasks if t=="total" else [t]) for s in seeds]
                counts = group_counts(group,info["arms"][a][t][d],(a,t,d))
                failures.append(dict(actor=a,task=t,domain=d,**counts))
            if t == "total":
                continue
            cells = Counter((rows[a,t,"nominal",s]["success"],rows[a,t,"ood",s]["success"]) for s in seeds)
            observed = [cells[1,1],cells[1,0],cells[0,1],cells[0,0]]
            pair = info["paired"][f"{a}_{t}"]
            require(observed == [pair[k] for k in ("both","first_only","second_only","neither")],
                    f"Paired labels mismatch at {a}/{t}")
        diffs = []
        for s in seeds:
            nominal,ood = [sum(rows[a,t,d,s]["success"] for t in tasks) for d in domains]
            diffs.append(nominal-ood)
            blocks.append(dict(actor=a,seed=s,tasks=len(tasks),nominal_wins=nominal,
                               ood_wins=ood,drop_pp=100*(nominal-ood)/len(tasks)))
        n = len(tasks)*len(seeds)
        nom, shifted = [info["arms"][a]["total"][d]["wins"] for d in domains]
        require(sum(diffs) == nom - shifted, f"Paired vs marginal gap mismatch at {a}")
        lo, hi = bootstrap(diffs,len(tasks))
        shifts[a] = dict(n_seeds=len(seeds),tasks=len(tasks),nominal_pct=100*nom/n,ood_pct=100*shifted/n,
                         drop_pp=100*sum(diffs)/n,low_pp=lo,high_pp=hi,
                         seeds_down=sum(x>0 for x in diffs),seeds_equal=diffs.count(0),seeds_up=sum(x<0 for x in diffs))
    for (a,t,d,s),r in rows.items():
        if r["success"] and not r["contact_300hz"]:
            anomalies.append(dict(actor=a, task=t, domain=d, seed=s, contact_30hz=r["contact_30hz"],
                                  solver_flagged=r["solver_flagged"],trace=r["trace"]))
    return dict(episodes=len(rows), reset_mismatches=len(info["audit"]["observation_mismatches"]),
                solver_flags=len(info["audit"]["solver_flags"]), no_contact_successes=anomalies,
                counts=failures, drops=shifts, seed_blocks=blocks)


def emit_csv(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True,help="comparison.json alongside episodes.csv")
    parser.add_argument("--out",type=Path,required=True,help="Separate output directory")
    args = parser.parse_args()
    out = args.out.resolve()
    require(out != args.data.resolve().parent, "Keep the output separate from the input directory")
    result = calculate(*load_comparison(args.data))
    out.mkdir(parents=True,exist_ok=True)
    emit_csv(out/"breakdown.csv",result["counts"])
    emit_csv(out/"seed_blocks.csv",result["seed_blocks"])
    emit_csv(out/"drops.csv",[dict(actor=k,**v) for k,v in result["drops"].items()])
    (out/"breakdown.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    summary = (f'{result["episodes"]} trials, {len(result["no_contact_successes"])} successes without 300 Hz contact, '
               f'{result["solver_flags"]} solver flags and {result["reset_mismatches"]} unmatched reset observations.')
    (out/"METHOD.md").write_text(f"""# Contact and paired seed analysis

{summary}

Each row in `breakdown.csv` splits trials into four disjoint outcomes using any right finger pad contact with the target at 300 Hz and the final 30 Hz task verdict. Counts refer to episodes, not contact duration. A touch can be a collision. Success without 300 Hz contact is listed separately in `breakdown.json` for review, since the two sampling times differ. Both kinds of success count in `successes`. All trials remain in the denominator. Solver flags are reported separately.

For each policy, `seed_blocks.csv` averages success equally over five fixed tasks for the same nominal and shifted seed. The drop equals nominal minus OOD in percentage points. Positive means worse under OOD. The 20 per-seed differences are averaged in `drops.csv`.

The descriptive sensitivity range uses the 2.5th and 97.5th percentiles of the paired seed bootstrap. Each draw keeps all five tasks and both conditions together. Integer convolution computes the exact empirical distribution of all 20^20 ordered samples of 20 seed blocks with replacement. Each percentile is the smallest value with cumulative probability at least its target. No independent sampling of the 100 task trials is assumed.

The five tasks and trained checkpoints remain fixed. Ranges reflect the observed seed variation only. Even a zero-width range cannot establish equivalence or rule out failures on new scenes. The test set expanded from five to twenty seeds after preliminary inspection. These ranges are exploratory and do not identify causes of combined scene shifts.
""",encoding="utf-8")
    print(summary)
    for a,v in result["drops"].items():
        print(f"{a}: nominal minus OOD {v['drop_pp']:+g} pp [{v['low_pp']:+g}, {v['high_pp']:+g}]")


if __name__ == "__main__":
    main()
