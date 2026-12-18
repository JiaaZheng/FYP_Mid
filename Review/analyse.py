"""Recompute the L1 midterm tables from trial summaries with Python 3.10+."""
import csv
import itertools
from collections import Counter
from fractions import Fraction
from pathlib import Path


if not __debug__:
    raise RuntimeError("Run without -O so all consistency checks are enabled.")


def csvread(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


root = Path(__file__).resolve().parent / "inputs"
original = csvread(root / "episodes.csv")
new = csvread(root / "factors.csv")
tasks = ["button", "drawer", "lever", "push", "lift"]
names = ["Press button", "Open drawer", "Turn lever", "Push puck", "Lift block"]
ds = ["nominal", "position", "light", "physics", "ood"]
seeds = list(range(91201, 91221))
actors = ("tuned", "single", "multi")
primary = ("nominal", "ood")
assert (len(original), len(new)) == (800, 300)
r = {(a["task"], a["domain"], int(a["seed"]), a["actor"]): a for a in original + new}
expected_main = set(itertools.product(tasks, primary, seeds, (*actors, "base")))
expected_extra = set(itertools.product(tasks, ds[1:4], seeds, ["multi"]))
assert len(r) == 1100 and r.keys() == expected_main | expected_extra
assert all(a["success"] in ("0", "1") for a in r.values())
assert all(a["judge_agreement"] == "1" and a["solver_flagged"] == "0" for a in r.values())
assert len({a["weight_sha256"] for a in r.values() if a["actor"] == "multi"}) == 1

# State and prompt should match across domains. RGB observations can change.
for t, d, s in itertools.product(tasks, ds, seeds):
    changed = r[t, d, s, "multi"]
    reference = r[t, "nominal", s, "multi"]
    for key in ("first_token_sha256", "first_state_sha256"):
        assert changed[key] == reference[key]
    if d in ds[1:4]:
        same = changed["first_observation_sha256"] == reference["first_observation_sha256"]
        assert int(changed["same_initial_observation"]) == int(same)


def metric(t, d, s, a="multi", k="success"):
    return int(r[t, d, s, a][k])


def count(t, d, a="multi", k="success"):
    return sum(metric(t, d, s, a, k) for s in seeds)


def paired(domain, base="nominal", other="multi"):
    """Exact bootstrap distribution over seed blocks, retaining all five tasks."""
    diffs = [sum(metric(t, domain, s) - metric(t, base, s, other) for t in tasks)
             for s in seeds]
    counts = Counter({0: 1})
    for _ in seeds:
        updated = Counter()
        for total, freq in counts.items():
            for diff in diffs:
                updated[total + diff] += freq
        counts = updated
    scale = 100 / (len(tasks) * len(seeds))
    ways = len(seeds) ** len(seeds)
    assert sum(counts.values()) == ways

    def percentile(q):
        cumulative = 0
        for value in sorted(counts):
            cumulative += counts[value]
            if cumulative >= q * ways:
                return value * scale
        raise ValueError("Invalid percentile")

    return sum(diffs) * scale, percentile(Fraction(1, 40)), percentile(Fraction(39, 40))


assert {a['actor'] for a in original} == set(actors) | {'base'}
assert {a['domain'] for a in new} == {'position', 'light', 'physics'}
assert sum(count(t, d, 'base') for t in tasks for d in primary) == 0
print('Checked 800 original and 300 one-factor simulated trials.')
print('\nTable 1. Success (%) per condition, 20 trials per task')
print('Task              Zero-shot N/O    Specialist N/O   Shared N/O')
print('N = nominal, O = combined OOD. Zero-shot transfers the frozen pick-only policy.')
for key, label in list(zip(tasks, names))+[(None,'All five')]:
    units = tasks if key is None else [key]
    rates = [[sum(count(t,d,a) for t in units)*5//len(units) for d in primary] for a in actors]
    print(f'{label:16}' + ''.join(f'{n:>7} / {o:<8}' for n, o in rates))
print('\nTable 2. Shared policy, counts out of 20 per task')
print('Outcome              Nominal   Position      Light  Mechanics   Combined')
for label, keys, col in ([(name,[key],'success') for key,name in zip(tasks,names)]
                      + [('All five / 100',tasks,'success'),
                         ('Drawer, both pads',['drawer'],'bilateral_300hz'),
                         ('Block, both pads',['lift'],'bilateral_300hz')]):
    print(f'{label:17}'+''.join(f'{sum(count(t,d,k=col) for t in keys):11d}' for d in ds))

print('\nShared policy relative to nominal, percentage points')
print('95% percentile intervals from the exact distribution of 20 resampled seed blocks.')
for d in ds[1:]:
    delta,lo,hi=paired(d)
    changes=Counter((metric(t,'nominal',s),metric(t,d,s)) for t in tasks for s in seeds)
    print(f'{d:10} {delta:+.1f} [{lo:+.1f}, {hi:+.1f}]   lost {changes[1,0]}, gained {changes[0,1]}')

# Match initial images across policies within each condition.
mismatch = sum(
    len({r[t, d, s, a]['first_observation_sha256'] for a in (*actors, 'base')}) != 1
    for t, d, s in itertools.product(tasks, primary, seeds)
)
assert mismatch == 9
print('Initial image mismatches across policies, out of 200 layouts', mismatch)
for domain in primary:
    diff, low, high = paired(domain, domain, 'single')
    print(f'Shared minus specialist on {domain} (pp) {diff:+.1f} [{low:+.1f}, {high:+.1f}]')
print('Lever contribution to net shared OOD gains', count('lever','ood') - count('lever','ood','single'))
common = [(t,s) for t in tasks for s in seeds if all(
    len({r[t,d,s,a]['first_observation_sha256'] for a in (*actors,'base')})==1
    for d in primary)]
gap=sum(metric(t,'ood',s)-metric(t,'ood',s,'single') for t,s in common)
print(f'\nFully matched task-layout pairs: {len(common)}. Shared vs specialist OOD: {100*gap/len(common):+.1f} pp.')
failed=[a for a in original if a['actor']=='multi' and a['domain']=='ood' and not int(a['success'])]
print('Combined OOD failures with contact:',sum(int(a['contact_300hz']) for a in failed),'of',len(failed))
drawer = [count('drawer', 'position', k=k) for k in ('contact_300hz','bilateral_300hz','success')]
print('Position-only drawer trials (any contact, bilateral contact, success)', drawer)
assert drawer == [14, 4, 2]
short=[int(a['bilateral_steps']) for a in new if a['domain']=='position' and a['task']=='lift'
        and int(a['bilateral_300hz']) and not int(a['success'])]
print('Position-only lift failures after bilateral contact:',len(short),'— maximum cumulative two-pad contact (s)',round(max(short)/300,4))
different=[a for a in new if a['domain']=='physics' and not int(a['same_initial_observation'])]
print('Mechanics-only initial image mismatches:',len(different))
for a in different:
    print(a['task'],a['seed'],'nominal/changed outcomes:',metric(a['task'],'nominal',int(a['seed'])),a['success'])
assert [sum(count(t,d,a) for t in tasks) for a in actors for d in primary] == [8,3,93,11,82,24]
assert len(failed) == 76 and sum(int(a['contact_300hz']) for a in failed) == 70
assert gap == 8 and len(different) == 1
assert len(common)==91 and len(short)==9 and max(short)==139
assert [sum(count(t,d) for t in tasks) for d in ds]==[82,26,87,88,24]
assert paired('position')==(-56,-64,-47)
assert paired('light')==(5,-1,11)
assert paired('physics')==(6,-1,13)
print('PASS. The supplied trial metrics reproduce the report totals.')

