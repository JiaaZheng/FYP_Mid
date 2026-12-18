"""Cross-check the three §3 case studies using external result files. No GPU required."""
import argparse
import csv
import json
from pathlib import Path


def trials(path):
    values = {}
    with path.open(newline="", encoding="utf-8") as f:
        for line, row in enumerate(csv.reader(f), 1):
            if line == 1 and row == ["task_idx", "task_name", "trial_idx", "success"]:
                continue
            task, name, trial, success = row
            key = (int(task), name, int(trial))
            if key in values or success not in ("0", "1"):
                raise ValueError(f"Invalid or repeated trial at {path}, line {line}")
            values[key] = int(success)
    return values


def bench(reference, rerun):
    a, b = trials(reference), trials(rerun)
    if a.keys() != b.keys():
        raise ValueError("Mismatched task/trial IDs")
    wins = sum(a[k] < b[k] for k in a)
    losses = sum(a[k] > b[k] for k in a)
    observed = len(a), sum(a.values()), sum(b.values()), wins, losses
    print("BenchAudit | matched, reference, rerun, gains, regressions", observed)
    return observed == (500, 462, 464, 24, 22)


def prism(path):
    groups = json.loads(path.read_text(encoding="utf-8"))
    observed = {}
    for domain, rows in groups.items():
        n = sum(r["episodes"] for r in rows.values())
        passed = sum(r["successes"] for r in rows.values())
        observed[domain] = len(rows), n, passed
        print("PrismWAM | tasks, episodes, successes", domain, observed[domain])
    return observed == {"demo_clean": (50, 5000, 4420), "demo_randomized": (50, 5000, 2650)}


def aspire(path):
    episodes = json.loads(path.read_text(encoding="utf-8"))["episodes"]
    outcomes = {key: row["task_success"] for key, row in episodes.items()}
    for key, value in sorted(outcomes.items()):
        print("ASPIRE |", key, value)
    # The skill verification did not reach robot motion. These rows are not policy trials.
    return outcomes == {
        "01-observe": False, "02-initial": False,
        "03-repaired-1": False, "03-repaired-2": True,
        "04-unseen": True, "05-heldout": True,
        "06-skill-verification-1": False, "06-skill-verification-2": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench", nargs=2, type=Path, metavar=("PUBLISHED_CSV", "RERUN_CSV"))
    p.add_argument("--prism", type=Path, help="robotwin_full_task_counts.json")
    p.add_argument("--aspire", type=Path, help="live-summary.json")
    a = p.parse_args()
    checks = []
    if a.bench:
        checks.append(bench(*a.bench))
    if a.prism:
        checks.append(prism(a.prism))
    if a.aspire:
        checks.append(aspire(a.aspire))
    if not checks:
        p.error("Specify one or more external result files. See --help.")
    if not all(checks):
        raise SystemExit("At least one result differs from the midterm run.")
    print("PASS. Selected results agree with the midterm run.")


if __name__ == "__main__":
    main()
