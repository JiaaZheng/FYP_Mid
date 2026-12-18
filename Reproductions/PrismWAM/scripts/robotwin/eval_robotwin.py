#!/usr/bin/env python3
"""Run the released PrismWAM policy in RoboTwin 2.0 or inspect a running benchmark."""
import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from itertools import zip_longest
from pathlib import Path

import yaml


PAPER = {"demo_clean": 87.98, "demo_randomized": 53.16}
# Clean and randomized success rates for the base checkpoint, Table 12.
# https://arxiv.org/html/2610.26564v1#A2.SS2
PAPER_BY_TASK = {
    "adjust_bottle": (98, 54), "beat_block_hammer": (81, 48),
    "blocks_ranking_rgb": (87, 32), "blocks_ranking_size": (56, 27),
    "click_alarmclock": (100, 86), "click_bell": (100, 78),
    "dump_bin_bigbin": (84, 80), "grab_roller": (100, 89),
    "handover_block": (99, 37), "handover_mic": (95, 24), "hanging_mug": (38, 17),
    "lift_pot": (99, 67), "move_can_pot": (99, 19), "move_pillbottle_pad": (100, 19),
    "move_playingcard_away": (99, 65), "move_stapler_pad": (33, 8),
    "open_laptop": (91, 50), "open_microwave": (57, 19),
    "pick_diverse_bottles": (93, 78), "pick_dual_bottles": (100, 96),
    "place_a2b_left": (83, 39), "place_a2b_right": (80, 41),
    "place_bread_basket": (94, 77), "place_bread_skillet": (90, 66),
    "place_burger_fries": (98, 90), "place_can_basket": (81, 31),
    "place_cans_plasticbox": (100, 95), "place_container_plate": (100, 68),
    "place_dual_shoes": (73, 43), "place_empty_cup": (99, 70),
    "place_fan": (88, 42), "place_mouse_pad": (89, 29),
    "place_object_basket": (86, 44), "place_object_scale": (88, 37),
    "place_object_stand": (97, 76), "place_phone_stand": (88, 47),
    "place_shoe": (92, 55), "press_stapler": (92, 50),
    "put_bottles_dustbin": (90, 82), "put_object_cabinet": (89, 28),
    "rotate_qrcode": (83, 26), "scan_object": (94, 72),
    "shake_bottle": (100, 79), "shake_bottle_horizontally": (100, 80),
    "stack_blocks_three": (90, 33), "stack_blocks_two": (98, 60),
    "stack_bowls_three": (84, 59), "stack_bowls_two": (94, 74),
    "stamp_seal": (80, 23), "turn_switch": (70, 49),
}
FINAL_SCORE = re.compile(r"^Final success rate:\s*(\d+)/(\d+)\s*=", re.MULTILINE)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def git_id(path):
    return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()


def collect(directory, tasks, episodes):
    completed = {}
    for run in sorted(directory.iterdir()):
        if not run.is_dir():
            continue
        try:
            summary = json.loads((run / "summary.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            summary = None
        if summary is not None:
            logs = [(job["task"], Path(job["log"])) for job in summary["jobs"]
                    if job.get("status") == "success"]
        else:
            # Upstream writes its summary only after all 50 tasks finish.
            logs = []
            for log in (run / "logs").glob("*.log"):
                match = re.fullmatch(r"\d+_(.+)_seed0", log.stem)
                if match:
                    logs.append((match[1], log))
        for task, log in logs:
            if task not in tasks or not log.is_file():
                continue
            content = log.read_text(errors="replace")
            # A scheduler job exiting zero is insufficient: use the simulator's own count.
            matches = FINAL_SCORE.findall(content)
            # RoboTwin discards a pre-action environment error and evaluates a replacement seed.
            errors = content.count("Policy rollout error:")
            discarded = content.count("episode not counted (consecutive=")
            if (len(matches) != 1 or "[MAIN] eval finished" not in content
                    or errors != discarded
                    or "Failed to generate episode instruction" in content):
                continue
            won, played = map(int, matches[0])
            if played == episodes and 0 <= won <= played:
                completed[task] = {"successes": won, "episodes": played, "log": str(log)}
    return completed


def show_status(out):
    protocol = json.loads((out / "protocol.json").read_text())
    tasks, episodes = protocol["tasks"], protocol["episodes"]
    for index, setting in enumerate(PAPER):
        directory = out / setting
        done = collect(directory, tasks, episodes) if directory.exists() else {}
        print(f"{setting}   completed tasks {len(done)}/{len(tasks)}")
        for task in tasks:
            if task in done:
                row = done[task]
                label = f"  {task:<26} {row['successes']:3}/{episodes}"
                if episodes == 100:
                    paper = PAPER_BY_TASK[task][index]
                    delta = row["successes"] - paper
                    label += f"   paper {paper:3}%   {delta:+d} pp"
                print(label)
                continue
            # Each scheduler attempt logs its cumulative count after every episode.
            logs = sorted(directory.glob(f"*/logs/*_{task}_seed0.log"))
            if logs:
                with logs[-1].open("rb") as stream:
                    stream.seek(max(0, logs[-1].stat().st_size - 256_000))
                    tail = re.sub(rb"\x1b\[[0-9;]*m", b"", stream.read())
                matches = re.findall(rb"^Success rate:\s*(\d+/\d+)", tail, re.MULTILINE)
                count = matches[-1].decode() if matches else "0/0"
                print(f"  {task:<26} {count:>7}   latest attempt, incomplete")
    if (out / "results.json").exists():
        print((out / "results.json").read_text().strip())


def dispatch_full(pending_by_setting, gpu_spec, launch):
    # Each official scheduler invocation owns one independent 100-episode task.
    # Tasks still running on other devices keep their results if a worker fails.
    order = zip_longest(*[[(setting, task) for task in tasks]
                          for setting, tasks in pending_by_setting.items()])
    pending = deque(job for group in order for job in group if job is not None)
    requested = set()
    for token in gpu_spec.split(","):
        lo, sep, hi = token.strip().partition("-")
        requested.update(range(int(lo), int(hi if sep else lo) + 1))
    if not requested:
        raise ValueError(f"No GPU selected by {gpu_spec!r}")
    if not pending:
        return
    active, attempts, failed = {}, {}, []
    with ThreadPoolExecutor(max_workers=len(requested)) as pool:
        while active or pending:
            if pending and len(active) < len(requested):
                info = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                    text=True)
                free = dict(tuple(map(int, line.split(","))) for line in info.splitlines())
                if requested - free.keys():
                    raise ValueError(f"Unknown GPU IDs: {requested - free.keys()}")
                busy = {gpu for gpu, _ in active.values()}
                for gpu in sorted(requested - busy):
                    # The observed policy + simulator peaked above 32 GiB on m11.
                    if pending and free[gpu] >= 36 * 1024:
                        job = pending.popleft()
                        attempts[job] = attempts.get(job, 0) + 1
                        print(f"Launching {job[0]} {job[1]} on GPU {gpu} (attempt {attempts[job]})", flush=True)
                        active[pool.submit(launch, job[0], [job[1]], str(gpu))] = (gpu, job)
            if not active:
                time.sleep(30)
                continue
            finished, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
            for future in finished:
                gpu, job = active.pop(future)
                try:
                    future.result()
                except (subprocess.CalledProcessError, RuntimeError) as error:
                    print(f"Unscored attempt for {job} on GPU {gpu}: {error}", flush=True)
                    if attempts[job] < 2:
                        pending.append(job)
                    else:
                        failed.append(job)
    if failed:
        raise RuntimeError(f"Repeated evaluation failures; inspect these task logs: {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "smoke", "full", "status"])
    parser.add_argument("--gpus", default="0,1,2,3", help="Physical GPU IDs on m11.")
    parser.add_argument("--setting", choices=["both", *PAPER], default="both",
                        help="A single setting writes task counts; both settings produce the paper comparison.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--policy-env", type=Path, help="Optional policy environment for a separate diagnostic run.")
    parser.add_argument("--weights", type=Path, default=Path.home() / "model")
    parser.add_argument("--output", type=Path, help="Dedicated run directory; reuse to resume completed tasks.")
    args = parser.parse_args()
    root = args.root.resolve()
    rt = root / "external/RoboTwin"
    xpl = rt / "XPolicyLab"
    model = args.weights.resolve() / "PrismWAM/robotwin"
    policy = (args.policy_env or root / "external/envs/prism-official").resolve()
    sim = root / "external/envs/robotwin-client"
    run_mode = "full" if args.mode == "status" else args.mode
    out = (args.output or root / "outputs/robotwin-reproduction" / run_mode).resolve()
    if args.mode == "status":
        show_status(out)
        return
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = yaml.safe_load((rt / "env_cfg/eval/all_tasks.yml").read_text())
    tasks = ["place_empty_cup"] if args.mode == "smoke" else cfg["tasks"]
    episodes = 1 if args.mode == "smoke" else 100
    if args.mode != "smoke" and len(set(tasks)) != 50:
        raise ValueError("The full benchmark requires 50 distinct tasks")
    env = dict(os.environ, PRISMWAM_ROOT=str(root), PRISMWAM_MODEL=str(model),
               PRISMWAM_WEIGHTS_ROOT=str(args.weights.resolve()), PRISMWAM_RECIPE="robotwin",
               PRISMWAM_INFERENCE_SEED="0", EVAL_ENV_TYPE="sim", XPOLICYLAB_ROOT=str(xpl),
               PYTHONPATH=os.pathsep.join(map(str, [root / "src", rt, xpl])),
               PATH=os.pathsep.join([str(Path(sys.executable).parent), str(policy / "bin"), str(Path.home() / "anaconda3/condabin"), os.environ["PATH"]]),
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    manifest = dict(mode=args.mode, episodes=episodes, tasks=tasks, checkpoint=str(model),
                    prismwam=git_id(root), robotwin=git_id(rt), xpolicylab=git_id(xpl),
                    policy_env=str(policy),
                    seed=0, instruction_type="unseen", replan_steps=24, inference_steps=10)
    config = yaml.safe_load((model / "config.yaml").read_text())
    assert config["deployment"]["benchmark"] == "robotwin"
    for key, expected in (("action_horizon", 32), ("num_inference_steps", 10), ("replan_steps", 24)):
        if config["deployment"][key] != expected:
            raise ValueError(f"Unexpected RoboTwin checkpoint setting for {key}")
    manifest_path = out / "protocol.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError(f"Different protocol already present in {out}; choose another --output")
    save(manifest_path, manifest)
    settings = list(PAPER) if args.setting == "both" else [args.setting]
    pending_by_setting = {}
    for setting in settings:
        scene = yaml.safe_load((rt / f"env_cfg/task_config/{setting}.yml").read_text())
        if not scene["data_type"]["depth"]:
            raise ValueError(f"Enable data_type.depth in {setting}.yml")
        directory = out / setting
        directory.mkdir(exist_ok=True)
        done = collect(directory, tasks, episodes)
        pending_by_setting[setting] = [task for task in tasks if task not in done]
        if args.mode != "plan" and pending_by_setting[setting]:
            required = ["objects", "embodiments"]
            if setting == "demo_randomized":
                required.append("background_texture")
            for name in required:
                path = rt / "assets" / name
                if not path.is_dir() or not any(path.iterdir()):
                    raise FileNotFoundError(f"Missing extracted simulator asset {path}")

    def launch(setting, batch, gpu_ids):
        directory = out / setting
        schedule = dict(cfg, tasks=batch, gpu_ids=gpu_ids, jobs_per_gpu=1, num_workers=1)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", dir=directory) as stream:
            yaml.safe_dump(schedule, stream)
            stream.flush()
            command = ["bash", "scripts/eval_policy.sh", "multitask", "--config", stream.name,
                       "--policy-name", "PrismWAM", "--ckpt-name", str(model),
                       "--env-cfg-type", "aloha_agilex", "--policy-conda-env", str(policy),
                       "--eval-env-conda-env", str(sim), "--task-config", setting,
                       "--instruction-type", "unseen", "--seed", "0", "--test-num", str(episodes),
                       "--expert-check", "--output-dir", str(directory), "--fail-fast"]
            if args.mode == "plan":
                command.append("--dry-run")
            subprocess.run(command, check=True, cwd=rt, env=env)
        if args.mode != "plan" and set(collect(directory, batch, episodes)) != set(batch):
            raise RuntimeError(f"Incomplete or erroneous rollouts in {directory} for {batch}")

    if args.mode == "full":
        dispatch_full(pending_by_setting, args.gpus, launch)
    else:
        for setting, batch in pending_by_setting.items():
            if batch:
                launch(setting, batch, args.gpus)
    if args.mode == "plan":
        return
    rows = {}
    for setting in settings:
        directory = out / setting
        done = collect(directory, tasks, episodes)
        if set(done) != set(tasks):
            raise RuntimeError(f"Incomplete or erroneous rollouts in {directory}; inspect logs before resuming.")
        rows[setting] = done
        save(directory / "task_counts.json", done)
    if args.setting != "both":
        return
    rates = {setting: 100 * sum(row["successes"] for row in items.values()) / (len(tasks) * episodes)
             for setting, items in rows.items()}
    rates["average"] = sum(rates.values()) / 2
    report = dict(mode=args.mode, episodes=2 * len(tasks) * episodes, success_percent=rates)
    if args.mode == "full":
        paper = dict(PAPER, average=70.57)
        report.update(paper_percent=paper, difference_pp={k: round(rates[k]-paper[k], 4) for k in paper})
    save(out / "results.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
