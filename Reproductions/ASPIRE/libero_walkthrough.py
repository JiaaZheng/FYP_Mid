#!/usr/bin/env python3
"""在 ASPIRE 仓库根目录运行：python3 libero_walkthrough.py --gpu 1
默认用公开策略回放一次受控修复。加 --live 会让 Codex 根据本轮开发轨迹写修复，
再由全新会话只读技能说明重新实现。每次运行的源码、录像和判分都保存在独立目录。
阅读顺序：从 main() 的五个编号步骤开始。episode() 将一份策略交给官方 cap-harness。
固定源码 fa00f0ef：cli.py:386 → run.py:66 → runtime.py:233 → libero/adapter.py:720；
run.py:368 读取环境判分，artifacts.py:646 保存轨迹结果。源码均在 src/cap_harness/ 下。
第一次安装：CAP_HARNESS_PROFILE=rtx4090 bash scripts/bootstrap_libero.sh --python /usr/bin/python3
            CAP_HARNESS_PROFILE=rtx4090 bash scripts/bootstrap_pyroki.sh
"""
import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/walkthrough"
HARNESS = ROOT / ".venv-libero/bin/cap-harness"
SKILLS = ROOT / ".claude/skills/iterative-debugging"
REFERENCE = ROOT / "examples/libero/close_microwave.py"
SUITE, TASK = "libero_90", 33
DEV, UNSEEN, HELDOUT = 51, 66, 1    # 每个官方分区取一个种子。固定策略后才打开后两个分区。

# Experiment-specific, shortened single-push baseline derived from the public example
# at REFERENCE above. The full reference remains external to this distribution.
INITIAL = """state = get_robot_state()
orientation = state.end_effector_poses["primary"].quaternion_wxyz
frame = state.base_frame
go_home()
open_gripper()
result = []
for position in [(0.34, 0.04, 0.254), (0.34, 0.04, 0.104), (0.39, 0.05, 0.104)]:
    motion = move_to_pose(Pose(position, orientation, frame), tolerance=0.05, max_steps=400)
    result.append({"target": position, "ok": motion.ok})
    if not motion.ok:
        break
"""


def read(path):
    return json.loads(path.read_text())


@contextmanager
def ik_service(directory):
    """这一任务只用 PyRoki 做逆运动学；仿真和图像采集由 LIBERO/MuJoCo 完成。"""
    def ready():
        try:
            with urlopen("http://127.0.0.1:8116/openapi.json", timeout=2) as response:
                return "/ik" in json.load(response)["paths"]
        except (URLError, TimeoutError):
            return False

    if ready():
        yield
        return
    python = ROOT / ".venv-pyroki/bin/python"
    with (directory / "pyroki.log").open("w") as log:
        service = subprocess.Popen(
            [python, "-m", "cap_harness.providers.pyroki.service"],
            env=dict(os.environ, JAX_PLATFORMS="cpu",
                     ROBOT_DESCRIPTIONS_CACHE=str(OUTPUT / "robot-cache")),
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(300):
                if service.poll() is not None:
                    break
                if ready():
                    yield
                    return
                time.sleep(1)
            raise RuntimeError(f"PyRoki 启动失败，见 {log.name}")
        finally:
            if service.poll() is None:
                service.terminate()
                try:
                    service.wait(10)
                except subprocess.TimeoutExpired:
                    service.kill()
                    service.wait()


def episode(root, stage, program, seed, gpu):
    """策略调用 public API；harness 在策略外查询环境的成功谓词并保存 outcome.json。"""
    destination = root / stage
    destination.mkdir()
    args = [HARNESS, "run", "--benchmark", "libero-pro", "--suite", SUITE,
            "--task-id", str(TASK), "--init-mode", "seeded", "--seed", str(seed),
            "--program", program, "--output-root", destination, "--flat-run-dir",
            "--camera-width", "320", "--camera-height", "208", "--max-steps", "1000"]
    env = dict(os.environ, LIBERO_CONFIG_PATH=str(ROOT / ".libero"), MUJOCO_GL="egl",
               PYOPENGL_PLATFORM="egl", EGL_PLATFORM="device", MUJOCO_EGL_DEVICE_ID=str(gpu),
               CUDA_VISIBLE_DEVICES=str(gpu), TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    with (destination / "console.log").open("w") as log:
        subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    paths = list(destination.glob("*/*/outcome.json"))
    if len(paths) != 1:
        raise RuntimeError(f"缺少唯一的回合结果，见 {log.name}")
    run = paths[0].parent
    outcome = read(paths[0])
    print(stage, "seed", seed, "program_ok", outcome["program_ok"],
          "task_success", outcome["task_success"], "steps", outcome["steps_executed"], flush=True)
    if read(run / "run.json")["status"] != "finalized" or outcome["termination_reason"] == "harness_error":
        raise RuntimeError(f"仿真基础设施异常，见 {paths[0]}")
    return run, outcome


def ask_agent(directory, name, prompt, pictures=()):
    """每次启动新会话。输入材料和模型输出留档，所有仿真动作均交给上面的 episode。"""
    (directory / f"{name}.prompt.txt").write_text(prompt)
    reply = directory / f"{name}.txt"
    search_path = str(Path.home() / ".local/bin") + os.pathsep + os.environ["PATH"]
    codex = shutil.which("codex", path=search_path)
    if codex is None:
        raise RuntimeError("live 模式需要已登录的 Codex CLI")
    args = [codex, "exec", "--ephemeral", "--sandbox", "read-only", "--skip-git-repo-check",
            "-o", str(reply)]
    for picture in pictures:
        args.extend(["--image", str(picture)])
    with tempfile.TemporaryDirectory() as empty, (directory / f"{name}.log").open("w") as log:
        subprocess.run([*args, "-C", empty, "-"], cwd=empty, input=prompt, text=True, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=360)
    message = reply.read_text().strip()
    if message.startswith("```") and message.endswith("```"):
        message = "\n".join(message.splitlines()[1:-1])
    return message + "\n"


def verify_skill(root, note, task, run):
    brief = (f"Do not use tools or access files. Output raw Python only. Task: {task}\nIndependently write a policy from this skill. "
             "API: get_robot_state(), go_home(), open_gripper(), move_to_pose("
             "Pose(xyz, quat, frame), tolerance=0.05,max_steps=400). Get quat from "
             "state = get_robot_state(); frame = state.base_frame; "
             "quat = state.end_effector_poses['primary'].quaternion_wxyz. "
             "Use fields directly; getattr is unavailable. Do not inspect seeds, reward, or native state. "
             f"\nSkill:\n{note.read_text()}")
    for attempt in (1, 2):
        verifier = root / f"verifier-{attempt}.py"
        verifier.write_text(ask_agent(root, f"verify-{attempt}", brief))
        check_dir, checked = run(f"06-skill-verification-{attempt}", verifier, DEV)
        if checked["task_success"] and checked["program_ok"]:
            library = root / "skills"
            library.mkdir()
            (library / "close-hinged-door.md").write_bytes(note.read_bytes())
            return "verified-on-one-dev-seed"
        own_result = read(check_dir / "source/program-result.json")
        brief += (f"\nYour previous attempt:\n{verifier.read_text()}\nOutcome: "
                  f"{checked['termination_reason']}. Result: {own_result['result']}. "
                  f"Error: {own_result.get('error')}. Revise your policy.")
    return "candidate"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0, help="m11 的物理 GPU 编号")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify-skill", type=Path, metavar="FILE", help="只验证已有的关门技能说明")
    modes.add_argument("--live", action="store_true", help="用已登录的 Codex 现场生成修复和独立验证程序")
    options = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=OUTPUT))
    print("本轮输出", root, flush=True)
    initial = root / "initial.py"
    fixed = root / "frozen.py"
    summary = {"suite": SUITE, "task": TASK, "mode": "live" if options.live else "replay",
               "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "episodes": {}, "skill_status": "none"}

    def run(stage, program, seed):
        path, outcome = episode(root, stage, program, seed, options.gpu)
        summary["episodes"][stage] = dict(seed=seed, path=str(path.relative_to(root)),
                                          **{k: outcome[k] for k in
                                             ("program_ok", "task_success", "termination_reason", "steps_executed")})
        (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return path, outcome

    with ik_service(root):
        if options.verify_skill:
            note = root / "candidate-skill.md"
            note.write_bytes(options.verify_skill.read_bytes())
            summary.update(mode="verify", source_skill=str(options.verify_skill.resolve()))
            summary["skill_status"] = verify_skill(root, note, "close the microwave", run)
            (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(summary["skill_status"], root / "summary.json")
            return
        initial.write_text(INITIAL)
        # 1. 首次观察。读取自然语言指令、相机列表和初始关键帧。
        scene, observation = run("01-observe", SKILLS / "scripts/scene_snapshot.py", DEV)
        if not observation["program_ok"]:
            raise RuntimeError(f"读取场景失败，见 {scene}")
        task = read(scene / "source/program-result.json")["result"]["task_language"]
        print("指令", task, flush=True)

        # 2. 在开发种子上试第一次策略。看 task_success 和每个动作的结果。
        failed_run, baseline = run("02-initial", initial, DEV)
        topic = (SKILLS / "skills/manipulation.md").read_text()
        hinge = topic.split("## Hinged Door Opening / Closing")[1].split("---")[0].strip()
        (root / "retrieved-skill.md").write_text(hinge + "\n")
        contract = ("Use only public ASPIRE functions as in the supplied policy. No tools, shell, "
                    "filesystem, simulator internals, seed branching or reward queries. Output raw "
                    "Python only. Keep the policy short. PyRoki is available; SAM3 is unavailable. ")
        # 3. 修复。回放模式读取作者的完整扫门策略。live 模式读上一轮返回值和末帧。
        previous = initial
        run_dir, outcome = failed_run, baseline
        for attempt in range(1, 4 if options.live else 2):
            candidate = root / f"candidate-{attempt}.py"
            if options.live:
                pictures = sorted((run_dir / "media/keyframes").rglob("*agentview*.png"))
                evidence = read(run_dir / "source/program-result.json")
                call_errors = [{k: c.get(k) for k in ("tool", "failure_code", "error_message")}
                               for c in evidence["calls"] if not c["ok"]][-6:]
                prompt = (contract + f"Task: {task}\nLast policy:\n{previous.read_text()}\n"
                          f"task_success={outcome['task_success']} steps={outcome['steps_executed']}\n"
                          f"Tool results: {evidence['result']}\nError: {evidence.get('error')}\n"
                          f"Recent tool failures: {call_errors}\nRetrieved skill:\n{hinge}\nExtend the push along the closing arc. "
                          "Try several handle X positions if needed. Register attempted targets, "
                          "success and errors in result. Do not query task success in the policy.")
                candidate.write_text(ask_agent(root, f"repair-{attempt}", prompt, pictures[-1:]))
            else:
                candidate.write_bytes(REFERENCE.read_bytes())
            run_dir, outcome = run(f"03-repaired-{attempt}", candidate, DEV)
            if outcome["task_success"]:
                shutil.copyfile(candidate, fixed)
                break
            previous = candidate
        else:
            raise SystemExit("开发种子尚未成功。保留该轮轨迹，停止评估和技能提案。")
        summary["frozen_sha256"] = hashlib.sha256(fixed.read_bytes()).hexdigest()

        # 4. 冻结同一份策略，分别跑 unseen-check 与 held-out；结果不反馈给修复者。
        run("04-unseen", fixed, UNSEEN)
        run("05-heldout", fixed, HELDOUT)

        # 5. 验证技能的独立性。只有开发对照确有改善且仅凭技能重写也能成功，才标记 verified。
        if not baseline["task_success"]:
            note = root / "candidate-skill.md"
            if options.live:
                proposal = ask_agent(root, "distill", "Use no tools. Write a short standalone skill "
                    "in Markdown for a new solver. State trigger, workspace frame, approximate contact "
                    "geometry, motion primitive and retry conditions. No Python or seed identifiers. "
                    f"Task: {task}\nFailed policy:\n{INITIAL}\nSuccessful policy:\n{fixed.read_text()}")
                note.write_text(proposal)
            else:
                note.write_text("关闭此场景的铰链门时，在 robot_base 坐标系从上方接近把手，"
                                "在把手高度沿关门弧分段推到底。单次短推后门可能仍然开着。"
                                "参见 02-initial 与 03-repaired 的录像和 outcome.json。\n")
            summary["skill_status"] = "candidate"
            if options.live:
                summary["skill_status"] = verify_skill(root, note, task, run)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("汇总", root / "summary.json", flush=True)


if __name__ == "__main__":
    main()
