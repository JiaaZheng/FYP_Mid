"""Replay or stream PICO probe JSONL into the delivery SDK's isolated MuJoCo IK."""
import argparse
import json
import socket
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import yaml

from xarm._teleop import mujoco_ik
from xarm.ros2_nodes.teleop_node import ASSETS_DIR, manipulator_config

SIDES = ("left", "right")


class InputFrame:
    def get_pose_by_name(self, name):
        key = {"headset": "head", "left_controller": "left", "right_controller": "right"}[name]
        return np.array(self.row["poses_raw"][key])

    def get_key_value_by_name(self, key):
        return float(self.row["get_" + key])


class OfflineSink:
    def publish_joints(self, *args):
        pass

    def publish_gripper_vals(self, *args):
        pass


def rows(path, follow):
    if str(path) == "-":
        for line in sys.stdin:
            if line.startswith('{"host_monotonic_ns"'):
                yield json.loads(line)
        return
    with path.open() as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if line.endswith("\n"):
                yield json.loads(line)
            elif follow and not Path(str(path) + ".done").exists():
                stream.seek(offset)
                time.sleep(0.015)
            else:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--guard", action="store_true", help="Hold one simulated arm until grip release after an infeasible target")
    parser.add_argument("--visual-frames", action="store_true")
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        sys.exit("Simulation requires an isolated network namespace")
    if any(Path("/dev").glob("pcan*")) or Path("/dev/bus/usb").exists():
        sys.exit("Simulation requires isolated devices")
    cfg = yaml.safe_load(Path("/home/ROBOT_USER/VR-Collector-Release-master/my_config.yaml").read_text())
    robot = cfg["robot"]
    initial = np.array(sum((robot["init_joint_pos_" + side] + [0., 0.] for side in SIDES), []))
    frame = InputFrame()
    mujoco_ik.XrClient = lambda: frame
    mujoco_ik.DualArmRosPublisher = OfflineSink
    ctrl = mujoco_ik.XarmMujocoTeleopController(
        str(Path(ASSETS_DIR) / "scene.xml"), manipulator_config, mj_qpos_init=initial,
        scale_factor=cfg["teleop"]["scale_factor"], filter_alpha=cfg["teleop"]["filter_alpha"])
    model, data = ctrl.mj_model, ctrl.mj_data
    bodies = [model.body(manipulator_config[s]["link_name"]).id for s in SIDES]
    target_ids = [ctrl.left_target_mocpid, ctrl.right_target_mocpid]
    arm_indices = {s: np.array([model.joint(f"xarm_{s}_joint{j}").qposadr[0] for j in range(1,8)]) for s in SIDES}
    ctrl.configuration.update(initial)
    for body, target in zip(bodies, target_ids):
        data.mocap_pos[target] = data.xpos[body]
        data.mocap_quat[target] = data.xquat[body]
    last_stamp = last_host = None
    blocked = dict.fromkeys(SIDES, True)
    valid = stale = 0
    print("READY", flush=True)
    for row in rows(args.input, args.follow):
        stamp, host = row["sdk_timestamp_raw_ns"], row["host_monotonic_ns"]
        fresh = row["finite_pose_and_quaternion_norm_ok"] and stamp > 0 and (
            last_stamp is None or stamp > last_stamp)
        if not fresh and row["timestamp_unchanged_s"] < 0.25 and stamp == last_stamp:
            continue
        if not fresh or (last_host is not None and host - last_host > 250_000_000):
            blocked = dict.fromkeys(SIDES, True)
            frame.row = dict(row, get_left_grip=0., get_right_grip=0.)
            ctrl._update_ik()
        if not fresh:
            stale += 1
            continue
        last_stamp, last_host = stamp, host
        frame.row = dict(row)
        active = []
        fingers = []
        for side in SIDES:
            grip = "get_" + side + "_grip"
            if row[grip] < 0.2:
                blocked[side] = False
            if blocked[side]:
                frame.row[grip] = 0.
            active.append(frame.row[grip] > 0.5)
            gripper = manipulator_config[side]["gripper_config"]
            trigger = float(row["get_" + side + "_trigger"])
            fingers.append(np.asarray(gripper["open_pos"]) + trigger * (
                np.asarray(gripper["close_pos"]) - gripper["open_pos"]))
        previous_q = data.qpos.copy()
        holds = {}
        # Repeat the same ~10 Hz probe sample at the delivery IK solver's 5 ms step.
        for _ in range(round(0.1 / ctrl.dt) if any(active) else 1):
            ctrl._update_ik()
            candidate = ctrl.configuration.q.copy()
            if args.guard:
                for side, idx in arm_indices.items():
                    limits = model.jnt_range[idx]
                    if not np.isfinite(candidate[idx]).all() or np.any(candidate[idx] < limits[:,0]) or np.any(candidate[idx] > limits[:,1]):
                        holds[side] = "joint_limit"
                    if side in holds:
                        candidate[idx] = previous_q[idx]
                        frame.row["get_" + side + "_grip"] = 0.
                ctrl.configuration.update(candidate)
            data.qpos[:] = candidate
            for side, finger in zip(SIDES, fingers):
                for name, value in zip(manipulator_config[side]["gripper_config"]["joint_names"], finger):
                    data.joint(name).qpos[0] = value
            mujoco.mj_forward(model, data)
        if args.guard:
            for i, side in enumerate(SIDES):
                if active[i] and np.linalg.norm(data.xpos[bodies[i]] - data.mocap_pos[target_ids[i]]) > .010:
                    holds.setdefault(side, "position_error")
                if side in holds:
                    blocked[side] = True
                    data.qpos[arm_indices[side]] = previous_q[arm_indices[side]]
                    frame.row["get_" + side + "_grip"] = 0.
            if holds:
                ctrl.configuration.update(data.qpos.copy())
                mujoco.mj_forward(model, data)
        finite = np.isfinite(data.qpos).all()
        within = np.all((data.qpos >= model.jnt_range[:, 0] - 1e-5) &
                        (data.qpos <= model.jnt_range[:, 1] + 1e-5))
        records = []
        for i, body in enumerate(bodies):
            pos = data.xpos[body]
            quat = data.xquat[body]
            target = data.mocap_pos[target_ids[i]]
            goal_quat = data.mocap_quat[target_ids[i]]
            angle = 2 * np.arccos(np.clip(abs(quat @ goal_quat), 0., 1.))
            records.append(dict(pos=pos.tolist(), quat=quat.tolist(), target=target.tolist(),
                                err_mm=float(np.linalg.norm(pos-target)*1000),
                                err_deg=float(np.degrees(angle)), finger_m=float(fingers[i][0])))
        visual = {"bodies": np.round(np.column_stack((data.xpos, data.xquat)), 6).tolist()} if args.visual_frames else {}
        print("FRAME", json.dumps(dict(**visual, holds=holds, t=host/1e9, active=[ctrl.vr_processor.ref_ee_xyz[s] is not None for s in SIDES], sides=records,
                                       valid=bool(finite and within))), flush=True)
        valid += 1
    print("END", valid, stale, flush=True)


if __name__ == "__main__":
    main()
