"""Check whether the saved LeRobot actions reproduce the pick and place in MuJoCo."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

from expert import RobotIO, advance_frame
from scene import build_scene


HOME_FRAMES = 15
HOME_JOINT_TOL_RAD = 0.005
HOME_FINGER_TOL_M = 0.0005

# Cartesian measurement thresholds in the fixed torso's world coordinate frame.
# The delivered grippers have a 3 mm left/right mounting offset.
MIRROR_GEOMETRY_LIMITS = {
    "elbow_axis_distance_m": .002, "elbow_axis_angle_rad": .01,
    "joint5_position_m": .002, "wrist_joint7_position_m": .002,
    "task_tcp_position_m": .005, "pad_midpoint_m": .005,
    "left_pad1_to_right_pad2_m": .005, "left_pad2_to_right_pad1_m": .005,
}


def measure_home_window(states, home):
    """Compare both arms to the actual reset pose at each recorded timestamp."""
    errors = np.abs(np.asarray(states).reshape(-1, 2, 8) - home.reshape(2, 8))
    joints, fingers = errors[:, :, :7], errors[:, :, 7]
    return {
        "within_tolerance": bool(len(errors) == HOME_FRAMES and
                                 np.all(joints <= HOME_JOINT_TOL_RAD) and
                                 np.all(fingers <= HOME_FINGER_TOL_M)),
        "window_max_joint_error_rad": float(joints.max()),
        "window_max_finger_error_m": float(fingers.max()),
        "final_joint_errors_rad_left_right": joints[-1].tolist(),
        "final_finger_errors_m_left_right": fingers[-1].tolist(),
    }


def mirror_geometry(data):
    reflection = np.array([1, -1, 1])

    def separation(left, right):
        return float(np.linalg.norm(reflection * left - right))

    # J4 anchors differ by 63 mm along the same hinge line in the delivered asset.
    # Compare line directions and perpendicular distances, independent of origin choice.
    left, right = (data.joint(f"xarm_{side}_joint4") for side in ("left", "right"))
    axis_l, axis_r = reflection * left.xaxis, right.xaxis
    delta = reflection * left.xanchor - right.xanchor
    axis_distance = max(np.linalg.norm(np.cross(delta, axis)) for axis in (axis_l, axis_r))
    axis_angle = np.arctan2(np.linalg.norm(np.cross(axis_l, axis_r)), abs(np.dot(axis_l, axis_r)))
    pad_l = [data.geom(f"left_pad{i}").xpos for i in (1, 2)]
    pad_r = [data.geom(f"right_pad{i}").xpos for i in (1, 2)]
    return {
        "elbow_axis_distance_m": float(axis_distance), "elbow_axis_angle_rad": float(axis_angle),
        "joint5_position_m": separation(data.joint("xarm_left_joint5").xanchor,
                                        data.joint("xarm_right_joint5").xanchor),
        "wrist_joint7_position_m": separation(data.joint("xarm_left_joint7").xanchor,
                                              data.joint("xarm_right_joint7").xanchor),
        "task_tcp_position_m": separation(data.site("left_tcp").xpos, data.site("right_tcp").xpos),
        "pad_midpoint_m": separation(np.mean(pad_l, axis=0), np.mean(pad_r, axis=0)),
        "left_pad1_to_right_pad2_m": separation(pad_l[0], pad_r[1]),
        "left_pad2_to_right_pad1_m": separation(pad_l[1], pad_r[0]),
    }


def mirror_window(states, reference, signs):
    arms = np.asarray(states).reshape(-1, 2, 8)
    joints = np.abs(arms[:, 1, :7] - arms[:, 0, :7] * signs)
    fingers = np.abs(arms[:, 1, 7] - arms[:, 0, 7])
    reference_error = measure_home_window(states, reference)
    return {
        "passed": bool(reference_error["within_tolerance"] and np.all(joints <= HOME_JOINT_TOL_RAD)
                       and np.all(fingers <= HOME_FINGER_TOL_M)),
        "reference_home": reference_error,
        "max_mirror_error_per_joint_rad": joints.max(axis=0).tolist(),
        "max_gripper_opening_difference_m": float(fingers.max()),
    }


def load_episode(root, episode):
    rows = []
    for part in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(
            part, columns=["frame_index", "action", "observation.state"],
            filters=[("episode_index", "=", episode)],
        )
        rows.extend(table.to_pylist())
    rows.sort(key=lambda row: row["frame_index"])
    if not rows or [r["frame_index"] for r in rows] != list(range(len(rows))):
        raise ValueError("Episode is empty or has missing or duplicate frames")
    return rows


def cube_contacts(data, cube_geom):
    touched = set()
    for contact in data.contact[:data.ncon]:
        if contact.efc_address < 0 or contact.dist > 0.0001:
            continue
        if contact.geom1 == cube_geom:
            touched.add(contact.geom2)
        elif contact.geom2 == cube_geom:
            touched.add(contact.geom1)
    return touched


def replay(root, episode, seed, require_home=False, require_mirrored_home=False):
    rows = load_episode(root, episode)
    model, data = build_scene(seed=seed, initial_state=rows[0]["observation.state"])
    io = RobotIO(model)
    home = io.state(data)
    replay_tail = []
    if require_mirrored_home:
        from scene import RIGHT_MIRROR_SIGNS
        ref_model, ref_data = build_scene(seed=seed)
        reference = RobotIO(ref_model).state(ref_data)
        reference_geometry = mirror_geometry(ref_data)
        mirror_samples = {"first": [], "last": []}
    cube = model.geom("cube")
    pad_ids = {model.geom(name).id for name in ("right_pad1", "right_pad2")}
    floor = model.geom("tray_floor")
    z0 = float(data.geom("cube").xpos[2])
    errors = []
    peak_lift = 0.0
    bilateral_lift_frames = 0
    for frame, row in enumerate(rows):
        state = np.asarray(io.state(data))
        action = np.asarray(row["action"])
        if state.shape != (16,) or action.shape != (16,) or not np.all(np.isfinite(action)):
            raise ValueError(f"Invalid state or action at frame {frame}")
        errors.append(np.abs(state - np.asarray(row["observation.state"])))
        early = frame < HOME_FRAMES
        late = frame >= len(rows) - HOME_FRAMES
        if (require_home or require_mirrored_home) and late:
            replay_tail.append(state.copy())
        if require_mirrored_home and (early or late):
            sample = (row["observation.state"], state.copy(), mirror_geometry(data))
            if early:
                mirror_samples["first"].append(sample)
            if late:
                mirror_samples["last"].append(sample)
        data.ctrl[:] = io.controls(action)
        advance_frame(model, data, frame)
        lift = float(data.geom("cube").xpos[2] - z0)
        peak_lift = max(peak_lift, lift)
        if lift > 0.025 and pad_ids <= cube_contacts(data, cube.id):
            bilateral_lift_frames += 1

    # Continue with the final recorded targets to check that the released cube stays put.
    before = data.geom("cube").xpos.copy()
    contact_floor = True
    released = True
    max_drift = 0.0
    for _ in range(round(0.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        touched = cube_contacts(data, cube.id)
        contact_floor &= floor.id in touched
        released &= pad_ids.isdisjoint(touched)
        max_drift = max(max_drift, float(np.linalg.norm(data.geom("cube").xpos - before)))
    # Account for the orientation of the cube when checking the tray's inner edges.
    floor_rotation = data.geom("tray_floor").xmat.reshape(3, 3)
    cube_rotation = data.geom("cube").xmat.reshape(3, 3)
    cube_half = np.abs(floor_rotation.T @ cube_rotation) @ cube.size
    offset = floor_rotation.T @ (data.geom("cube").xpos - data.geom("tray_floor").xpos)
    inner_half = np.array([
        abs((floor_rotation.T @ (data.geom(wall).xpos - data.geom("tray_floor").xpos))[axis])
        - model.geom(wall).size[axis]
        for axis, wall in enumerate(("tray_x_high", "tray_y_high"))
    ])
    inside = bool(np.all(np.abs(offset[:2]) + cube_half[:2] <= inner_half + 1e-5))
    max_errors = np.max(errors, axis=0)
    joint_error = float(max(np.delete(max_errors, [7, 15])))
    finger_error = float(max(max_errors[[7, 15]]))
    passed = (bilateral_lift_frames > 0 and inside and contact_floor and released
              and max_drift < 0.003 and joint_error < 0.03 and finger_error < 0.0015)
    report = {
        "passed": bool(passed), "episode": episode, "seed": seed, "frames": len(rows),
        "peak_cube_lift_m": peak_lift, "lifted_frames_touching_both_right_pads": bilateral_lift_frames,
        "fully_inside_tray": inside, "supported_by_tray_throughout_final_half_second": bool(contact_floor),
        "clear_of_right_fingers_throughout_final_half_second": bool(released),
        "max_cube_drift_final_half_second_m": max_drift, "max_replay_joint_error_rad": joint_error,
        "max_replay_finger_error_m": finger_error,
    }
    if require_home or require_mirrored_home:
        recorded_tail = [row["observation.state"] for row in rows[-HOME_FRAMES:]]
        recorded_home = measure_home_window(recorded_tail, home)
        replayed_home = measure_home_window(replay_tail, home)
        # Dataset commands are float32. Compare against the exact representable target.
        command_is_home = np.array_equal(rows[-1]["action"], home.astype(np.float32))
        home_ok = recorded_home["within_tolerance"] and replayed_home["within_tolerance"] and command_is_home
        report["home"] = {
            "passed": bool(home_ok), "first_recorded_frame_checked": len(rows) - len(recorded_tail),
            "frames_checked": len(recorded_tail), "frames_required": HOME_FRAMES,
            "joint_tolerance_rad": HOME_JOINT_TOL_RAD, "finger_tolerance_m": HOME_FINGER_TOL_M,
            "final_command_equals_initial_state_float32": bool(command_is_home),
            "initial_joint_positions_rad_left_right": home.reshape(2, 8)[:, :7].tolist(),
            "initial_finger_positions_m_left_right": home.reshape(2, 8)[:, 7].tolist(),
            "recorded": recorded_home, "replayed": replayed_home,
        }
        report["passed"] = bool(report["passed"] and home_ok)
    if require_mirrored_home:
        # Unlike ordinary historical replay, the expected pose comes from a new
        # default reset; a self-consistent recording of a different pose must fail.
        final_default_target = np.array_equal(rows[-1]["action"], reference.astype(np.float32))
        mirrored = {
            "reference": "Independent default scene reset, with no recorded angles supplied.",
            "right_joint_signs_from_left": list(RIGHT_MIRROR_SIGNS),
            "geometry_tolerances": MIRROR_GEOMETRY_LIMITS,
            "reference_geometry": reference_geometry,
            "final_command_equals_default_home_float32": bool(final_default_target),
        }
        for label, samples in mirror_samples.items():
            recorded, replayed_states, geometry = zip(*samples)
            recorded_check = mirror_window(recorded, reference, RIGHT_MIRROR_SIGNS)
            replayed_check = mirror_window(replayed_states, reference, RIGHT_MIRROR_SIGNS)
            maxima = {key: max(frame[key] for frame in geometry) for key in MIRROR_GEOMETRY_LIMITS}
            geometry_ok = all(maxima[key] <= bound for key, bound in MIRROR_GEOMETRY_LIMITS.items())
            mirrored[label] = {
                "passed": bool(recorded_check["passed"] and replayed_check["passed"] and geometry_ok),
                "frames_checked": len(samples), "recorded": recorded_check, "replayed": replayed_check,
                "max_geometry_mirror_errors": maxima, "geometry_passed": bool(geometry_ok),
            }
        mirrored["passed"] = bool(final_default_target and mirrored["first"]["passed"] and mirrored["last"]["passed"])
        report["mirrored_home"] = mirrored
        report["passed"] = bool(report["passed"] and mirrored["passed"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--require-home", action="store_true",
                        help="Require a home target and 15 recorded and replayed frames in home tolerance")
    parser.add_argument("--require-mirrored-home", action="store_true",
                        help="Also require mirror symmetry and the default home pose in the first and last 15 frames")
    args = parser.parse_args()
    result = replay(args.dataset, args.episode, args.seed, require_home=args.require_home,
                    require_mirrored_home=args.require_mirrored_home)
    output = json.dumps(result, indent=2)
    print(output)
    if args.report:
        args.report.write_text(output + "\n")
    raise SystemExit(0 if result["passed"] else 1)
