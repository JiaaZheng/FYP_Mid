"""Contact-driven 30 Hz right-arm pick and place, using simulation state for planning."""

import argparse
import json

import mujoco
import numpy as np
from scipy.optimize import least_squares

from scene import FPS, TRAY_INNER_HALF, build_scene


SIDES = ("left", "right")


class RobotIO:
    """L1 policy order is [left J1..7, single finger, right J1..7, single finger]."""

    def __init__(self, model):
        self.nu = model.nu
        self.ctrl_ids = []
        self.joint_addresses = []
        self.finger_addresses = []
        for side in SIDES:
            names = [f"{side}_joint{i}_ctrl" for i in range(1, 8)]
            names += [f"{side}_finger{i}_ctrl" for i in (1, 2)]
            ids = [model.actuator(name).id for name in names]
            self.ctrl_ids.append(ids)
            joints = model.actuator_trnid[ids, 0]
            self.joint_addresses.append(model.jnt_qposadr[joints[:7]])
            self.finger_addresses.append(model.jnt_qposadr[joints[7:]])

    def state(self, data):
        return np.concatenate([
            np.r_[data.qpos[joints], data.qpos[fingers].mean()]
            for joints, fingers in zip(self.joint_addresses, self.finger_addresses)
        ])

    def controls(self, action):
        action = np.asarray(action)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError("Expected 16 finite L1 targets")
        ctrl = np.zeros(self.nu)
        for ids, values in zip(self.ctrl_ids, action.reshape(2, 8)):
            ctrl[ids] = np.r_[values, values[-1]]
        return ctrl


def advance_frame(model, data, frame_index):
    """Integrate one 30 Hz control interval, including fractional step carry."""
    steps_per_frame = 1 / (FPS * model.opt.timestep)
    steps = round((frame_index + 1) * steps_per_frame) - round(frame_index * steps_per_frame)
    mujoco.mj_step(model, data, nstep=steps)
    mujoco.mj_forward(model, data)


class ArmIK:
    def __init__(self, model, data, io):
        self.model = model
        self.data = mujoco.MjData(model)
        self.data.qpos[:] = data.qpos
        self.site = model.site("right_tcp").id
        self.qaddr = io.joint_addresses[1]
        joints = model.actuator_trnid[io.ctrl_ids[1][:7], 0]
        self.lo, self.hi = model.jnt_range[joints].T

    def solve(self, xyz, rotation, initial):
        def residual(q):
            self.data.qpos[self.qaddr] = q
            mujoco.mj_kinematics(self.model, self.data)
            pos = self.data.site_xpos[self.site]
            mat = self.data.site_xmat[self.site].reshape(3, 3)
            return np.r_[pos - xyz, .13 * (mat[:, 1:] - rotation[:, 1:]).flatten(),
                         .0002 * (q - initial)]

        joint = least_squares(residual, np.clip(initial, self.lo, self.hi),
                              bounds=(self.lo, self.hi), max_nfev=90,
                              ftol=1e-9, xtol=1e-9, gtol=1e-9).x
        error = residual(joint)
        return joint, float(np.linalg.norm(error[:3]) + np.linalg.norm(error[3:9]))

    def plan(self, poses, home):
        # A square has four equivalent face-aligned grasps. Choose one feasible
        # for the whole path without crossing an IK branch during transfer.
        best = None
        for yaw in (0., np.pi / 2, -np.pi / 2, np.pi):
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.]])
            points, errors = [], []
            prev = home
            for xyz in poses:
                prev, error = self.solve(xyz, rotation, prev)
                points.append(prev)
                errors.append(error)
            length = np.abs(np.diff(np.vstack([home, *points]), axis=0)).sum()
            score = max(errors) + .00004 * length
            if best is None or score < best[0]:
                best = (score, points, max(errors))
        if best[2] > .014:
            raise RuntimeError(f"Right-arm grasp not reachable (weighted IK error {best[2]:.4f} m)")
        return best[1]


def object_half_extent(model, data, geom):
    rotation = data.geom_xmat[geom].reshape(3, 3)
    size = model.geom_size[geom]
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return size[0] * np.linalg.norm(rotation[:, :2], axis=1) + size[1] * abs(rotation[:, 2])
    return abs(rotation) @ size


class ObjectChecks:
    def __init__(self, model, data):
        self.cube = model.geom("cube").id
        self.body = model.body("cube").id
        self.tray = model.body("tray").id
        self.floor = model.geom("tray_floor").id
        self.pads = {model.geom(f"right_pad{i}").id for i in (1, 2)}
        self.robot_geoms = {g for g, b in enumerate(model.geom_bodyid)
                            if model.body(b).name.startswith("xarm_")}
        self.workspace_geoms = {self.cube, model.geom("table").id}
        self.workspace_geoms.update(np.flatnonzero(model.geom_bodyid == self.tray))
        self.return_contact_frames = 0
        self.start = data.geom_xpos[self.cube].copy()
        self.held_lift = 0.
        self.stable_frames = 0
        self.contact_frames = 0
        self.was_released = False
        self.inside = False
        self.on_tray = False
        self.pad_free = False

    def observe(self, model, data, phase):
        contacting = set()
        is_return = phase in ("clear_tray", "align_home", "return_home", "hold_home")
        return_contact = False
        for i in range(data.ncon):
            contact = data.contact[i]
            if contact.dist > .0001 or contact.efc_address < 0:
                continue
            pair = (contact.geom1, contact.geom2)
            if self.cube in pair:
                contacting.add(pair[0] if pair[1] == self.cube else pair[1])
            if is_return and self.robot_geoms.intersection(pair) and self.workspace_geoms.intersection(pair):
                return_contact = True
        self.return_contact_frames += int(return_contact)
        touching_pads = self.pads.intersection(contacting)
        position = data.geom_xpos[self.cube]
        if touching_pads == self.pads:
            self.contact_frames += 1
            self.held_lift = max(self.held_lift, float(position[2] - self.start[2]))
        self.on_tray = self.floor in contacting
        half_extent = object_half_extent(model, data, self.cube)
        displacement = abs(position[:2] - data.xpos[self.tray, :2])
        self.inside = bool(np.all(displacement + half_extent[:2] < TRAY_INNER_HALF))
        self.pad_free = not touching_pads
        if phase in ("release", "retreat", "settle") and self.pad_free and self.held_lift >= .04:
            self.was_released = True
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, self.body, velocity, 0)
        stationary = np.linalg.norm(velocity[3:]) < .004 and np.linalg.norm(velocity[:3]) < .12
        if self.was_released and self.inside and self.on_tray and self.pad_free and stationary:
            self.stable_frames += 1
        else:
            self.stable_frames = 0

    def result(self, data):
        return dict(success=bool(self.stable_frames >= FPS // 2 and self.held_lift >= .04),
                    bilateral_contact_frames=self.contact_frames, contact_lift_m=self.held_lift,
                    released=self.was_released, cube_inside_tray=self.inside,
                    cube_contact_tray=self.on_tray, cube_clear_of_fingers=self.pad_free,
                    stable_seconds=self.stable_frames / FPS, cube_initial_xyz=self.start.tolist(),
                    cube_final_xyz=data.geom_xpos[self.cube].tolist())


def rollout(*, seed=0, on_frame=None, layout=None):
    model, data = build_scene(seed=seed, layout=layout)
    io = RobotIO(model)
    home = io.state(data)
    checks = ObjectChecks(model, data)
    cube = checks.start.copy()
    tray = data.xpos[checks.tray].copy()
    z_clear = max(cube[2], tray[2]) + .092
    above_cube = np.r_[cube[:2], z_clear]
    above_tray = np.r_[tray[:2], z_clear]
    placement = np.r_[tray[:2], tray[2] + object_half_extent(model, data, checks.cube)[2] + .005]
    endpoints = [above_cube, cube, above_cube, above_tray, placement, above_tray]
    ik = ArmIK(model, data, io)
    approach, grasp, lift, transfer, place, retreat = ik.plan(endpoints, home[8:15])
    # The symmetric ready gripper sits beside the tray. Leave and approach it vertically.
    tcp = data.site("right_tcp")
    above_home, home_ik_error = ik.solve(
        tcp.xpos + np.array([0., 0., .075]), tcp.xmat.reshape(3, 3), home[8:15]
    )
    if home_ik_error > .014:
        raise RuntimeError(f"Cannot reach the clearance position above home ({home_ik_error:.4f} m)")
    opened, closed = .038, .002
    phases = [
        ("hold_initial", home[8:15], home[15], .75),
        ("lift_from_home", above_home, home[15], 1.00),
        ("approach", approach, opened, 1.50),
        ("descend", grasp, opened, 1.00),
        ("grasp", grasp, closed, .80),
        ("lift", lift, closed, 1.00),
        ("transfer", transfer, closed, 1.25),
        ("lower", place, closed, 1.00),
        ("release", place, opened, .70),
        ("retreat", retreat, opened, .90),
        ("settle", retreat, opened, .65),
        ("clear_tray", approach, opened, 1.25),
        ("align_home", above_home, home[15], 1.25),
        ("return_home", home[8:15], home[15], 1.8),
        ("hold_home", home[8:15], home[15], .75),
    ]
    frame = 0
    previous = home.copy()
    stable_placement_before_return = False
    for phase, joints, grip, duration in phases:
        if phase == "clear_tray":
            stable_placement_before_return = checks.stable_frames >= FPS // 2
        target = np.r_[home[:8], joints, grip]
        count = round(duration * FPS)
        for i in range(count):
            t = (i + 1) / count
            mix = t ** 3 * (10 + t * (-15 + 6 * t))
            # Apply exactly the float32 target stored in the LeRobot action.
            action = (previous + (target - previous) * mix).astype(np.float32)
            data.ctrl[:] = io.controls(action)
            if on_frame is not None:
                on_frame(model, data, io.state(data), action.copy(), phase)
            advance_frame(model, data, frame)
            checks.observe(model, data, phase)
            frame += 1
        previous = target
    outcome = checks.result(data)
    home_error = np.abs(io.state(data) - home)
    joint_error = float(np.max(np.delete(home_error, [7, 15])))
    finger_error = float(np.max(home_error[[7, 15]]))
    at_home = joint_error <= .005 and finger_error <= .0005
    outcome.update(success=(outcome["success"] and stable_placement_before_return and at_home
                            and checks.return_contact_frames == 0),
                   stable_placement_before_return=stable_placement_before_return,
                   at_home=at_home, final_home_joint_error_rad=joint_error,
                   final_home_finger_error_m=finger_error, return_contact_frames=checks.return_contact_frames)
    return dict(seed=seed, frames=frame, fps=FPS, **outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = rollout(seed=args.seed)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["success"] else 1)
