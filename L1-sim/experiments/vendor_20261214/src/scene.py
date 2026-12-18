"""Dynamic L1 pick-and-place scene built on the delivered dual-arm MuJoCo asset."""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


FPS = 30
SUBSTEPS = 10
TABLE_Z = 0.380
CUBE_HALF = 0.016
TRAY_INNER_HALF = 0.055
TRAY_FLOOR_Z = TABLE_Z + 0.008
CAMERAS = ("head", "left_wrist", "right_wrist")
SIDES = ("left", "right")
DEFAULT_ASSETS = Path(__file__).resolve().parent / "assets" / "xarm"
# Reflect joint rotations in the torso's sagittal plane using the delivered MJCF axes.
LEFT_READY = (.14134, -.44401, .05349, 1.5, -.01240, .12722, -.00620)
RIGHT_MIRROR_SIGNS = (-1, -1, -1, 1, -1, -1, -1)
HOME = {
    "left": LEFT_READY,
    "right": tuple(angle * sign for angle, sign in zip(LEFT_READY, RIGHT_MIRROR_SIGNS)),
}


def _vec(array):
    return " ".join(f"{value:.10g}" for value in array)


def _camera_axes(eye, target, up):
    backward = np.subtract(eye, target, dtype=float)
    backward /= np.linalg.norm(backward)
    right = np.cross(up, backward)
    right /= np.linalg.norm(right)
    return _vec(np.r_[right, np.cross(backward, right)])


def _at(node, tag, **kwargs):
    return ET.SubElement(node, tag, **kwargs)


def _mount_wrist(world, side):
    hand = world.find(f".//body[@name='xarm_{side}_hand']")
    # Two small rubber pads replace the convex hulls of the two fingertip meshes.
    # Keep the delivered finger bodies, inertias, opposing slide axes and equality.
    for index, finger_name in enumerate(("right", "left"), 1):
        finger = hand.find(f"body[@name='xarm_{side}_{finger_name}_finger']")
        finger.remove(finger.find("geom[@class='collision']"))
        sign = 1 if index == 1 else -1
        _at(finger, "geom", name=f"{side}_pad{index}", type="box",
            pos=_vec((0, sign * .003, .065)), size=".011 .003 .010",
            friction="1.4 .005 .0001", condim="4", priority="2",
            solref=".008 1", rgba=".12 .12 .12 1")
    _at(hand, "site", name=f"{side}_tcp", pos="0 .006 .08",
        size=".002", group="4", rgba="0 0 0 0")
    camera_pos = np.array((.062, .006, .004))
    # Left orientation is calibrated once in the parked pose after compilation.
    _at(hand, "camera", name=f"{side}_wrist", mode="fixed", fovy="80",
        pos=_vec(camera_pos),
        xyaxes=_camera_axes(camera_pos, (0, .006, .115), (0, 1, 0)))


def _workspace(world):
    _at(world, "light", pos=".30 -.35 1.75", dir="0 0 -1",
        diffuse=".78 .78 .78", ambient=".30 .30 .30", directional="true")
    _at(world, "light", pos="1 .4 1.2", dir="-.4 -.2 -1",
        diffuse=".32 .32 .32", castshadow="false")
    _at(world, "geom", name="ground", type="plane", size="2 2 .03",
        rgba=".40 .42 .44 1")
    # +X is forward; Y=0 is the L1 torso midline. Keep the near edge at x=.225.
    table_center_x = .525
    _at(world, "geom", name="table", type="box",
        pos=_vec((table_center_x, 0, TABLE_Z - .016)), size=".30 .45 .016",
        rgba=".53 .42 .32 1", friction=".85 .005 .0001")
    tray = _at(world, "body", name="tray", pos=_vec((.39, -.16, TRAY_FLOOR_Z)))
    blue = ".07 .37 .68 1"
    _at(tray, "geom", name="tray_floor", type="box", pos="0 0 -.004",
        size=".061 .061 .004", rgba=blue)
    for axis_ix, axis in enumerate("xy"):
        for sign, label in ((-1, "low"), (1, "high")):
            position = [0., 0., .007]
            position[axis_ix] = sign * (TRAY_INNER_HALF + .003)
            half_size = [.061, .061, .007]
            half_size[axis_ix] = .003
            _at(tray, "geom", name=f"tray_{axis}_{label}", type="box",
                pos=_vec(position), size=_vec(half_size), rgba=blue)
    cube = _at(world, "body", name="cube", pos=_vec((.32, -.285, TABLE_Z+CUBE_HALF)))
    _at(cube, "freejoint", name="cube_joint")
    _at(cube, "geom", name="cube", type="box", size=_vec((CUBE_HALF,)*3),
        rgba=".90 .17 .065 1", mass=".035", condim="4",
        friction="1 .005 .0001", solref=".008 1")
    # A head camera rigidly mounted on the fixed upper body, looking forward and down.
    torso = world.find("body[@name='xarm_body_link0']")
    eye = (.080, .00, 1.02)
    _at(torso, "camera", name="head", mode="fixed", fovy="68",
        pos=_vec(eye), xyaxes=_camera_axes(eye, (table_center_x, 0, TABLE_Z), (0,0,1)))


@lru_cache(maxsize=6)
def _template(asset_dir, shape=None):
    root = ET.parse(asset_dir / "xarm_bimanual.xml").getroot()
    root.find("compiler").set("meshdir", str((asset_dir / "meshes").resolve()))
    _at(root, "option", timestep=str(1 / (FPS * SUBSTEPS)), integrator="implicitfast",
        iterations="40", cone="elliptic", gravity="0 0 -9.81")
    visual = _at(root, "visual")
    _at(visual, "map", znear=".006")
    _at(visual, "quality", shadowsize="1024")
    world = root.find("worldbody")
    for child in list(world):
        if child.get("mocap") == "true" or child.tag == "camera":
            world.remove(child)
    # Compensate arm link gravity, as in a position-controlled manipulation robot.
    # The cube retains unmodified gravity. Arm/table/self collisions stay enabled.
    for body in world.iter("body"):
        body.set("gravcomp", "1")
    actuator = root.find("actuator")
    for side in SIDES:
        for number, (kp, kv, maximum) in enumerate(zip(
                (550, 550, 320, 380, 180, 160, 160),
                (30, 30, 16, 16, 8, 7, 7), (40, 40, 27, 27, 7, 7, 7)), 1):
            joint = world.find(f".//joint[@name='xarm_{side}_joint{number}']")
            joint.set("damping", ".8")
            joint.set("armature", ".025")
            a = actuator.find(f"position[@name='{side}_joint{number}_ctrl']")
            a.set("kp", str(kp))
            a.set("kv", str(kv))
            a.set("forcerange", f"-{maximum} {maximum}")
        for number in (1, 2):
            a = actuator.find(f"position[@name='{side}_finger{number}_ctrl']")
            a.set("kp", "450")
            a.set("kv", "3")
            a.set("forcerange", "-8 8")
        _mount_wrist(world, side)
    _workspace(world)
    if shape is not None:
        kind, size = shape
        obj = world.find(".//geom[@name='cube']")
        obj.set("type", kind)
        obj.set("size", _vec(size))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def build_scene(seed=0, asset_dir=None, initial_state=None, layout=None):
    """Reset to mirrored ready arms, or to the 16-D initial state of a saved rollout."""
    shape = (layout["geom"], tuple(layout["size"])) if layout else None
    model = copy.copy(_template(Path(asset_dir or DEFAULT_ASSETS).resolve(), shape))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    cube_xy = np.array((.32, -.285)) + rng.uniform(-.012, .012, 2)
    tray_xy = np.array((.39, -.160)) + rng.uniform(-.008, .008, 2)
    yaw = rng.uniform(-.20, .20) * .5
    height = CUBE_HALF
    if layout is not None:
        if layout.get("multiccd"):
            model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
        cube_xy, tray_xy = layout["object_xy"], layout["tray_xy"]
        yaw, height = layout["yaw"] / 2, layout["size"][-1]
        model.geom("cube").rgba[:3] = layout["color"]
        light = model.nlight - 2
        model.light_dir[light] = layout["light_dir"]
        model.light_diffuse[light] = layout["diffuse"]
        model.light_ambient[light] = layout["ambient"]
    model.body("tray").pos[:2] = tray_xy
    data.joint("cube_joint").qpos[:3] = (*cube_xy, TABLE_Z + height + .0001)
    data.joint("cube_joint").qpos[3:] = [np.cos(yaw), 0, 0, np.sin(yaw)]
    if initial_state is None:
        initial_state = np.r_[HOME["left"], .032, HOME["right"], .032]
    initial_state = np.asarray(initial_state, dtype=float)
    if initial_state.shape != (16,) or not np.isfinite(initial_state).all():
        raise ValueError("Expected 16 finite initial joint angles and finger positions")
    for side, state in zip(SIDES, initial_state.reshape(2, 8)):
        for number, angle in enumerate(state[:7], 1):
            data.joint(f"xarm_{side}_joint{number}").qpos[0] = angle
            data.actuator(f"{side}_joint{number}_ctrl").ctrl[0] = angle
        for number in (1, 2):
            data.joint(f"xarm_{side}_finger_joint{number}").qpos[0] = state[7]
            data.actuator(f"{side}_finger{number}_ctrl").ctrl[0] = state[7]
    mujoco.mj_forward(model, data)
    # Left wrist is a fixed secondary view of the interaction workspace. This
    # mounting transform is independent of object/tray poses and random seed.
    body = data.body("xarm_left_hand")
    rotation = body.xmat.reshape(3, 3)
    camera = model.camera("left_wrist")
    nominal_target = rotation.T @ (np.array((.35,-.22,.41)) - body.xpos)
    up = rotation.T @ np.array((0.,0.,1.))
    axes = np.fromstring(_camera_axes(camera.pos, nominal_target, up), sep=" ")
    matrix = np.column_stack((axes[:3], axes[3:], np.cross(axes[:3], axes[3:])))
    mujoco.mju_mat2Quat(camera.quat, matrix.flatten())
    mujoco.mj_forward(model, data)
    return model, data
