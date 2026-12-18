"""One fixed-seed, inference-only Pi0.5 trial on the simulated L1."""

import argparse
from contextlib import ExitStack
from fractions import Fraction
from io import BytesIO
import json
import os
from pathlib import Path
import time
import urllib.request

os.environ.setdefault("MUJOCO_GL", "egl")

import av
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from expert import RobotIO, advance_frame
from observer import camera as observer_camera
from replay_demo import cube_contacts
from scene import CAMERAS, FPS, TRAY_INNER_HALF, build_scene


PROMPT = "Pick up the red cube with the right gripper and place it in the blue tray."
ENDPOINT = "http://127.0.0.1:18785"
MODEL_ID = "lerobot/pi05_base"
MODEL_REVISION = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
HORIZON = 15 * FPS
REPLAN = 10
SEED = 0
POLICY_SIZE = (480, 360)
OBSERVER_SIZE = (960, 720)
LABEL_HEIGHT = 64
AXES = [
    f"{side}_{name}" for side in ("left", "right")
    for name in ("j1", "j2", "j3", "j4", "j5", "j6", "j7", "finger")
]


def control_bounds(model, io):
    # Physical actuator and joint bounds must both admit the commanded value.
    limits = []
    for ids in io.ctrl_ids:
        joints = model.actuator_trnid[ids, 0]
        if not (model.jnt_limited[joints].all() and model.actuator_ctrllimited[ids].all()):
            raise ValueError("The L1 action adapter requires explicit joint and actuator bounds")
        lo = np.maximum(model.jnt_range[joints, 0], model.actuator_ctrlrange[ids, 0])
        hi = np.minimum(model.jnt_range[joints, 1], model.actuator_ctrlrange[ids, 1])
        limits.extend(zip(lo[:7], hi[:7]))
        limits.append((max(lo[7:]), min(hi[7:])))  # One command drives both fingers.
    low, high = np.asarray(limits).T
    if np.any(low >= high):
        raise ValueError("Invalid actuator ranges")
    return low, high


class PolicyClient:
    def __init__(self):
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def reset(self):
        request = urllib.request.Request(ENDPOINT + "/reset", data=b"", method="POST")
        with self.http.open(request, timeout=15) as response:
            return json.load(response)

    def health(self):
        with self.http.open(ENDPOINT + "/health", timeout=15) as response:
            return json.load(response)

    def infer(self, images, state):
        buffer = BytesIO()
        np.savez(buffer, **images, state=state, task=np.array(PROMPT))
        request = urllib.request.Request(
            ENDPOINT + "/infer", data=buffer.getvalue(),
            headers={"Content-Type": "application/octet-stream"}, method="POST",
        )
        with self.http.open(request, timeout=300) as response:
            raw = np.load(BytesIO(response.read()), allow_pickle=False)
        if raw.shape != (50, 32) or raw.dtype != np.float32 or not np.isfinite(raw).all():
            raise ValueError("Expected a finite, float32, normalized 50x32 action chunk")
        return raw


def require_checkpoint(metadata, expected_calls):
    expected = {"model_id": MODEL_ID, "revision": MODEL_REVISION, "seed": SEED,
                "model_seed": SEED, "calls": expected_calls}
    if not isinstance(metadata, dict) or metadata.get("strict_loading") is not True:
        raise ValueError("The policy service must confirm strict checkpoint loading")
    for name, value in expected.items():
        if metadata.get(name) != value:
            raise ValueError(f"Unexpected service {name}: expected {value!r}, got {metadata.get(name)!r}")


class ExternalVideo:
    def __init__(self, dest, renderer, viewpoint):
        self.renderer = renderer
        self.viewpoint = viewpoint
        self.width, self.height = OBSERVER_SIZE
        self.canvas = Image.new("RGB", (self.width, self.height + LABEL_HEIGHT), "#171b23")
        self.draw = ImageDraw.Draw(self.canvas)
        self.font = ImageFont.load_default(size=18)
        self.draw.text((15, 5), PROMPT, fill="white", font=self.font)
        self.container = av.open(str(dest), "w", options={"movflags": "+faststart"})
        self.stream = self.container.add_stream("libx264", rate=FPS)
        self.stream.width, self.stream.height = self.canvas.size
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": "18", "preset": "fast", "threads": "2"}

    def write(self, data, frame):
        self.renderer.update_scene(data, camera=self.viewpoint)
        self.canvas.paste(Image.fromarray(self.renderer.render()), (0, LABEL_HEIGHT))
        self.draw.rectangle((0, 32, self.width, LABEL_HEIGHT - 1), fill="#171b23")
        self.draw.text((15, 33), f"Pi0.5 zero-shot  |  simulation time {frame/FPS:05.2f} s",
                       fill="#c5d4e5", font=self.font)
        video_frame = av.VideoFrame.from_image(self.canvas)
        video_frame.pts, video_frame.time_base = frame, Fraction(1, FPS)
        for packet in self.stream.encode(video_frame):
            self.container.mux(packet)

    def close(self):
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()


class Assessment:
    """Read simulator-only quantities after an action. No feedback to the policy."""
    def __init__(self, model, data):
        self.cube = model.geom("cube")
        self.floor = model.geom("tray_floor").id
        self.right = {model.geom(f"right_pad{i}").id for i in (1, 2)}
        self.left = {model.geom(f"left_pad{i}").id for i in (1, 2)}
        self.xyz0 = data.geom("cube").xpos.copy()
        self.xyz = [self.xyz0]
        self.tcp = [data.site("right_tcp").xpos.copy()]
        self.tray = data.body("tray").xpos.copy()
        self.single = self.both = self.left_touch = self.current_stable = 0
        self.longest_stable = 0
        self.held_lift = 0.
        self.inside = self.support = self.released = False
        self.right_contacts = []
        self.first_single = self.first_both = self.first_stable = None

    def observe(self, model, data, frame):
        contacts = cube_contacts(data, self.cube.id)
        right = len(self.right & contacts)
        self.right_contacts.append(right)
        self.single += right == 1
        self.both += right == 2
        self.left_touch += bool(self.left & contacts)
        if right == 1 and self.first_single is None:
            self.first_single = frame
        if right == 2 and self.first_both is None:
            self.first_both = frame
        position = data.geom("cube").xpos.copy()
        self.xyz.append(position)
        self.tcp.append(data.site("right_tcp").xpos.copy())
        if right == 2:
            self.held_lift = max(self.held_lift, float(position[2] - self.xyz0[2]))
        half = np.abs(data.geom("cube").xmat.reshape(3, 3)) @ self.cube.size
        self.inside = bool(np.all(np.abs(position[:2] - self.tray[:2]) + half[:2] < TRAY_INNER_HALF))
        self.support = self.floor in contacts
        self.released = not ((self.left | self.right) & contacts)
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, model.body("cube").id, velocity, 0)
        still = np.linalg.norm(velocity[3:]) < .004 and np.linalg.norm(velocity[:3]) < .12
        if self.held_lift >= .04 and self.inside and self.support and self.released and still:
            self.current_stable += 1
            if self.current_stable >= FPS // 2 and self.first_stable is None:
                self.first_stable = frame
        else:
            self.current_stable = 0
        self.longest_stable = max(self.current_stable, self.longest_stable)

    def report(self):
        points, tips = np.asarray(self.xyz), np.asarray(self.tcp)
        distances = np.linalg.norm(tips - points, axis=1)
        return {
            "success_at_horizon": self.current_stable >= FPS // 2,
            "success_ever": self.first_stable is not None,
            "first_success_post_action_frame": self.first_stable,
            "exactly_one_right_pad_contact_frames": self.single,
            "both_right_pads_contact_frames": self.both, "left_pad_contact_frames": self.left_touch,
            "first_single_contact_post_action_frame": self.first_single,
            "first_bilateral_contact_post_action_frame": self.first_both,
            "max_bilateral_contact_lift_m": self.held_lift,
            "min_right_tcp_to_cube_center_m": float(distances.min()),
            "min_distance_sim_time_s": int(np.argmin(distances)) / FPS,
            "cube_start_xyz_m": points[0].tolist(), "cube_final_xyz_m": points[-1].tolist(),
            "tray_center_xyz_m": self.tray.tolist(),
            "cube_final_displacement_m": float(np.linalg.norm(points[-1] - points[0])),
            "cube_peak_displacement_m": float(np.linalg.norm(points - points[0], axis=1).max()),
            "cube_peak_lift_m": float(np.max(points[:, 2] - self.xyz0[2])),
            "cube_fully_inside_tray_at_end": self.inside, "cube_on_tray_at_end": self.support,
            "cube_clear_of_fingers_at_end": self.released,
            "longest_stable_placement_s": self.longest_stable / FPS,
            "stable_placement_at_end_s": self.current_stable / FPS,
        }


def run(dest):
    if dest.exists():
        raise FileExistsError(dest)
    client = PolicyClient()
    model, data = build_scene(seed=SEED)
    io = RobotIO(model)
    low, high = control_bounds(model, io)
    assess = Assessment(model, data)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, OBSERVER_SIZE[0])
    model.vis.global_.offheight = max(model.vis.global_.offheight, OBSERVER_SIZE[1])
    reset = client.reset()
    require_checkpoint(reset, 0)
    health = client.health()
    require_checkpoint(health, 0)
    dest.mkdir(parents=True, exist_ok=False)
    chunks, latencies, query_frames, states_in = [], [], [], []
    views = {key: [] for key in CAMERAS}
    states = [io.state(data)]
    actions, unclipped = [], []
    failure = None
    started = time.monotonic()
    try:
        with ExitStack() as resources:
            sensor = resources.enter_context(mujoco.Renderer(model, height=POLICY_SIZE[1], width=POLICY_SIZE[0]))
            outer = resources.enter_context(mujoco.Renderer(model, height=OBSERVER_SIZE[1], width=OBSERVER_SIZE[0]))
            movie = ExternalVideo(dest / "third_person.mp4", outer, observer_camera(model, data))
            resources.callback(movie.close)
            for frame in range(HORIZON):
                if frame % REPLAN == 0:
                    images = {}
                    for key in CAMERAS:
                        sensor.update_scene(data, camera=key)
                        images[key] = sensor.render().copy()
                    normalized = np.clip(2 * (states[-1] - low) / (high - low) - 1, -1, 1).astype(np.float32)
                    begin = time.monotonic()
                    chunk = client.infer(images, normalized)
                    latencies.append(time.monotonic() - begin)
                    query_frames.append(frame)
                    states_in.append(normalized)
                    chunks.append(chunk)
                    for key in CAMERAS:
                        views[key].append(images[key])
                raw = chunk[frame % REPLAN, :16].astype(np.float64)
                desired = low + (raw + 1) * .5 * (high - low)
                applied = np.clip(desired, low, high)
                movie.write(data, frame)
                data.ctrl[:] = io.controls(applied)
                advance_frame(model, data, frame)
                next_state = io.state(data)
                if not np.isfinite(next_state).all() or not np.isfinite(data.qpos).all():
                    raise FloatingPointError(f"Non-finite simulator state after frame {frame}")
                states.append(next_state)
                actions.append(applied)
                unclipped.append(desired)
                assess.observe(model, data, frame)
    except Exception as error:
        failure = error
    final_health = None
    audit_error = None
    try:
        final_health = client.health()
        expected_calls = HORIZON // REPLAN if failure is None else len(chunks)
        require_checkpoint(final_health, expected_calls)
        if len(chunks) != expected_calls or final_health["sha256"] != health["sha256"]:
            raise ValueError("Final policy checkpoint or accepted query count changed during the trial")
    except Exception as error:
        audit_error = repr(error)
        if failure is None:
            failure = error
    state_rows = np.asarray(states)
    applied = np.asarray(actions, dtype=np.float64).reshape(-1, 16)
    desired = np.asarray(unclipped, dtype=np.float64).reshape(-1, 16)
    np.savez_compressed(
        dest / "actions.npz", raw_normalized_chunks=np.asarray(chunks, dtype=np.float32).reshape(-1, 50, 32),
        query_frame=np.asarray(query_frames, dtype=np.int32), model_roundtrip_s=np.asarray(latencies),
        normalized_state_input=np.asarray(states_in, dtype=np.float32).reshape(-1, 16),
        desired_absolute=desired, applied_absolute=applied, actual_state=state_rows,
        controls_low=low, controls_high=high, cube_xyz=np.asarray(assess.xyz),
        right_tcp_xyz=np.asarray(assess.tcp), right_pad_contact_count=np.asarray(assess.right_contacts),
    )
    np.savez_compressed(dest / "policy_observations.npz", **{key: np.asarray(imgs) for key, imgs in views.items()})
    report = {
        "completed": failure is None and len(actions) == HORIZON,
        "stop_reason": "fixed_horizon" if failure is None else f"infrastructure_error: {failure!r}",
        "fps": FPS, "actions_executed": len(actions), "simulated_s": len(actions) / FPS,
        "expected_frames": HORIZON, "expected_queries": HORIZON // REPLAN, "model_queries": len(chunks),
        "scene_seed": SEED, "model_service": health, "model_service_reset": reset,
        "model_service_final": final_health, "model_audit_error": audit_error, "task": PROMPT,
        "replan_every_steps": REPLAN, "model_input_keys": [*CAMERAS, "state", "task"],
        "execution": "Send fresh RGB and measured joint/finger state every 10 steps. Execute the first 10 rows of each new 50-row chunk in order. Simulation time is paused during inference.",
        "adapter": "Linear physical-range scaling to [-1,1] for state. Interpret output columns 0..15 as absolute L1 position targets via the inverse; clip only at joint/actuator bounds. Other output columns are unused.",
        "axis_order": AXES, "joint_unit": "rad", "finger_unit": "m (single-finger opening)",
        "control_low": low.tolist(), "control_high": high.tolist(),
        "steps_with_any_clipped_target": int(np.any(applied != desired, axis=1).sum()),
        "clipped_targets_per_axis": (applied != desired).sum(axis=0).tolist(),
        "max_measured_displacement_per_axis": np.max(np.abs(state_rows - state_rows[0]), axis=0).tolist(),
        "policy_input_image_wh": list(POLICY_SIZE), "observer_image_wh": list(OBSERVER_SIZE),
        "third_person_video": "third_person.mp4", "simulation_frames_are_pre_action": True,
        "trace": "actions.npz", "policy_input_snapshots": "policy_observations.npz",
        "criteria": "Cube lifted at least 4 cm while on both right pads, then fully in tray, in contact with tray floor, clear of both hands, stable for at least 0.5 s (linear speed <0.004 m/s and angular speed <0.12 rad/s).",
        "metrics": assess.report(), "walltime_s": time.monotonic() - started,
    }
    (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if failure is not None:
        raise failure
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps({key: result[key] for key in ("completed", "stop_reason", "model_queries", "metrics")}, indent=2))
