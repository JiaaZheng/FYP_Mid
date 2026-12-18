"""Record and verify one simulated L1 pick-and-place episode (LeRobot 0.4.4)."""

import argparse
from contextlib import ExitStack
from fractions import Fraction
from itertools import zip_longest
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MUJOCO_GL", "egl")

import av
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyarrow.parquet as pq


CAMERAS = ("head", "left_wrist", "right_wrist")
FPS = 30
WIDTH, HEIGHT = 480, 360
TASK = "Pick up the cube with the right gripper and place it in the tray."
REPO_ID = "local/l1_pick_place"
JOINTS = [
    f"{side}_{axis}"
    for side in ("left", "right")
    for axis in (*[f"j{i}" for i in range(1, 8)], "finger_m")
]


def video_key(camera):
    return f"observation.images.{camera}"


def record_episode(root, seed):
    from expert import rollout

    features = {
        name: {"dtype": "float32", "shape": (16,), "names": JOINTS}
        for name in ("observation.state", "action")
    }
    for camera in CAMERAS:
        features[video_key(camera)] = {
            "dtype": "video", "shape": (HEIGHT, WIDTH, 3),
            "names": ["height", "width", "channels"],
        }
    dataset = LeRobotDataset.create(
        repo_id=REPO_ID, root=root, fps=FPS, robot_type="vlai_l1_sim",
        features=features, vcodec="h264", encoder_threads=2, streaming_encoding=True,
    )
    states, actions, sim_times = [], [], []
    phase_starts = []
    renderer = None
    try:
        def add_frame(model, data, state, action, phase):
            nonlocal renderer
            if renderer is None:
                renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
            state = np.array(state, dtype=np.float32, copy=True)
            action = np.array(action, dtype=np.float32, copy=True)
            for vector in (state, action):
                if vector.shape != (16,) or not np.isfinite(vector).all():
                    raise ValueError("Expected sixteen finite arm and gripper positions")
            sim_time = float(data.time)
            if sim_times:
                drift = abs(sim_time - sim_times[0] - len(sim_times) / FPS)
                if drift > model.opt.timestep + 1e-7:
                    raise ValueError(f"Frame clock drifted {drift:.6f} s at {len(sim_times)}")
            if not phase_starts or phase_starts[-1]["phase"] != phase:
                phase_starts.append({"frame": len(states), "phase": phase})
            frame = {"observation.state": state, "action": action, "task": TASK}
            for camera in CAMERAS:
                renderer.update_scene(data, camera=camera)
                frame[video_key(camera)] = renderer.render().copy()
            dataset.add_frame(frame)
            states.append(state)
            actions.append(action)
            sim_times.append(sim_time)

        outcome = rollout(seed=seed, on_frame=add_frame)
        if not outcome["success"] or not states:
            raise RuntimeError(f"Simulation did not complete pick and place: {outcome}")
        dataset.save_episode()
    finally:
        if renderer is not None:
            renderer.close()
        dataset.finalize()
    return outcome, states, actions, sim_times, phase_starts


def make_preview(paths, dest, n_frames):
    # Decode every training video. The display labels live only in the preview.
    font = ImageFont.load_default()
    label_height = 28
    labels = ("HEAD", "LEFT WRIST", "RIGHT WRIST")
    with ExitStack() as stack:
        sources = [stack.enter_context(av.open(str(path))) for path in paths]
        output = stack.enter_context(av.open(str(dest), "w", options={"movflags": "+faststart"}))
        stream = output.add_stream("libx264", rate=FPS)
        stream.width, stream.height = WIDTH * 3, HEIGHT + label_height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast", "threads": "2"}
        strip = Image.new("RGB", (stream.width, stream.height), "#20242b")
        draw = ImageDraw.Draw(strip)
        for view, label in enumerate(labels):
            draw.text((view * WIDTH + 10, 7), label, font=font, fill="white")
        frame_count = 0
        for index, frames in enumerate(zip_longest(*(src.decode(video=0) for src in sources))):
            for view, frame in enumerate(frames):
                if frame is None or (frame.width, frame.height) != (WIDTH, HEIGHT):
                    raise ValueError(f"Missing or incorrectly sized {CAMERAS[view]} frame {index}")
                if frame.pts is None or frame.pts * frame.time_base != Fraction(index, FPS):
                    raise ValueError(f"Unexpected {CAMERAS[view]} timestamp at frame {index}")
                strip.paste(frame.to_image(), (view * WIDTH, label_height))
            composite = av.VideoFrame.from_image(strip)
            composite.pts, composite.time_base = index, Fraction(1, FPS)
            for packet in stream.encode(composite):
                output.mux(packet)
            frame_count += 1
        for packet in stream.encode():
            output.mux(packet)
        if frame_count != n_frames:
            raise ValueError(f"Decoded {frame_count} triplets for {n_frames} trajectories")


def verify_and_report(directory, result, seed):
    outcome, states, actions, sim_times, phases = result
    root = directory / "dataset"
    dataset = LeRobotDataset(REPO_ID, root=root)
    n_frames = len(states)
    if (len(dataset), dataset.num_episodes, dataset.fps) != (n_frames, 1, FPS):
        raise ValueError("LeRobot metadata disagrees with simulation frame count or frequency")
    if set(dataset.meta.video_keys) != {video_key(camera) for camera in CAMERAS}:
        raise ValueError("Unexpected camera feature keys")
    info = json.loads((root / "meta" / "info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError("Expected LeRobotDataset v3.0")
    table = pq.read_table(root / "data")
    np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.arange(n_frames))
    np.testing.assert_allclose(table["timestamp"].to_numpy(), np.arange(n_frames) / FPS, atol=1e-6)
    for key, expected in (("observation.state", states), ("action", actions)):
        np.testing.assert_array_equal(table[key].to_pylist(), expected)

    samples = sorted({0, n_frames // 2, n_frames - 1})
    for index in samples:
        row = dataset[index]
        if row["task"] != TASK:
            raise ValueError("Task text failed LeRobot readback")
        for camera in CAMERAS:
            image = row[video_key(camera)].numpy()
            if image.shape != (3, HEIGHT, WIDTH) or not np.isfinite(image).all() or image.std() < 0.01:
                raise ValueError(f"{camera} failed RGB readback at frame {index}")
    paths = [Path("dataset") / dataset.meta.get_video_file_path(0, video_key(camera))
             for camera in CAMERAS]
    make_preview([directory / path for path in paths], directory / "three_views.mp4", n_frames)
    report = {
        "seed": seed, "task": TASK, "rollout": outcome, "phases": phases,
        "format": info["codebase_version"], "fps": FPS, "frames": n_frames,
        "duration_s": n_frames / FPS, "camera_size_wh": [WIDTH, HEIGHT],
        "videos": dict(zip(CAMERAS, map(str, paths))), "preview": "three_views.mp4",
        "official_reader_frames_checked": samples, "video_triplets_checked": n_frames,
        "state_and_action_rows_checked": n_frames,
        "max_frame_clock_error_s": float(np.max(np.abs(np.asarray(sim_times) - sim_times[0]
                                                         - np.arange(n_frames) / FPS))),
        "units": {"joints": "radian", "finger": "metre (single finger)"},
    }
    (directory / "verification.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New per-run directory")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        parser.error(f"Output already exists: {dest}")
    with tempfile.TemporaryDirectory(prefix=".l1-recording-", dir=dest.parent) as staging:
        pending = Path(staging) / "run"
        pending.mkdir()
        result = record_episode(pending / "dataset", args.seed)
        verify_and_report(pending, result, args.seed)
        pending.rename(dest)
    print(dest / "verification.json")


if __name__ == "__main__":
    main()
