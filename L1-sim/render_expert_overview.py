"""Render a front view of a single recorded expert episode and its first/last frames."""

import argparse
from bisect import bisect_right
from fractions import Fraction
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")

import av
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from expert import RobotIO, advance_frame
from replay_demo import load_episode
from scene import FPS, build_scene


WIDTH, HEIGHT = 960, 720


def front_camera():
    # Look directly toward the torso along -X; the sagittal plane bisects the image.
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (.23, 0., .50)
    cam.azimuth = 180.
    cam.elevation = -20.
    cam.distance = 1.27
    return cam


def title_frame(rgb, label, stage, seconds, fonts):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 65), fill="#111820")
    draw.text((18, 6), label, font=fonts[0], fill="#ffffff")
    draw.text((18, 38), f"MuJoCo  /  recorded expert actions  /  {stage.replace('_', ' ')}",
              font=fonts[1], fill="#cad4df")
    draw.text((WIDTH-18, 16), f"{seconds:.2f} s", font=fonts[0], fill="#ffffff", anchor="rt")
    return image


def render(directory):
    report = json.loads((directory / "verification.json").read_text())
    rows = load_episode(directory / "dataset", 0)
    phases = report["phases"]
    starts = [p["frame"] for p in phases]
    if (len(rows) != report["frames"] or report["fps"] != FPS or not starts or starts[0] != 0
            or starts != sorted(set(starts)) or starts[-1] >= len(rows)):
        raise ValueError("Episode length, frame rate, or phase boundaries are inconsistent")
    movie = directory / "third_person.mp4"
    comparison = directory / "front-first-last.jpg"
    for target in (movie, comparison):
        if target.exists():
            raise FileExistsError(target)
    m, d = build_scene(seed=report["seed"], initial_state=rows[0]["observation.state"])
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, WIDTH)
    m.vis.global_.offheight = max(m.vis.global_.offheight, HEIGHT)
    io = RobotIO(m)
    cam = front_camera()
    fonts = [ImageFont.load_default(size=v) for v in (24, 18)]
    pair = Image.new("RGB", (WIDTH*2, HEIGHT))

    with TemporaryDirectory(dir=directory) as temporary:
        work = Path(temporary)
        with mujoco.Renderer(m, height=HEIGHT, width=WIDTH) as renderer, av.open(
            str(work / movie.name), "w", options={"movflags": "+faststart"}
        ) as output:
            stream = output.add_stream("libx264", rate=FPS)
            stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
            stream.options = {"crf": "18", "preset": "fast", "threads": "2"}
            for frame, row in enumerate(rows):
                np.testing.assert_allclose(io.state(d), row["observation.state"],
                                           rtol=0, atol=2e-6, err_msg=f"Replay diverged at frame {frame}")
                stage = phases[bisect_right(starts, frame) - 1]["phase"]
                renderer.update_scene(d, camera=cam)
                rgb = renderer.render()
                image = title_frame(rgb, "L1  /  Front view", stage, d.time, fonts)
                vf = av.VideoFrame.from_image(image)
                vf.pts, vf.time_base = frame, Fraction(1, FPS)
                for packet in stream.encode(vf):
                    output.mux(packet)
                if frame in (0, len(rows)-1):
                    endpoint = "START" if frame == 0 else "END"
                    still = title_frame(rgb, endpoint, stage, d.time, fonts)
                    pair.paste(still, (0 if frame == 0 else WIDTH, 0))
                d.ctrl[:] = io.controls(row["action"])
                advance_frame(m, d, frame)
            for packet in stream.encode():
                output.mux(packet)

        with av.open(str(work / movie.name)) as check:
            count = sum(1 for _ in check.decode(video=0))
            if count != len(rows):
                raise ValueError(f"Decoded {count} frames for {len(rows)} recorded samples")
        pair.save(work / comparison.name, quality=92)
        (work / movie.name).rename(movie)
        (work / comparison.name).rename(comparison)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_directory", type=Path, help="Directory containing dataset/ and verification.json")
    args = parser.parse_args()
    print(f"Rendered and decoded {render(args.episode_directory)} verified frames.")
