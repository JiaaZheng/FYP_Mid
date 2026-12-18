"""Render one existing Pi0.5 trajectory from the external camera without running inference."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from expert import RobotIO, advance_frame
from observer import camera
from scene import build_scene
from zero_shot import ExternalVideo, OBSERVER_SIZE


def render(run, output, seed):
    if output.exists():
        raise FileExistsError(output)
    with np.load(run / "actions.npz", allow_pickle=False) as trace, ExitStack() as stack:
        actions = trace["applied_absolute"]
        states = trace["actual_state"]
        cube = trace["cube_xyz"]
        if states.shape != (len(actions) + 1, 16) or cube.shape != (len(actions) + 1, 3):
            raise ValueError("Expected one initial state and one post-action state per command")
        model, data = build_scene(seed=seed, initial_state=states[0])
        io = RobotIO(model)
        width, height = OBSERVER_SIZE
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        renderer = stack.enter_context(mujoco.Renderer(model, height=height, width=width))
        movie = ExternalVideo(output, renderer, camera(model, data))
        stack.callback(movie.close)
        for i, action in enumerate(actions):
            np.testing.assert_allclose(io.state(data), states[i], atol=1e-8, rtol=0)
            np.testing.assert_allclose(data.geom("cube").xpos, cube[i], atol=1e-8, rtol=0)
            movie.write(data, i)
            data.ctrl[:] = io.controls(action)
            advance_frame(model, data, i)
        np.testing.assert_allclose(io.state(data), states[-1], atol=1e-8, rtol=0)
        np.testing.assert_allclose(data.geom("cube").xpos, cube[-1], atol=1e-8, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()
    render(args.run, args.output, args.seed)
