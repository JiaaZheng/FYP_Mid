"""Fixed external view of L1 and the table, independent of policy observations."""

import mujoco


def camera(model, data):
    """Return a front-right overview for presentation or trajectory playback."""
    view = mujoco.MjvCamera()
    view.type = mujoco.mjtCamera.mjCAMERA_FREE
    view.fixedcamid = -1
    view.trackbodyid = -1
    view.lookat[:] = (.17, .03, .49)
    view.distance = 1.98
    view.azimuth = 145
    view.elevation = -24
    return view
