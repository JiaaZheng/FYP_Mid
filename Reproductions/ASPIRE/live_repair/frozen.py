state = get_robot_state()
orientation = state.end_effector_poses["primary"].quaternion_wxyz
frame = state.base_frame
open_gripper()
result = []

for x in (0.39, 0.43, 0.47, 0.51):
    targets = [(x, 0.02, 0.254), (x, 0.02, 0.104)]
    targets += [(x + dx, y, 0.104) for dx, y in [
        (0.02, 0.06), (0.05, 0.10), (0.08, 0.15),
        (0.11, 0.20), (0.14, 0.26), (0.16, 0.32),
        (0.17, 0.38), (0.16, 0.44), (0.14, 0.49)
    ]]
    for position in targets:
        try:
            motion = move_to_pose(
                Pose(position, orientation, frame),
                tolerance=0.02, max_steps=200
            )
            result.append({"target": position, "ok": motion.ok, "error": None})
            if not motion.ok:
                break
        except Exception as error:
            result.append({"target": position, "ok": False, "error": str(error)})
            break
