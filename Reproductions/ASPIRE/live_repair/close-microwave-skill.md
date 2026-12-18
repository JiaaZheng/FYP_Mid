# Close the Microwave

**Trigger:** The microwave door is open and should be closed.

**Workspace frame:** Use the robot’s base frame; coordinates are in metres. Preserve the current end-effector orientation and keep the gripper open.

**Approximate contact geometry:** Begin at lateral position \(s = 0.39\). Approach above \((s, 0.02, 0.254)\), then descend to door-contact height \((s, 0.02, 0.104)\).

**Motion primitive:** Push along a curved horizontal sweep at height \(0.104\), following these approximate offsets from \(s\):

| Forward offset | Lateral coordinate |
|---:|---:|
| +0.02 | 0.06 |
| +0.05 | 0.10 |
| +0.08 | 0.15 |
| +0.11 | 0.20 |
| +0.14 | 0.26 |
| +0.16 | 0.32 |
| +0.17 | 0.38 |
| +0.16 | 0.44 |
| +0.14 | 0.49 |

Use successive pose motions with approximately 0.02 m tolerance and a 200-step limit per target.

**Retry conditions:** If a motion fails or raises an error, stop that sweep. If closure remains incomplete, retry from the elevated approach with \(s = 0.43\), then \(0.47\), then \(0.51\). Verify that the door is fully closed before declaring success; report incomplete closure if all attempts fail.
