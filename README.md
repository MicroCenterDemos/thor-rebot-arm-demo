# reBot Arm — Hand Teleop (MVP)

Single-hand webcam teleop for the reBot Arm B601-RS on Jetson Thor.

- Palm Y (image) → robot Y (left/right)
- Palm X (image, mirrored) → robot Z (up/down)
- Robot X (forward reach) → fixed
- Thumb–index pinch → gripper open/close

## Run

```bash
conda activate handteleop
python app.py                # default camera index 0
python app.py --camera 1     # if your webcam isn't /dev/video0
```

Click **ENABLE** to connect, energize, and move to the ready pose (raised +
~2" forward of joint-zero), **DISABLE** to home + release, **E-STOP** (or
spacebar) to cut torque immediately. **ZERO** re-calibrates every joint's
zero reference to wherever it's *physically* sitting right now — only press
it when you've manually verified the arm is at its true mechanical home; it
does not run automatically as part of ENABLE, and is disabled (grayed out)
while the arm is enabled. Closing the window or pressing `q` disables the
arm before exiting.

**Engage gate**: after ENABLE, the arm sits at the ready pose showing a
green guide circle. Hold your **right hand** in it for 3 continuous seconds
to unlock hand-tracking control. Losing the hand, or moving it too fast,
drops back to the ready pose and re-arms the gate.

## Before you trust it on real hardware

- `mapping.py`: `ROBOT_Y_RANGE`, `ROBOT_Z_RANGE`, `ROBOT_X_FIXED`, and
  `GRIPPER_CLOSED`/`GRIPPER_OPEN` are placeholders — tighten them for your
  actual safe workspace and calibrate the gripper range by hand first with
  `reBotArm_control_py/example/7_arm_ik_control.py`'s `g <pos>` command.
- If an axis moves opposite to what you expect, flip `INVERT_Y_AXIS` /
  `INVERT_Z_AXIS` in `mapping.py` rather than fighting the math.
- ENABLE drives the arm through joint-zero on its way to the ready pose
  (vendor library behavior) — make sure the arm starts near home and clear
  of obstacles.
- `robot_control.py`'s `RobotHandle.MAX_STEP_M` (6mm/call default) clamps
  every Cartesian update to a small step from the last one requested, so a
  stretch of failed IK solves followed by a success can't hand the MIT loop
  a big sudden jump to chase. Learned this one the hard way — see git
  history / conversation log if you want the full story before changing it.

## Layout

| File | Purpose |
|---|---|
| `app.py` | OpenCV GUI: camera feed, wireframe overlay, buttons, main loop |
| `hand_tracking.py` | MediaPipe Tasks HandLandmarker wrapper + skeleton drawing |
| `mapping.py` | hand landmarks → (x, y, z, gripper) target + EMA smoothing |
| `robot_control.py` | wraps Seeed's `reBotArm_control_py` (enable/disable/e-stop/IK) |
| `models/hand_landmarker.task` | MediaPipe hand landmark model bundle |

Uses the `handteleop` conda env (Python 3.12, conda-forge Pinocchio —
kept separate from the ROS2-coupled `rebot` env to avoid a numpy/pinocchio
ABI conflict). Robot control goes through Seeed's vendored
`reBotArm_control_py` library (imported by path from
`~/rebotarm_ros2/third_party/reBotArm_control_py`, not pip-installed, since
its own dependency pin caps Python `<3.12`), which already has kinematics
tuned for this exact arm — no separate `pin-pink` IK is needed.
