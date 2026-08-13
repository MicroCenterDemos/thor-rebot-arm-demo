# reBot Arm — Hand Teleop (MVP)

Single-hand webcam teleop for the reBot Arm B601-RS on Jetson Thor.

The hand maps 1:1 onto an adjustable **workspace box** (drag its edges via
the cube icon, upper right — see `box_editor.py`). Box axes are this app's
own convention: `BOX_X` = forward reach, `BOX_Y` = height, `BOX_Z` = lateral.

- Hand X (mirrored) → lateral position within `BOX_Z`
- Hand Y → height within `BOX_Y`; the bottom of the range also tilts the
  end effector forward, proportional to how close to the bottom - like
  reaching down for something on a table
- Hand size in frame (depth proxy) → forward reach within `BOX_X` (bigger/
  closer hand = more reach; calibrate `HAND_SCALE_NEAR`/`FAR` in `mapping.py`)
- Hand rotation (in-plane wrist twist) → **joint6** (wrist roll; not part
  of the box)
- Thumb–index pinch → **gripper** open/close

joint1 (base yaw) is *not* commanded directly anymore: with lateral now a
real Cartesian target, whole-arm IK naturally finds whatever joint1 angle
points the arm there. joint5 is still slaved to keep the end effector
planar, just fed whatever joint1 the IK solve actually landed on (read
back after the fact) instead of a hand-derived value - see
`robot_control.update_arm_target()`'s docstring for the full reasoning.

## Run

```bash
conda activate handteleop
python app.py                # default camera index 0
python app.py --camera 1     # if your webcam isn't /dev/video0
```

**ENABLE** clears any latched motor faults, connects, energizes, and moves
to the ready pose (raised + ~2" forward of joint-zero). **DISABLE** homes +
releases. **E-STOP** (button or spacebar) cuts torque immediately, no
homing. **ZERO** re-calibrates every joint's zero reference to wherever
it's *physically* sitting right now — only press it once you've manually
verified the arm is at its true mechanical home; disabled while the arm is
enabled. Closing the window or pressing `q` disables the arm before exiting.

**Settings panel**: click the gear icon (upper right) for a right/left hand
selector, invert toggles (lateral/height/depth/joint5/joint6), and a
gripper-open slider. **Box editor**: click the cube icon (left of the gear)
to see the workspace box and drag any of its 6 faces to resize that bound,
with the live value **in inches** shown next to each handle (internally
still meters everywhere else - `mapping.py`, the robot API, etc. - this is
just a display convenience). Both mutate `mapping.py` values live; neither
is persisted across restarts.

The arm sits on a 5" platform, so height (`BOX_Y`) is allowed to go
negative down to -5in (`BOX_Y_ABS_LIMIT` in `mapping.py`) to reach the
floor - drag the bottom face down via the box editor to actually use that
range; the default box doesn't start there. Real reachability that low
still depends on the arm's own joint limits/self-collision, which isn't
checked - go slowly the first time you drag it that far.

**Engage gate**: after ENABLE, the arm sits at the ready pose showing a
green guide circle. Hold the selected hand in it for 3 continuous seconds
to unlock hand-tracking control. Losing the hand, or moving it too fast,
drops back to the ready pose and re-arms the gate.

## Known issue / mitigation: joints not re-enabling after E-STOP

Joints 3/4 (the most heavily gravity-loaded, per the vendor's own gravity-
compensation code) have been observed to not respond to a normal ENABLE
after an E-STOP, previously requiring an unplug/replug to recover — the
signature of a latched firmware fault that a plain enable doesn't clear.
`RobotHandle.enable()` now calls `clear_errors()` (the SDK's
`Motor.clear_error()`, one per joint) before every enable attempt, which
should recover this without a power cycle or app restart. If it still
happens, that's worth flagging - it'd mean the fault is a different kind
than this addresses.

## Before you trust it near people or objects

- Every `BOX_*` range, `HAND_SCALE_NEAR`/`FAR` calibration point, and the
  gripper open/close radians are **unverified** placeholders - tighten via
  the box editor / settings panel (or `mapping.py` directly) before
  trusting this near people or objects. Calibrate the gripper by hand first
  with `reBotArm_control_py/example/7_arm_ik_control.py`'s `g <pos>` command.
- If an axis moves opposite to what you expect, flip the matching
  `INVERT_*` flag - live, via the settings panel, for lateral/height/depth/
  joint5/joint6 - rather than fighting the math.
- ENABLE drives the arm through joint-zero on its way to the ready pose
  (vendor library behavior) — make sure the arm starts near home and clear
  of obstacles.
- `robot_control.py`'s `RobotHandle.MAX_STEP_M` / `MAX_ROT_STEP_RAD` clamp
  every update (Cartesian and per-joint alike) to a small step from the
  last one requested, so a stretch of failed IK solves followed by a
  success can't hand the MIT loop a big sudden jump to chase. Learned this
  one the hard way — see git history / conversation log before loosening
  it further.

## Layout

| File | Purpose |
|---|---|
| `app.py` | OpenCV GUI: camera feed, wireframe overlay, buttons, engage gate, main loop |
| `hand_tracking.py` | MediaPipe Tasks HandLandmarker wrapper + skeleton drawing |
| `mapping.py` | hand landmarks → box-relative Cartesian/joint targets + EMA smoothing |
| `robot_control.py` | wraps Seeed's `reBotArm_control_py`: enable/disable/e-stop/zero/clear-faults, and the combined Cartesian-IK + joint5/6-override `update_arm_target()` |
| `settings_panel.py` | gear-icon overlay: hand selector, invert toggles, gripper slider |
| `box_editor.py` | cube-icon overlay: draggable isometric workspace-box editor |
| `diagnostics/diagnose_joint4.py` | isolated single-joint torque test |
| `models/hand_landmarker.task` | MediaPipe hand landmark model bundle |

Uses the `handteleop` conda env (Python 3.12, conda-forge Pinocchio —
kept separate from the ROS2-coupled `rebot` env to avoid a numpy/pinocchio
ABI conflict). Robot control goes through Seeed's vendored
`reBotArm_control_py` library (imported by path from
`~/rebotarm_ros2/third_party/reBotArm_control_py`, not pip-installed, since
its own dependency pin caps Python `<3.12`), which already has kinematics
tuned for this exact arm.
