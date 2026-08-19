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

**Easter eggs:** hold either gesture for about a second while the arm is
enabled and the arm returns to ready, plays a scripted sequence, and returns
to ready again. Both work from either READY or TRACKING, and drop the engage
gate afterward (hand has to go back in the lock zone to resume tracking),
same as any other return-to-ready.
- 🖕 Middle finger (other fingers curled) → shakes its wrist side to side
  like shaking its head "no." See `App._update_gesture_egg`/`_advance_shake`
  in `app.py` and `rude_gesture` in `hand_tracking.py`.
- 🤘 "Rock on" (thumb + pinky extended, others curled) → a little dance: the
  whole arm swaying side to side (joint1) plus a gentler wrist counter-sway
  (joint6) and a soft hand ease, all direct joint moves phase-locked to one
  slow cycle - deliberately not routed through Cartesian IK, after two
  earlier IK-based versions turned out jittery/unreliable in practice. See
  `App._update_rock_egg`/`_advance_dance` in `app.py`,
  `mapping.dance_targets()`, and `rock_gesture` in `hand_tracking.py`.

## Run

The CAN interface has to be up and pointed at the right adapter *before*
`app.py`. As of 2026-08-19 this is automatic on this machine: udev pins
the PCAN-USB adapter to the fixed name `can_arm` and systemd-networkd
brings it up at the correct bitrate on every boot/replug, so you can
normally just run:

```bash
conda activate handteleop
python app.py                # default camera index 0
python app.py --camera 1     # if your webcam isn't /dev/video0
```

If the automatic setup isn't installed on a given machine, or you see
`clear_error failed: control ack timeout` and a wall of `socketcan write
failed` errors, the interface isn't up/pointed correctly. See
**[CAN_SETUP.md](CAN_SETUP.md)** for the full automatic-setup
install/verify steps and manual fallback checklist; short version of the
manual fallback:

```bash
ip -details link show type can          # find the real adapter (parentbus usb, not mttcan)
sudo ip link set can0 up type can bitrate 1000000   # substitute the real name
conda activate handteleop
motorbridge-cli scan --vendor robstride --transport socketcan --channel can0 --start-id 1 --end-id 8
# expect: scan done: 7 motor(s) found - if not, see CAN_SETUP.md before going further
```

**ENABLE** clears any latched motor faults, connects, energizes, and moves
to the ready pose (raised + ~2" forward of joint-zero). **DISABLE** homes +
releases. **E-STOP** (button or spacebar) cuts torque immediately, no
homing. **ZERO** re-calibrates every joint's zero reference to wherever
it's *physically* sitting right now — only press it once you've manually
verified the arm is at its true mechanical home; disabled while the arm is
enabled. Closing the window or pressing `q` disables the arm before exiting.
Press `f` to toggle fullscreen. The window can also be dragged/resized
manually; either way, every button/icon/panel/font redraws at the window's
actual current size (tracked every frame via `cv2.getWindowImageRect`), so
nothing blurs or stretches - a letterbox margin (if the camera's aspect
ratio doesn't exactly match the window's) gets the same caution-tape
pattern as the border instead of a bare gap.

**Settings panel**: click the gear icon (upper right) for a right/left hand
selector, invert toggles (lateral/height/depth/joint5/joint6), and a
gripper-open slider. **Box editor**: click the cube icon (left of the gear)
to see the workspace box and drag any of its 6 faces to resize that bound,
with the live value **in inches** shown next to each handle - "Fwd/Height/
Lateral Max/Min: N.Nin" (internally still meters everywhere else -
`mapping.py`, the robot API, etc. - this is just a display convenience).
Both mutate `mapping.py` values live and reset to its defaults on the next
run - **unless saved as a preset** (below). Only one of settings/box-editor/
presets is ever open at a time - opening one closes whichever else was open.

**Presets**: click the floppy-disk icon (left of the cube icon) for up to 3
named slots capturing the current box bounds + all invert flags + the
gripper-open value. Click a slot's name to type a new one (Enter to
confirm, Esc to cancel), **Save** to capture the current live settings into
that slot, **Load** to apply a slot's saved settings back. Unlike the
settings/box panels' live edits, presets *are* persisted - to `presets.json`
next to this file (gitignored) - so they survive between runs.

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
| `presets.py` | floppy-icon overlay: named save/load slots for box bounds + inversions, persisted to `presets.json` |
| `ui_layout.py` | shared caution-border/safe-margin constants so app.py + the three panel overlays agree on how much edge space the border eats up |
| `display_utils.py` | `xrandr`-based screen resolution detection, used to size the camera capture request |
| `CAN_SETUP.md` | CAN bus startup checklist + troubleshooting (read this before `app.py` if motors don't respond) |
| `diagnostics/diagnose_joint4.py` | isolated single-joint torque test |
| `models/hand_landmarker.task` | MediaPipe hand landmark model bundle |

Uses the `handteleop` conda env (Python 3.12, conda-forge Pinocchio —
kept separate from the ROS2-coupled `rebot` env to avoid a numpy/pinocchio
ABI conflict). Robot control goes through Seeed's vendored
`reBotArm_control_py` library (imported by path from
`~/rebotarm_ros2/third_party/reBotArm_control_py`, not pip-installed, since
its own dependency pin caps Python `<3.12`), which already has kinematics
tuned for this exact arm.
