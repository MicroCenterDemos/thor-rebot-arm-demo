# reBot Arm — Hand Teleop (MVP)

Single-hand webcam teleop for the reBot Arm B601-RS on an NVIDIA Jetson
AGX Thor.

Looking for the plug-it-in-and-go version? See the illustrated guides in
[`docs/`](docs/) instead:
- [`docs/setup_guide.html`](docs/setup_guide.html) — full field manual, store-floor quick start **and** technician setup, in one doc.
- [`docs/visual_guide.html`](docs/visual_guide.html) — picture-only store-floor walkthrough, no terminal required.

This README is the technical reference: what the app does, and everything
needed to go from a bare Jetson AGX Thor to a running kiosk, with the
debug steps that have actually come up per stage.

---

## Setup, start to finish

Five stages, in order. Each one lists what can go wrong and how to tell.

### 1. Flash the Jetson AGX Thor

Skip this if the board already boots Ubuntu 24.04 (aarch64) — e.g. you're
recovering/updating a deployed machine, not bringing up a bare board.
AGX Thor has no eMMC/SD/default-USB boot, so the internal NVMe running
Ubuntu 24.04 is the only supported target.

Two supported paths:

- **Jetson ISO (no Ubuntu host needed).** Download the Jetson ISO for the
  current JetPack release from NVIDIA's JetPack downloads page, write it
  to a 16 GB+ USB drive with Balena Etcher (or equivalent), boot the Thor
  from it, accept the QSPI firmware update when prompted, target the
  onboard NVMe, then remove the USB drive and complete first-boot setup.
  Works from a Windows/macOS/Linux laptop — that machine never needs to
  run Ubuntu itself.
- **SDK Manager (host-assisted).** Needs a real Ubuntu 22.04/24.04 x86_64
  host with 20–25 GB free and a free NVIDIA Developer login. Install
  `sdkmanager` on the host, put the Thor in Force Recovery Mode, then
  flash through the GUI (or `l4t_initrd_flash.sh` from the command line
  for the same result without the GUI).

  ```bash
  # Entering Force Recovery Mode: board connected to power but OFF, USB-C
  # cable from host into port 5a (next to HDMI — NOT port 5b, power-only).
  # Hold Recovery, press+release Reset, release Recovery.
  lsusb -d 0955:                     # expect an "APX" device - confirms recovery mode

  # Command-line flash, once SDK Manager has downloaded the BSP to the host:
  cd ~/nvidia/nvidia_sdk/JetPack_7.0_Linux_JETSON_AGX_THOR_TARGETS/Linux_for_Tegra
  sudo ./tools/l4t_flash_prerequisites.sh
  sudo ./l4t_initrd_flash.sh jetson-agx-thor-devkit internal
  ```

**Debug:**
- **No `APX` device on `lsusb -d 0955:`.** By far the most common cause:
  the flash cable is in the wrong USB-C port. It must be port **5a** (next
  to the HDMI connector); port 5b is power-only and won't show the board
  in recovery. Also check: direct host USB port, no hub; board was fully
  powered off (not just idle) before the Recovery+Reset sequence; try a
  different USB-C cable (some are charge-only).
- **Flash starts, then fails** with a USB timeout or `could not retrieve
  board information`. Disable USB autosuspend on the host, power-cycle the
  Thor, re-enter Force Recovery from fully powered-off, re-confirm `APX`,
  and re-run. If the SDK Manager GUI keeps failing at the same step,
  `l4t_initrd_flash.sh` from the command line is more robust and gives
  clearer errors.
- **Verify after either path:**
  ```bash
  cat /etc/nv_tegra_release        # Jetson Linux / L4T version actually installed
  uname -a                         # confirm aarch64 kernel
  lsb_release -a                   # confirm Ubuntu 24.04 base
  df -h                            # confirm NVMe is the root filesystem
  systemctl is-active systemd-networkd   # needed later for CAN auto-naming, stage 3
  ```
  If a different JetPack release put a different base Ubuntu version on
  the board, the rest of this guide mostly still works — `install.sh`'s
  platform check only warns, it doesn't block — but the CAN auto-naming
  step specifically assumes `systemd-networkd` is active, so confirm that
  regardless.

Full official detail: [Jetson AGX Thor Developer Kit User Guide](https://docs.nvidia.com/jetson/agx-thor-devkit/user-guide/latest/index.html)
and [NVIDIA SDK Manager docs](https://docs.nvidia.com/sdk-manager/) — check
these for the current JetPack version, since flashing-UI details shift
between releases.

### 2. Wire up the arm and the Jetson

Hardware needed: reBot Arm B601-RS (RobStride/CAN motors — not the
DM/serial variant), the Thor host, a 48 V / 12.5 A MeanWell power supply
(XT30 2+2 output), a PEAK PCAN-USB-compatible adapter (USB vendor:product
`0c72:000c`, 3-way termination switch set to **120R**), and a USB webcam.
Full mechanical assembly: [reBot Arm B601-RS Quick Start (Seeed Studio Wiki)](https://wiki.seeedstudio.com/rebot_b601_rs_getting_started/).

```
Webcam ──USB──┐
              ├─▶ Jetson AGX Thor (app.py + handteleop env)
CAN-USB ──USB─┘        │
adapter                 │ CAN · 1,000,000 bps
(renamed can_arm)        ▼
                        Arm (6 joints + gripper)

48 V / 12.5 A supply ──XT30──▶ Arm   (power only — never routes through the Jetson)
```

1. **Power supply off** (rocker switch) before connecting anything.
2. **Connect the XT30 plug** between supply and arm base — keyed one way,
   don't force it.
3. **Plug the supply into the wall, then switch it on.** The arm stays
   still until the app enables it — that's expected.
4. **Plug in the webcam and the CAN-USB adapter** to the Jetson's USB
   ports, and HDMI to the monitor.

**Debug:**
- **Never hot-plug the XT30 connector** — always power off the supply
  first. Doing it live can damage a motor controller.
- **Voltage selector switch** on the supply must match mains (230 V for
  220 V mains, 115 V for 110 V) — check before first power-on of every
  new unit; it ships set for the destination store but verify anyway.
- **CAN adapter's 3-way switch** should be on **120R** (termination), not
  `0R` or `BOOT`. `BOOT` puts the adapter into its STM32 DFU bootloader
  instead of running as a CAN device — `lsusb` will show a generic
  `0483:df11 STM Device in DFU Mode` instead of `0c72:000c PEAK System
  PCAN-USB` if this happens.
- **Generic RobStride docs say 500,000 bps — that's wrong for this arm.**
  This arm's motors are configured for 1,000,000 bps. The wrong bitrate
  produces total silence with no error on either side, which looks
  exactly like a dead adapter or a hardware fault. See stage 4.

### 3. Install the software — `install.sh`

`install.sh`, in the repo root, is the whole software setup in one
idempotent script: conda + the `handteleop` environment, the vendored
`reBotArm_control_py` control library, the app code itself, the CAN
adapter's auto-naming (udev + systemd-networkd), and a one-click desktop
launcher. Safe to re-run any time — it only fills in what's missing.

```bash
# First time on a new machine, point at your code source:
export REBOT_HAND_TELEOP_SRC=git@github.com:your-org/rebot_hand_teleop.git
# or: export REBOT_HAND_TELEOP_SRC=/media/usb/rebot_hand_teleop

cd rebot_hand_teleop
./install.sh
```

| Variable | Default | Purpose |
|---|---|---|
| `REBOT_HAND_TELEOP_SRC` | — | Required on a fresh machine — a git URL or local path for this app's code (it has no public remote as of this writing). |
| `REBOT_HAND_TELEOP_DIR` | `~/rebot_hand_teleop` | Where the app ends up. |
| `REBOTARM_ROS2_DIR` | `~/rebotarm_ros2` | Where the vendored control-library checkout goes. |
| `MINIFORGE_DIR` | `~/miniforge3` | Where conda gets installed, if missing. |
| `SKIP_CAN_SETUP` | `0` | Set to `1` to skip the udev/systemd CAN steps (e.g. adapter not plugged in yet). |

There's deliberately no `.exe` — this is a Linux/Jetson (ARM64) box. The
desktop icon `install.sh` creates is this platform's equivalent of an
installer shortcut.

**Debug:**
- **`conda: command not found` after install** — the script installs
  Miniforge but doesn't touch shell rc files; run `conda init bash` (or
  your shell) yourself once if you want `conda activate` in new terminals.
  The generated launcher doesn't need this — it calls conda by full path.
- **Fails with no `REBOT_HAND_TELEOP_SRC` set** — expected on a brand new
  machine; this repo has no git remote configured, so there's no safe
  default to guess. Set it to a private remote or a local/USB path.
- **`robot_control.py` connects to the wrong user's home directory** —
  this used to be hardcoded to one machine's `/home/andy/...` and broke
  everywhere else. It now defaults to `~/rebotarm_ros2/...` for whoever
  runs it; override with `REBOTARM_CONTROL_PY_PATH` if you keep the
  checkout somewhere else entirely.
- **Platform warning (not Ubuntu/aarch64)** — doesn't block, just a
  heads-up; the CAN auto-naming step specifically needs
  `systemd-networkd`, so double check that's active on anything non-stock.
- **Updating a deployed machine later:**
  ```bash
  cd ~/rebot_hand_teleop
  git pull
  ./install.sh   # idempotent - only fills in what's missing/changed
  ```
  If you only changed app code (no new dependency), a plain `git pull` is
  enough — the desktop launcher always runs whatever's on disk, no
  rebuild step.

### 4. Verify CAN comms

After `install.sh` finishes (and after replugging the adapter, if the CAN
step ran for the first time), confirm all 7 motors (6 joints + gripper)
respond:

```bash
conda activate handteleop
motorbridge-cli scan --vendor robstride --transport socketcan \
  --channel can_arm --start-id 1 --end-id 8
# expect: scan done: 7 motor(s) found
```

**Debug — "0 motors found," worked through in order:**
1. **Adapter switch not on `120R`.** See stage 2 — `BOOT` means the
   adapter never becomes a CAN device at all; check `lsusb` for PEAK vs.
   STM32 DFU.
2. **Wrong interface.** Confirm `can_arm` is really the USB adapter, not
   the Thor's own onboard (unwired) controller:
   `ip -details link show can_arm` should show a USB `parentdev`, not
   `mttcan`. USB CAN interface names (`can0`, `can4`, etc.) are **not**
   stable across reboots/replugs when multiple CAN devices are present —
   this is exactly why the udev rule pins the real adapter to the fixed
   name `can_arm` regardless of enumeration order.
3. **Bitrate.** Should read 1,000,000 bps — confirm with
   `ip -details link show can_arm`. 500,000 bps (the generic RobStride
   default) produces clean-looking silence: `UP`, `ERROR-ACTIVE`, zero
   bus errors, but zero motors found and zero traffic even on a raw
   `cansend`/`candump` test — easy to mistake for hardware failure.

Full diagnostic sequence, starting from scratch:
```bash
lsusb                                            # adapter present? which mode?
ip -details link show type can                   # onboard vs USB adapter, bitrate, error state
motorbridge-cli scan --vendor robstride --transport socketcan --channel can_arm --start-id 1 --end-id 8
cansend can_arm 123#DEADBEEF                     # raw send, isolates driver/hw from app bug
candump can_arm                                  # should at least see your own cansend above
```

The complete writeup — including a real case history of all three causes
above happening back-to-back on the same machine — is in
[`CAN_SETUP.md`](CAN_SETUP.md). Read that before assuming hardware
failure.

### 5. Run the app, and a first-run checklist

```bash
conda activate handteleop
python app.py                # default camera index 0
python app.py --camera 1     # if your webcam isn't /dev/video0
```

(Or just use the desktop icon / `./run_hand_teleop.sh`, which also does a
best-effort check that `onnxruntime` and the depth model are present — see
[Monocular depth assist](#monocular-depth-assist).)

Before trusting a freshly set-up machine near people or product:
- Press **ENABLE**, confirm the arm reaches ready pose cleanly — no
  grinding or stalling.
- Engage tracking (hold a hand in the on-screen circle for 3s) and drive
  through the full range slowly, watching for anything fighting a joint
  limit.
- Calibrate the gripper's open/closed range by hand first — see
  `reBotArm_control_py/example/7_arm_ik_control.py`'s `g <pos>` command —
  before trusting the app's default range near real objects.
- Every `BOX_*` workspace range and the rapid-motion threshold in
  `mapping.py` are **unverified placeholders** — tighten via the on-screen
  box editor/settings panel (or `mapping.py` directly) for this specific
  install.
- If an axis moves opposite to what you expect, flip the matching
  `INVERT_*` flag live in the settings panel rather than fighting the
  math.
- **Save a preset** (floppy-disk icon) once tuned, so the next
  DISABLE/ENABLE cycle — or a future `install.sh` re-run — doesn't lose it.

**Debug:**
- **`clear_error failed: control ack timeout` + a wall of `socketcan
  write failed: No buffer space available (os error 105)`.** Looks
  alarming, but it's almost always stage 4's "wrong/unwired interface"
  problem surfacing through the app instead of a raw CAN test — confirm
  `channel:` in `third_party/reBotArm_control_py/config/rebotarm_rs.yaml`
  is `can_arm`, and re-run stage 4's scan.
- **Joints 3/4 won't re-enable after an E-STOP.** The most heavily
  gravity-loaded joints have been observed to ignore a normal ENABLE
  after an E-STOP — a latched firmware fault signature.
  `RobotHandle.enable()` calls `clear_errors()` before every enable
  attempt specifically to recover this without a power cycle. If it
  still happens, that's a different fault worth escalating, not expected
  behavior.

---

## Control scheme

The hand maps 1:1 onto an adjustable **workspace box** (drag its edges via
the cube icon, upper right — see `box_editor.py`). Box axes are this app's
own convention: `BOX_X` = forward reach, `BOX_Y` = height, `BOX_Z` = lateral.

- Hand X (mirrored) → lateral position within `BOX_Z`
- Hand Y → height within `BOX_Y`; the bottom of the range also tilts the
  end effector forward, proportional to how close to the bottom - like
  reaching down for something on a table
- Hand depth → forward reach within `BOX_X` (closer hand = more reach). Depth
  is hand size in frame, continuously corrected by a monocular depth model —
  see [Monocular depth assist](#monocular-depth-assist). Self-calibrates on
  every engage; nothing to set.
- Hand rotation (in-plane wrist twist) → **joint6** (wrist roll; not part
  of the box). Bounded to ±0.8 rad (~46°) with a small deadband, and only
  trusted while your palm faces the camera — see
  [Keep your palm to the camera](#keep-your-palm-to-the-camera)
- Thumb–index pinch → **gripper** open/close

joint1 (base yaw) is *not* commanded directly: with lateral a real
Cartesian target, whole-arm IK finds whatever joint1 angle points the arm
there.

**Free wrist (joints 4 and 5).** Position is the hard goal; tool orientation
is only a soft preference. The servo's IK (`robot_control._solve_soft_ik`)
solves joints 1–5 as a *prioritized* problem: end-effector position first,
exactly, then the preferred orientation (`WRIST_ORIENT_WEIGHTS` in
`mapping.py` — roll about forward, pitch about lateral, yaw about vertical)
using only the freedom position leaves over. So orientation can never cost
reach, and joint5 is no longer slaved to joint1 (that slaving, plus the old
full-pose IK pinning the tool orientation, is what kept joints 4/5 stiff and
made them hug their limits at the edges of the workspace). joint6 (wrist
roll) is still driven directly by the hand's twist. `FREE_WRIST = False`
restores the old behaviour. Note the *hardware* limits for joints 4 and 5 are
±1.57 rad (URDF), so that is the most they can ever travel. Measured in
simulation against the old IK, at the extremes of the box editor's absolute
limits: 137/140 vs 131/140 test poses reachable, and joint4 peaks at −1.02
instead of being pinned at its −1.57 stop. Inside the default box the two
solutions coincide (the old orientation demand was already satisfiable there),
so don't expect the arm to look different near the middle.

### Keep your palm to the camera

Hand size, pinch and especially the in-plane twist angle are only reliable
while the palm faces the camera; turned edge-on, the twist estimate goes
wild (it used to send the wrist spinning). So the app measures **palm
facing** each frame — `|cos|` of the angle between the palm's normal (from
MediaPipe's metric 3D landmarks) and the camera axis: 1.0 flat to the camera,
~0.87 at 30° off, ~0.7 at 45°, ~0.5 at 60°, 0 edge-on — plus which side of
the hand the camera sees (it flips when the hand turns over, whatever the
handedness label says, so no left/right-hand assumptions). Thresholds are in
`mapping.py` (`PALM_FACING_*`):

- **Engage:** the 3-second hold only counts while facing ≥ 0.80 (the circle
  says "palm to camera - hold here"). The visible side at that moment is
  remembered as the palm side for the session.
- **Twist fade:** joint6 follows your wrist twist at full strength above 0.85
  facing and fades smoothly to neutral by 0.62. No cliff.
- **Palm away:** below 0.50 (or with the hand turned over) the arm freezes in
  place ("turn palm to camera, holding…"), resumes above 0.65 (hysteresis, so
  it can't chatter), and after `PALM_AWAY_GRACE_SECONDS` (1.5 s) drops to
  ready like a lost hand. The live value shows in the HUD as `palm: 0.93`.

### Arm posture and wrist calm

The B601-RS is built folded: at q=0 the upper arm (joint2→joint3) lies *back*
behind the shoulder and the forearm lies on top of it pointing forward;
raising q2 lifts the upper arm toward vertical (π/2) and past it, i.e. leaning
forward; raising q3 unfolds the forearm upward. The working posture should be
the folded one — "first bar laying back, second linkage on top of it." The IK
(`robot_control._solve_soft_ik`) is shaped to match, entirely in the position
task's null space so it never costs reach:

- **Joint cost** (`SERVO_JOINT_COST`): wrist joints 4/5 are expensive to
  move, shoulder/elbow cheap. A plain min-norm IK treats all joints equally and
  swung the light wrist through big angles while the base barely moved — in
  simulation the wrist did ~64% of the shoulder/elbow/wrist motion.
- **Posture pull** (`SERVO_POSTURE_GAIN`): leans toward the ready posture
  (upper arm back, forearm over it), keeps the wrist near neutral, and points
  joint1 at the target's bearing (so base yaw and wrist yaw can't wind against
  each other).
- **Full joint travel.** Joints 1–5 use the URDF limits (less a small margin,
  `SERVO_JOINT_BOUNDS`), so the arm has all the movement it needs to copy your
  hand across the workspace cube. Beyond the hardware limits there is exactly
  one motion rule:
- **Wrist-forward rule** (`ENFORCE_WRIST_FORWARD`): joint5's *position in space*
  never goes behind joint2's, measured along the arm's heading so it holds at
  any base angle. It is a high-priority constraint inside the IK (aims for
  `WRIST_BEHIND_SHOULDER_MARGIN`, 3 cm; never crosses
  `WRIST_BEHIND_SHOULDER_HARD`, 1.5 cm) plus a guard on the command that slides
  the arm back along the boundary. It applies only to live hand tracking — the
  move-to-ready / shutdown trajectories and the easter-egg moves are exempt.
- **Self-collision veto** (`SELF_COLLISION_VETO`): the rule alone doesn't stop
  every collision (the shoulder housing can still meet the wrist link when the
  hand asks for something very close to the base), so the IK also checks the
  URDF's own collision meshes (hpp-fcl) and refuses any solution — and any
  commanded pose — that would intersect the arm with itself; that target is
  treated as out of reach. Also `WORKSPACE_MIN_RADIUS` (0.20 m) pushes targets
  near the base axis outward.
- **Never stuck.** If the IK has been failing for a quarter second
  (`IK_RESEED_AFTER_TICKS`) it walks the target back toward the ready pose and
  re-solves from there, instead of holding at a point it can't leave.
- **Per-joint smoothing** (`JOINT_SMOOTH_TIMES`, `JOINT_MAX_SPEEDS`): each
  joint follows the IK with its own critically damped follower — wrist joints
  slower and softer than the base — and that velocity is the feed-forward.

Verified in simulation by driving the real servo logic with a hand wandering
over a box for 4 simulated minutes and checking **every commanded pose** against
the URDF collision meshes:

| box | self-colliding poses | longest hold |
|---|---|---|
| default box | 0 / 6000 | 0 s |
| 0.20 m cube (fwd 0.25–0.45, height 0.12–0.32, lateral ±0.10) | 0 / 6000 | 1.3 s |
| the over-large saved preset (fwd 0.10–0.51, height −0.03–0.40, lateral ±0.33) | 0 / 6000 | 2.5 s |

(Before the collision veto and the retreat-when-stuck logic, that same preset
box gave 3–4% colliding poses and an arm that could stay stuck for minutes.)

**Your workspace box still matters.** A box that asks for places the arm can't
reach without folding into itself — very close to the base, very low and far, or
very wide — isn't followed there: the arm holds at the edge of what it can do
(a second or two at worst) and then carries on, rather than intersecting itself.
Expect the motion to be roughest at those edges (the arm may re-configure when
it leaves them). For clean 1:1 hand-to-arm copying, keep the box inside roughly
**0.25–0.45 m forward, ±0.10–0.20 m lateral, 0.12–0.40 m high**; the default box
is comfortably inside it. The box editor's absolute forward limit is 0.20–0.50 m
for the same reason.

### Motion pipeline (why it's smooth)

```
camera thread ──► newest frame + capture timestamp          (camera.py)
main thread   ──► MediaPipe landmarks ──► One-Euro filter ──► goal (30 Hz)
                                                                │
servo thread (100 Hz, robot_control.py) ◄───────────────────────┘
   critically damped Cartesian follower  →  warm-started IK  →  per-joint rate limit
   →  MIT position + velocity feed-forward  →  vendor control loop
```

- **Hand tracking** (`hand_tracking.py`): geometry in pixel space (so hand size
  and wrist angle aren't skewed by the 16:9 frame), palm = centroid of 5
  points, hand size = mean of 4 wrist→knuckle lengths, handedness-label
  flicker on a stationary hand is ignored.
- **Filtering** (`mapping.OneEuroFilter`): steady when the hand is still,
  low-lag when it moves; runs on real capture timestamps. Depth is filtered
  in log space.
- **Servo** (`robot_control.RobotHandle`): the camera thread only sets a goal;
  smoothing, IK and CAN sends happen in their own thread at a fixed 100 Hz. IK
  is warm-started from its own previous solution with a small iteration
  budget (the vendor's `solve_ik` has no early exit and cost ~25 ms per call
  here). A target IK can't reach is held at the last reachable point rather
  than jumping.

### Monocular depth assist

A [Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small)
model (int8 ONNX, ~27 MB, `onnxruntime`) starts loading in a background
thread the moment the app opens, and runs at ~6 Hz on CPU without slowing
tracking. Hand size alone is a noisy depth cue — it also changes with finger
curl and wrist tilt — so the depth map is used as a slow *correction* to it
(`App._update_depth_bias`): hand size supplies the fast, smooth motion, and
the depth map continuously trims its drift. The model only gives *relative*
inverse depth (unknown scale/offset per frame), so what's used is the palm's
pop-out above the scene in units of the scene's own depth spread, compared
against its value when you engaged. In a synthetic test, a hand-size cue
deliberately biased by 25% came out at 0.7% error after fusion.

- **DEPTH box** (top right, left of the floppy-disk icon): toggles a colorized
  depth map (near = warm, far = cool, with a legend) over the video, with a
  white ring where the hand's depth is sampled. The overlay is for looking;
  depth assist runs either way.
- **Depth Assist** switch in the settings panel turns the correction itself on
  or off live (off = hand size only).
- Needs a clear view of the scene behind your hand. If the model or
  `onnxruntime` is missing, or there's no usable depth sample at engage time,
  the app says so on-screen (HUD / DEPTH box) and carries on with hand size
  alone — it never blocks tracking.
- Optional GPU: if the installed `onnxruntime` exposes the CUDA provider it's
  used automatically; the default pip wheel is CPU-only.
- Tuning (`mapping.py`): `DEPTH_BIAS_GAIN` (trust in depth), `DEPTH_MAX_BIAS`,
  `DEPTH_BG_RATIO`, `DEPTH_INPUT_WIDTH` (bigger = slower/sharper),
  `DEPTH_THREADS`, `DEPTH_OVERLAY_ALPHA`.
- Fetch the model ahead of time with `python depth_estimation.py --download`
  (`install.sh` does; the launcher and the app also retry).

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
selector, invert toggles (lateral/height/depth/joint6), a **Depth Assist**
on/off switch, and a gripper-open slider (an "Invert Joint 5" toggle appears
too only in legacy `FREE_WRIST = False` mode). **Box editor**: click the cube icon (left of the gear)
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

## Before you trust it near people or objects

- Every `BOX_*` range and the gripper open/close radians are **unverified**
  placeholders - tighten via
  the box editor / settings panel (or `mapping.py` directly) before
  trusting this near people or objects. Calibrate the gripper by hand first
  with `reBotArm_control_py/example/7_arm_ik_control.py`'s `g <pos>` command.
- If an axis moves opposite to what you expect, flip the matching
  `INVERT_*` flag - live, via the settings panel, for lateral/height/depth/
  joint6 - rather than fighting the math.
- ENABLE drives the arm through joint-zero on its way to the ready pose
  (vendor library behavior) — make sure the arm starts near home and clear
  of obstacles.
- The servo's safety limits live in `mapping.py`: `SERVO_MAX_SPEED_M_S`
  (end-effector speed cap), `JOINT_MAX_SPEED` (per-joint cap after IK, which
  also stops an IK branch jump from becoming a lurch), and the hold-at-last-
  reachable-point behaviour for unreachable targets. These replace the old
  per-camera-frame `MAX_STEP_M` clamp, which existed so a run of failed IK
  solves followed by a success couldn't hand the controller a big sudden
  jump — the same protection, now dt-based. Loosen in small steps.
- `USE_VELOCITY_FEEDFORWARD` sends the arm's intended velocity along with
  each position setpoint (so the motor's damping term doesn't fight the
  motion). It's untested on every unit — if an arm buzzes or chatters, set it
  `False`.
- `rapid_move` safety, grace windows, and the engage gate are unchanged.

## Layout

| File | Purpose |
|---|---|
| `app.py` | OpenCV GUI: camera feed, wireframe overlay, buttons, engage gate, depth fusion + overlay, main loop |
| `camera.py` | background camera reader: always yields the newest frame + its capture timestamp |
| `hand_tracking.py` | MediaPipe Tasks HandLandmarker wrapper (pixel-space geometry, palm centroid, handedness-flicker guard) + skeleton drawing |
| `depth_estimation.py` | background monocular depth (Depth Anything V2 Small, ONNX): model download/load, inference thread, hand pop-out sampling, colorized map |
| `mapping.py` | hand → box-relative Cartesian/joint targets, One-Euro filter, and every tunable (filter, servo, free-wrist, depth) |
| `robot_control.py` | wraps Seeed's `reBotArm_control_py`: enable/disable/e-stop/zero/clear-faults, plus the 100 Hz servo thread (smoothing → free-wrist IK → rate limits → MIT setpoints) behind `update_arm_target()` |
| `settings_panel.py` | gear-icon overlay: hand selector, invert toggles, gripper slider |
| `box_editor.py` | cube-icon overlay: draggable isometric workspace-box editor |
| `depth_panel.py` | DEPTH-box icon: on/off state for the depth-map overlay |
| `presets.py` | floppy-icon overlay: named save/load slots for box bounds + inversions, persisted to `presets.json` |
| `ui_layout.py` | shared caution-border/safe-margin constants so app.py + the three panel overlays agree on how much edge space the border eats up |
| `display_utils.py` | `xrandr`-based screen resolution detection, used to size the camera capture request |
| `install.sh` | one-shot machine setup — see Setup, stage 3 |
| `CAN_SETUP.md` | CAN bus startup checklist + troubleshooting (read this before `app.py` if motors don't respond) |
| `diagnostics/diagnose_joint4.py` | isolated single-joint torque test |
| `docs/setup_guide.html` | illustrated field manual — store-floor quick start *and* full technician setup |
| `docs/visual_guide.html` | picture-only store-floor walkthrough |
| `models/hand_landmarker.task` | MediaPipe hand landmark model bundle |
| `models/depth_anything_v2_small_int8.onnx` | depth model — **not committed** (gitignored); downloaded by `install.sh` / the launcher / first run |
| `run_hand_teleop.sh` | launcher (generated by `install.sh`): best-effort `onnxruntime` + depth-model check, then starts the app |

Uses the `handteleop` conda env (Python 3.12, conda-forge Pinocchio —
kept separate from the ROS2-coupled `rebot` env to avoid a numpy/pinocchio
ABI conflict). Robot control goes through Seeed's vendored
`reBotArm_control_py` library (imported by path from
`~/rebotarm_ros2/third_party/reBotArm_control_py`, not pip-installed, since
its own dependency pin caps Python `<3.12`), which already has kinematics
tuned for this exact arm.
