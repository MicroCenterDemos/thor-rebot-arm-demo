"""Hand-landmark -> robot Cartesian/joint mapping.

Current scheme: a workspace "box" (BOX_X/BOX_Y/BOX_Z, editable live via the
box-editor overlay - see box_editor.py) bounds where the end effector can
go, and the hand maps onto it 1:1 on every axis:

  - hand X (image horiz., mirrored)  -> BOX_Z (lateral)
  - hand Y (image vertical)          -> BOX_Y (height); the bottom of the
        range also tilts the end effector forward, proportional to how
        close to the bottom it is - like reaching down for something on a
        table. Top of the range = no tilt.
  - hand scale (size in frame, depth proxy) -> BOX_X (forward reach):
        bigger/closer hand = more forward reach
  - hand rotation (in-plane wrist twist) -> joint6 (wrist roll) - not part
        of the box; the wrist doesn't have its own Cartesian axis here
  - thumb-index pinch distance -> gripper open/close

BOX_X/Y/Z's axis *labels* are this app's own convention, not the URDF's:
BOX_X = forward/depth, BOX_Y = height, BOX_Z = lateral. robot_control.py's
update_arm_target() is the one place that maps these onto the arm's actual
(x, y, z) = (forward, lateral, height) Cartesian frame - see its docstring.

joint1 (base yaw) is no longer commanded directly: with X and Z now real
Cartesian targets, whole-arm IK naturally solves whatever joint1 angle
points the arm at the requested (X, Z), which is simpler and more correct
than us computing it ourselves. joint5 is still slaved to keep the end
effector planar (joint1_to_joint5()), just fed the *solved* joint1 value
(read back after the IK call) instead of a hand-derived one.

The camera frame is flipped horizontally before it ever reaches this module
(see app.py), so "mirrored"/"rotation" are already in mirror-view terms by
the time palm_xy_norm/rotation_rad arrive here.

Every range/limit below is a placeholder - conservative, but unverified for
your specific arm/table setup. Flip the INVERT_* flags if an axis moves the
wrong way; most of them have already needed it once.
"""
from __future__ import annotations

import math

# -- workspace box: overwritten by init_box_defaults() once the arm's real
# ready pose is known (see app.py); these are just import-time fallbacks.
BOX_X_RANGE = (0.25, 0.40)  # meters, forward reach
BOX_Y_RANGE = (0.17, 0.37)  # meters, height
BOX_Z_RANGE = (-0.15, 0.15)  # meters, lateral

# Absolute bounds the box editor will not let any face cross, regardless of
# how it's dragged - a coarse backstop against defining an obviously-broken
# workspace, not a substitute for verifying reachability by testing. (Real
# reachability at the low end also still depends on the arm's own joint
# limits/self-collision, which nothing here checks - test cautiously.)
BOX_X_ABS_LIMIT = (0.10, 0.55)
# The arm is mounted on a 5" platform, so Z=0 (its own base/URDF origin) is
# 5" = 0.127m above the actual floor - negative height here is expected and
# needed to let the box reach the floor, not a sign of a bug.
BOX_Y_ABS_LIMIT = (-0.127, 0.55)  # -5in (floor) to +21.7in
BOX_Z_ABS_LIMIT = (-0.35, 0.35)
BOX_MIN_SPAN = 0.02  # meters; a face can't be dragged past its opposite face

INVERT_LATERAL = True  # mirrors the person's arm movement (was INVERT_JOINT1)
INVERT_HEIGHT = False
INVERT_TILT = False
INVERT_DEPTH = False

MAX_TILT_PITCH = 0.9  # radians (~52deg), max forward tilt at the bottom of BOX_Y

# hand_scale (wrist-to-middle-knuckle normalized image distance) calibration
# for the depth/forward-reach proxy - very much a "test and adjust" pair,
# depends on your camera and how close you naturally hold your hand.
HAND_SCALE_NEAR = 0.22  # hand_scale value that maps to BOX_X's far end (max reach)
HAND_SCALE_FAR = 0.09   # hand_scale value that maps to BOX_X's near end (min reach)

# joint6's real URDF limit is ±pi (full wrist-roll range); this is a
# tighter, comfortable-wrist-twist range mapped onto it.
ROTATION_RANGE = (-1.4, 1.4)  # radians (~-80deg to +80deg) -> joint6 target
INVERT_ROTATION = True

# joint5's real limit (+-1.57 rad) is enforced as a defensive clamp in
# joint1_to_joint5() regardless of how far the *solved* joint1 swings.
JOINT5_LIMIT = (-1.57, 1.57)
# Does joint5 need the same sign as the solved joint1, or the opposite, to
# actually cancel its yaw and keep the end effector planar?
INVERT_JOINT5 = True

# TODO calibrate: run example/7_arm_ik_control.py's `g <pos>` command by hand
# to find your gripper's real closed/open radian values before trusting this.
GRIPPER_CLOSED = 0.0
GRIPPER_OPEN = 1.8  # widened from 1.2; adjustable live via the settings panel
GRIPPER_OPEN_MIN = 0.5  # settings-panel slider bounds
GRIPPER_OPEN_MAX = 3.0

SMOOTHING_ALPHA = 0.5  # EMA factor; lower = smoother but laggier, higher = snappier

# -- engage gate: hold right hand in the center zone this long to unlock ----
LOCK_ZONE_CENTER = (0.5, 0.5)   # normalized image coords
LOCK_ZONE_RADIUS = 0.12         # normalized; palm must stay within this circle
LOCK_IN_SECONDS = 3.0

# -- safety: hand moving faster than this (normalized units/sec) while
# tracking drops the arm back to the ready pose and re-arms the lock gate --
RAPID_MOVE_THRESHOLD = 1.4

# -- ready pose: offset from the arm's q=0 end-effector position ------------
READY_FORWARD_OFFSET = 0.0508  # ~2 inches, meters
READY_RAISE_OFFSET = 0.0508    # ~2 inches, meters

# -- easter egg: sustained "middle finger" gesture -> scripted "no-no" -------
# rebuke (return to ready, shake joint6/wrist-roll side to side, return to
# ready again). See App._update_gesture_egg/_advance_shake in app.py.
GESTURE_HOLD_SECONDS = 1.0     # gesture must be held continuously this long to trigger
SHAKE_RETURN_DURATION = 1.0    # seconds; the move_to_ready() call before and after the shake
SHAKE_AMPLITUDE_RAD = 0.3      # joint6 swing either side of 0 - kept inside
                                # RobotHandle.MAX_ROT_STEP_RAD's per-frame slew
                                # clamp at SHAKE_PERIOD_SECONDS below so the
                                # clamp doesn't fight/reshape the sine itself
SHAKE_PERIOD_SECONDS = 1.0     # seconds per full left-right-left cycle
SHAKE_CYCLES = 3
SHAKE_COOLDOWN_SECONDS = 2.0   # ignore the gesture for this long after a shake finishes

# -- easter egg: "rock on" gesture (thumb + pinky extended, others curled)
# -> a scripted little dance, then back to ready. See
# App._update_rock_egg/_advance_dance in app.py and dance_targets() below.
#
# Everything below is phase-locked to ONE slow cycle (DANCE_PERIOD_SECONDS)
# instead of each axis running its own independent period. An earlier
# version used differing periods per axis (sway/bob/nod each drifting in
# and out of phase) plus a hard gripper open/close square-wave "clap" -
# in practice that read as jittery/spastic, not smooth, for two compounding
# reasons: (1) independent-period axes trace a Lissajous path, which keeps
# changing direction unevenly rather than flowing through one continuous
# shape, and (2) the amplitude/period pairs were tuned right at the edge of
# RobotHandle's MAX_STEP_M/MAX_ROT_STEP_RAD per-frame clamps, so at anything
# below an assumed-ideal frame rate the clamp itself kept kinking the
# trajectory rather than just gently trimming its peaks.
#
# The fix: lateral and forward move on the SAME period, 90 degrees out of
# phase (sin/cos), which traces a smooth ellipse - genuine circular hip
# motion, like a real hula sway, with no direction-change corners. Height/
# pitch/wrist all derive from that same fundamental (see dance_targets()),
# so the whole dance reads as one coordinated movement instead of several
# uncoordinated wobbles. DANCE_PERIOD_SECONDS/the *_FRAC amplitudes below
# were checked (see the commit that introduced this comment) to stay under
# RobotHandle's per-frame step clamps down to a conservative ~10fps against
# the default box, not just an assumed-ideal 25fps - re-check with a lower
# period or bigger amplitudes.
ROCK_HOLD_SECONDS = 1.0        # gesture must be held continuously this long to trigger
DANCE_RETURN_DURATION = 1.0    # seconds; the move_to_ready() call before and after the dance
DANCE_PERIOD_SECONDS = 3.2     # one full hip-sway cycle - slow and smooth, not frantic
DANCE_CYCLES = 2               # total dance length = DANCE_CYCLES * DANCE_PERIOD_SECONDS
ROCK_COOLDOWN_SECONDS = 2.0    # ignore the gesture for this long after a dance finishes

# Cartesian sway amplitudes are fractions of the *current* workspace box's
# half-span on each axis, so a resized box scales the dance with it rather
# than risking an amplitude tuned for one box being unreachable - or
# barely-there - on a differently sized one. Kept modest (not pushed toward
# the box edges the way normal tracking sometimes reaches) since every
# Cartesian/pitch target here goes through the same move_to_ik() normal
# tracking uses, which can fail to converge ("IK 未收敛") in marginal
# territory - see dance_targets()'s docstring for why pitch in particular
# stays at a constant 0 rather than moving at all.
DANCE_LATERAL_FRAC = 0.25  # lateral (BOX_Z) - the dominant hip-sway axis
DANCE_FORWARD_FRAC = 0.10  # forward/back (BOX_X) - secondary axis of the hip ellipse, kept small
DANCE_BOB_FRAC = 0.10      # height (BOX_Y) - gentle float, twice per hip cycle (see dance_targets())

DANCE_WRIST_AMPLITUDE_RAD = 0.15   # gentle wrist sway, phase-offset from the hips for an organic feel
# Gripper eases smoothly between these two (not the full GRIPPER_CLOSED/OPEN
# range, and not a snap) - a soft relaxed-hand motion, not clapping fingers.
DANCE_GRIPPER_LOW = 0.5
DANCE_GRIPPER_HIGH = 1.2

# Consecutive dance frames update_arm_target() is allowed to fail to
# converge before App._advance_dance gives up and cuts the dance short
# (straight to the closing move_to_ready()) instead of visibly sitting
# stuck fighting an unreachable target - see _advance_dance's docstring.
DANCE_MAX_IK_FAIL_STREAK = 8


def init_box_defaults(ready_pose: tuple[float, float, float]) -> None:
    """Center the workspace box on the arm's real ready pose. Called once
    from app.py after the arm's kinematics are known (mapping.py can't
    compute this itself - it has no hardware/URDF access)."""
    global BOX_X_RANGE, BOX_Y_RANGE, BOX_Z_RANGE
    rx, ry, rz = ready_pose
    BOX_X_RANGE = (rx - 0.08, rx + 0.08)
    BOX_Y_RANGE = (rz - 0.10, rz + 0.10)
    BOX_Z_RANGE = (ry - 0.15, ry + 0.15)


class EmaSmoother:
    """Exponential-moving-average filter over an arbitrary-length tuple."""

    def __init__(self, alpha: float = SMOOTHING_ALPHA):
        self.alpha = alpha
        self._state: tuple[float, ...] | None = None

    def update(self, *values: float) -> tuple[float, ...]:
        if self._state is None:
            self._state = tuple(values)
        else:
            a = self.alpha
            self._state = tuple(a * v + (1 - a) * s for v, s in zip(values, self._state))
        return self._state

    def reset(self) -> None:
        self._state = None


def _lerp(t: float, lo: float, hi: float) -> float:
    return lo + t * (hi - lo)


def hand_to_lateral(x_norm: float) -> float:
    """x_norm is already-smoothed. Maps 1:1 across BOX_Z (left edge ->
    BOX_Z_RANGE[0], right edge -> BOX_Z_RANGE[1])."""
    t = (1.0 - x_norm) if INVERT_LATERAL else x_norm
    return _lerp(t, *BOX_Z_RANGE)


def hand_to_height_and_tilt(y_norm: float) -> tuple[float, float]:
    """y_norm is already-smoothed. Maps 1:1 across BOX_Y (top of frame ->
    BOX_Y_RANGE[1], bottom -> BOX_Y_RANGE[0]). Tilt is 0 at the top of the
    range and ramps to MAX_TILT_PITCH at the bottom - "reach down for
    something on a table" - regardless of how the box has been resized."""
    # image y_norm=0 is the TOP of frame, so t=1 (highest) there by default.
    t = y_norm if INVERT_HEIGHT else (1.0 - y_norm)  # 1 = top = highest
    height = _lerp(t, *BOX_Y_RANGE)
    pitch = MAX_TILT_PITCH * (1.0 - t)  # 0 at top, MAX_TILT_PITCH at bottom
    if INVERT_TILT:
        pitch = -pitch
    return height, pitch


def hand_scale_to_forward(hand_scale: float) -> float:
    """hand_scale is already-smoothed. Maps 1:1 across BOX_X between the
    HAND_SCALE_NEAR/FAR calibration points (bigger/closer hand -> more
    forward reach, unless INVERT_DEPTH)."""
    span = HAND_SCALE_NEAR - HAND_SCALE_FAR
    t = (hand_scale - HAND_SCALE_FAR) / span if span else 0.0
    t = max(0.0, min(1.0, t))
    if INVERT_DEPTH:
        t = 1.0 - t
    return _lerp(t, *BOX_X_RANGE)


def joint1_to_joint5(joint1_val: float) -> float:
    """Given the joint1 angle the Cartesian IK solve actually landed on
    (read back after the fact - see robot_control.update_arm_target()),
    returns joint5's target, clamped to joint5's own real limit, so the end
    effector's orientation stays planar as the base swings. INVERT_JOINT5
    picks which sign relationship actually cancels the yaw for this arm."""
    v = joint1_val if INVERT_JOINT5 else -joint1_val
    return float(max(JOINT5_LIMIT[0], min(JOINT5_LIMIT[1], v)))


def hand_to_joint6(rotation_rad: float) -> float:
    """rotation_rad is already-smoothed in-plane wrist-twist angle."""
    r = -rotation_rad if INVERT_ROTATION else rotation_rad
    return float(max(ROTATION_RANGE[0], min(ROTATION_RANGE[1], r)))


def hand_to_gripper(pinch_norm: float) -> float:
    return _lerp(pinch_norm, GRIPPER_CLOSED, GRIPPER_OPEN)


def in_lock_zone(x_norm: float, y_norm: float) -> bool:
    cx, cy = LOCK_ZONE_CENTER
    return ((x_norm - cx) ** 2 + (y_norm - cy) ** 2) ** 0.5 <= LOCK_ZONE_RADIUS


def _box_center_and_half_span(rng: tuple[float, float]) -> tuple[float, float]:
    lo, hi = rng
    return (lo + hi) / 2.0, (hi - lo) / 2.0


def dance_targets(elapsed: float) -> tuple[float, float, float, float, float, float]:
    """The "rock on" gesture easter egg's scripted little dance, as a
    function of elapsed time within the dance - the caller
    (App._advance_dance) just calls this every frame and feeds the result
    straight to RobotHandle.update_arm_target(), same as a normal
    hand-tracked frame would.

    Everything is phase-locked to one fundamental angle theta (one full
    turn per DANCE_PERIOD_SECONDS) instead of each axis running its own
    independent period - see the DANCE_* constants' comment for why an
    earlier per-axis-period version read as jittery rather than smooth:
      - lateral/forward move on sin(theta)/cos(theta) - the same period,
        90 degrees apart - which traces a smooth ellipse (real circular
        hip motion) rather than a Lissajous path that keeps changing
        direction unevenly.
      - height moves at 2*theta (twice per hip cycle - a gentle float/
        bounce, like a hula dancer's knees), quarter-cycle offset from the
        hip ellipse so the "float" peaks roughly as the hips pass center
        rather than syncing awkwardly with the sway extremes.
      - the wrist eases at theta with its own phase offset, and the
        gripper eases smoothly (not a snap) between DANCE_GRIPPER_LOW/HIGH
        at half theta (one slow open-close per two hip cycles).

    pitch stays a constant 0 (the ready pose's own orientation) rather
    than moving at all - an earlier version swung it in lockstep with the
    height float (both peaking together), which is the *opposite* of how
    normal hand-tracked control ever correlates them (hand_to_height_and_
    tilt only ever increases tilt as height *decreases* - "reaching down
    for something on a table"). That "high + tilted forward" combination
    is a pose IK is never exercised against during normal tracking, and
    it produced real "IK 未收敛" (did-not-converge) failures live - not
    just theoretical risk. Every other value here (forward/lateral/height)
    still goes through the same move_to_ik() normal tracking uses, so
    amplitudes are kept modest for the same convergence-reliability
    reason; see DANCE_MAX_IK_FAIL_STREAK for the fallback if a target
    still fails to converge despite that.

    Returns (forward_x, lateral_y, height_z, pitch, joint6, gripper).
    """
    theta = 2.0 * math.pi * elapsed / DANCE_PERIOD_SECONDS

    cf, hf = _box_center_and_half_span(BOX_X_RANGE)
    cl, hl = _box_center_and_half_span(BOX_Z_RANGE)
    ch, hh = _box_center_and_half_span(BOX_Y_RANGE)

    lateral = cl + DANCE_LATERAL_FRAC * hl * math.sin(theta)
    forward = cf + DANCE_FORWARD_FRAC * hf * math.cos(theta)
    height = ch + DANCE_BOB_FRAC * hh * math.sin(2.0 * theta + math.pi / 2.0)
    pitch = 0.0
    joint6 = DANCE_WRIST_AMPLITUDE_RAD * math.sin(theta + math.pi / 4.0)
    grip_t = 0.5 + 0.5 * math.sin(theta / 2.0)  # eases 0..1, half theta -> slow
    gripper = DANCE_GRIPPER_LOW + (DANCE_GRIPPER_HIGH - DANCE_GRIPPER_LOW) * grip_t
    return forward, lateral, height, pitch, joint6, gripper


def hand_speed(prev_xy: tuple[float, float], curr_xy: tuple[float, float], dt: float) -> float:
    if dt <= 0:
        return 0.0
    dx = curr_xy[0] - prev_xy[0]
    dy = curr_xy[1] - prev_xy[1]
    return ((dx ** 2 + dy ** 2) ** 0.5) / dt
