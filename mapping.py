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

# hand_scale (wrist-to-middle-knuckle normalized image distance) is a depth
# proxy whose *absolute* value depends heavily on the individual's hand
# size and how far they naturally stand from the camera - and it isn't
# linear in real-world distance: it's approximately hand_scale ~= k /
# distance for some hand-size/camera-FOV constant k (basic pinhole-camera
# perspective - apparent size falls off with distance, not proportionally
# to it). Two earlier versions of this got tripped up by that:
#   1. a fixed absolute calibration pair (HAND_SCALE_NEAR/FAR), manually
#      live-recalibrated by standing at two very different distances from
#      the camera - captured a whole-body-position span, not the small
#      in-place hand motion BOX_X's range is meant to track (reverted).
#   2. a fixed *additive* delta either side of an auto-captured origin -
#      better (self-adjusted per user), but because hand_scale is
#      nonlinear in distance, a fixed raw-hand_scale delta corresponds to
#      a *different* real-world distance depending on how far the user
#      happened to be standing: the same delta is a couple inches up
#      close and multiple feet farther back, which read as inconsistent/
#      twitchy depending on distance (reverted).
#
# This version works in real distance throughout: DEPTH_RANGE_M meters of
# forward/back hand motion spans the whole of BOX_X, centered on wherever
# the user happened to be standing at engage time. That center point does
# need an assumed absolute reference distance to convert into hand_scale
# units (hand_scale has no inherent units of its own) - but it turns out
# not to need its own constant: converting DEPTH_RANGE_M into a real
# distance and then back down into hand_scale units algebraically cancels
# the assumed distance out entirely (it only ever appears as the ratio
# DEPTH_RANGE_M / assumed_distance - see hand_scale_to_forward()), so
# fixing that assumed distance at a nominal 1m and folding it directly
# into the formula is exactly equivalent to carrying it as a separate
# tunable, just without the redundant constant.
DEPTH_RANGE_M = 0.5  # real-world hand excursion, in meters, that spans BOX_X's full range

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

# -- robustness: MediaPipe drops a frame here and there (motion blur, a
# finger briefly occluding the palm, a flicker to "wrong hand" on a
# borderline handedness score) even while the user's hand never actually
# left the frame. Without tolerance for that, every such blip used to be
# indistinguishable from "the user pulled their hand away", instantly
# punting back to READY and forcing the full LOCK_IN_SECONDS re-lock. These
# two grace windows let App hold the arm in place through a *brief* gap
# before treating it as a real loss/rapid-move event - see
# App._update_control. Both are well under a human reaction time, so a
# genuine "hand pulled away" or "hand actually flung fast" still reads as
# such almost immediately; they only swallow the single-frame kind of
# blip.
TRACKING_LOSS_GRACE_SECONDS = 0.35   # hand missing/wrong-handed this long, straight through, before dropping to ready
RAPID_MOVE_CONFIRM_SECONDS = 0.15    # speed must stay over RAPID_MOVE_THRESHOLD this long, straight through, before it's treated as real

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
# Two earlier versions of this routed the sway through Cartesian IK
# (update_arm_target/move_to_ik) - first with independent periods per axis,
# then a phase-locked "hula ellipse." Both looked bad in practice (jittery,
# visibly getting stuck, real "IK 未收敛" convergence failures), because
# move_to_ik() can fail to converge for reasons not fully predictable from
# here, and every such failure either kinks the trajectory or freezes it
# outright (see git history for the blow-by-blow). This version sidesteps
# that class of problem entirely: it's pure joint-space, driven straight
# through RobotHandle.update_joint_targets() - the same direct-override,
# never-fails-to-converge mechanism the shake gesture already uses
# reliably - so move_to_ik() is never called during the dance at all.
# Simpler, and structurally can't produce an IK error because there's no
# IK step to fail.
ROCK_HOLD_SECONDS = 1.0        # gesture must be held continuously this long to trigger
DANCE_RETURN_DURATION = 1.0    # seconds; the move_to_ready() call before and after the dance
DANCE_PERIOD_SECONDS = 2.6     # one full sway cycle - slow and smooth, not frantic
DANCE_CYCLES = 3               # total dance length = DANCE_CYCLES * DANCE_PERIOD_SECONDS
ROCK_COOLDOWN_SECONDS = 2.0    # ignore the gesture for this long after a dance finishes

# joint1 (base yaw) swaying is the dance's main visible motion - the whole
# arm turning gently side to side, centered on wherever the ready pose's
# own IK solve actually put it (read back via RobotHandle.
# current_joint_target() - see App._advance_dance - rather than assumed to
# be 0, since that depends on the arm's mount geometry). joint1's real
# URDF limit is +-2.8 rad, so this amplitude is a small, comfortable
# fraction of it even before accounting for the ready-pose offset.
DANCE_JOINT1_AMPLITUDE_RAD = 0.25
# Wrist counter-sway, quarter-cycle out of phase with joint1 for a bit of
# flowing counter-motion rather than the whole arm swinging as one rigid
# block. joint6's real limit is +-3.14 rad.
DANCE_WRIST_AMPLITUDE_RAD = 0.15
# Gripper eases smoothly between these two (not the full GRIPPER_CLOSED/OPEN
# range, and not a snap) - a soft relaxed-hand motion, not clapping fingers.
DANCE_GRIPPER_LOW = 0.5
DANCE_GRIPPER_HIGH = 1.2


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


def hand_scale_to_forward(hand_scale: float, origin: float) -> float:
    """hand_scale is already-smoothed; origin is the hand_scale value
    auto-captured while the user held still in the lock zone to engage
    (see App._update_control) - their own natural "neutral" hand
    distance/size, which also implicitly encodes their real hand size and
    this camera's FOV (see the DEPTH_RANGE_M comment above for why that
    matters here: hand_scale ~= k / distance, not linear in distance).

    Solves that relationship for the hand_scale values that correspond to
    being DEPTH_RANGE_M/2 physically closer/farther than the (assumed ~1m,
    folded directly into the ratio below rather than carried as its own
    constant - see DEPTH_RANGE_M's comment) engage distance, then maps 1:1
    between those two hand_scale values onto BOX_X, same shape as the
    original fixed-endpoint version. Bigger/closer hand than at engage
    time -> more forward reach, unless INVERT_DEPTH."""
    half_ratio = min(DEPTH_RANGE_M / 2.0, 0.95)  # clamp: keeps the "closer" denominator well above zero even for a very large DEPTH_RANGE_M
    scale_near = origin / (1.0 - half_ratio)  # closer than engage distance -> bigger hand_scale -> BOX_X's far/max-reach end
    scale_far = origin / (1.0 + half_ratio)   # farther than engage distance -> smaller hand_scale -> BOX_X's near/min-reach end
    span = scale_near - scale_far
    t = (hand_scale - scale_far) / span if span else 0.0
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


def dance_targets(elapsed: float, joint1_center: float) -> tuple[float, float, float]:
    """The "rock on" gesture easter egg's scripted little dance, as a
    function of elapsed time within the dance - the caller
    (App._advance_dance) just calls this every frame and feeds the result
    straight to RobotHandle.update_joint_targets(), same mechanism the
    shake gesture already uses reliably. Deliberately pure joint-space,
    not Cartesian - see the DANCE_* constants' comment above for why.

    joint1 (the whole arm swaying side to side - the dance's main visible
    motion) and joint6 (a gentler wrist counter-sway, a quarter-cycle out
    of phase so it doesn't move as one rigid block with joint1) share one
    fundamental period for a single coherent motion rather than several
    independent wobbles beating against each other. The gripper eases
    smoothly (never snaps) between DANCE_GRIPPER_LOW/HIGH at half that
    frequency - one slow open-close per two sway cycles.

    Returns (joint1, joint6, gripper).
    """
    theta = 2.0 * math.pi * elapsed / DANCE_PERIOD_SECONDS

    joint1 = joint1_center + DANCE_JOINT1_AMPLITUDE_RAD * math.sin(theta)
    joint6 = DANCE_WRIST_AMPLITUDE_RAD * math.sin(theta + math.pi / 2.0)
    grip_t = 0.5 + 0.5 * math.sin(theta / 2.0)  # eases 0..1, half theta -> slow
    gripper = DANCE_GRIPPER_LOW + (DANCE_GRIPPER_HIGH - DANCE_GRIPPER_LOW) * grip_t
    return joint1, joint6, gripper


def hand_speed(prev_xy: tuple[float, float], curr_xy: tuple[float, float], dt: float) -> float:
    if dt <= 0:
        return 0.0
    dx = curr_xy[0] - prev_xy[0]
    dy = curr_xy[1] - prev_xy[1]
    return ((dx ** 2 + dy ** 2) ** 0.5) / dt
