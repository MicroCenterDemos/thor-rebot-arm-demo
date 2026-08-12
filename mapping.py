"""Hand-landmark -> robot Cartesian target mapping.

Per the requested scheme (single hand, position-only, gripper via pinch):
  - hand Y (image vertical)          -> robot Y  (left / right)
  - hand X (image horiz., mirrored)  -> robot Z  (up / down)
  - robot X (forward reach)          -> held fixed
  - thumb-index pinch distance       -> gripper open/close

The camera frame is flipped horizontally before it ever reaches this module
(see app.py), so "mirrored" is already baked in by the time palm_xy_norm
arrives here - this file only does the linear remap + smoothing.

All the *_RANGE / *_FIXED constants below are placeholders taken from the
vendor library's own example targets (see reBotArm_control_py/example/7_*.py)
-- sane order-of-magnitude, but NOT verified safe for your specific arm/table
setup. Tighten them before running near people or obstacles, and flip the
INVERT_* flags if an axis moves the wrong way.
"""
from __future__ import annotations

from dataclasses import dataclass

ROBOT_X_FIXED = 0.28          # meters, forward reach (kept constant for now)
ROBOT_Y_RANGE = (-0.15, 0.15)  # meters, left/right
ROBOT_Z_RANGE = (0.12, 0.32)   # meters, up/down
INVERT_Y_AXIS = False
INVERT_Z_AXIS = False

# Working backwards from the gripper: position (x/y/z) tracking is disabled
# for now while joint6 rotation gets dialed in on its own. When locked, x/y/z
# hold at the ready pose and only rotation (-> roll -> joint6) + gripper move.
POSITION_LOCKED = True

# joint6's real URDF limit is ±pi (full wrist-roll range, confirmed via
# Pinocchio - see get_joint_limits()); this is a tighter, comfortable-wrist-
# twist range mapped onto it, well inside the mechanical limit.
ROTATION_RANGE = (-1.4, 1.4)  # radians (~-80deg to +80deg) -> joint6 target
INVERT_ROTATION = True

# joint1 (base yaw) - this is "the x direction": screen-center = 0
# ("zero'd"), hand left/right of center sweeps it. Real URDF limit is
# +-2.8 rad; this is a comfortable sub-range. joint5 is driven to the exact
# inverse of joint1 (see joint1_to_joint5()) to keep the end effector's
# orientation planar as the base swings - its own real limit (+-1.57 rad)
# is enforced as a defensive clamp in case JOINT1_RANGE ever gets widened
# past what joint5 can follow.
JOINT1_RANGE = (-1.0, 1.0)  # radians (~-57deg to +57deg) -> joint1 target
INVERT_JOINT1 = True  # mirrors the person's arm movement
JOINT5_LIMIT = (-1.57, 1.57)  # real URDF limit, defensive clamp only
# Independent of INVERT_JOINT1 - this is specifically "does joint5 need the
# same sign as joint1, or the opposite, to actually cancel its yaw and keep
# the end effector planar". True = same sign as joint1.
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


@dataclass
class Target:
    x: float
    y: float
    z: float
    gripper: float
    roll: float = 0.0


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


def hand_to_target(
    x_norm: float, y_norm: float, pinch_norm: float, rotation_rad: float,
    ready_pose: tuple[float, float, float],
) -> Target:
    """x_norm/y_norm/pinch_norm/rotation_rad are already-smoothed.

    While POSITION_LOCKED, x/y/z hold at ready_pose regardless of hand
    position - only rotation (-> roll, i.e. joint6) and the gripper move.
    """
    if POSITION_LOCKED:
        tx, ty, tz = ready_pose
    else:
        tx = ROBOT_X_FIXED
        ty = _lerp(1.0 - y_norm if INVERT_Y_AXIS else y_norm, *ROBOT_Y_RANGE)
        tz = _lerp(1.0 - x_norm if INVERT_Z_AXIS else x_norm, *ROBOT_Z_RANGE)

    tg = _lerp(pinch_norm, GRIPPER_CLOSED, GRIPPER_OPEN)
    r = -rotation_rad if INVERT_ROTATION else rotation_rad
    troll = float(max(ROTATION_RANGE[0], min(ROTATION_RANGE[1], r)))

    return Target(x=tx, y=ty, z=tz, gripper=tg, roll=troll)


def hand_to_joint1(x_norm: float) -> float:
    """x_norm is already-smoothed. Screen center (0.5) -> 0 ("zero'd")."""
    centered = x_norm - 0.5  # -0.5 (left edge) .. +0.5 (right edge)
    val = centered * 2.0 * JOINT1_RANGE[1]
    if INVERT_JOINT1:
        val = -val
    return float(max(JOINT1_RANGE[0], min(JOINT1_RANGE[1], val)))


def joint1_to_joint5(joint1_val: float) -> float:
    """Driven off joint1, clamped to joint5's own real limit, so the end
    effector's orientation stays planar as the base (joint1) swings.
    INVERT_JOINT5 picks which sign relationship actually cancels the yaw
    for this arm's kinematics - independent of INVERT_JOINT1."""
    v = joint1_val if INVERT_JOINT5 else -joint1_val
    return float(max(JOINT5_LIMIT[0], min(JOINT5_LIMIT[1], v)))


def in_lock_zone(x_norm: float, y_norm: float) -> bool:
    cx, cy = LOCK_ZONE_CENTER
    return ((x_norm - cx) ** 2 + (y_norm - cy) ** 2) ** 0.5 <= LOCK_ZONE_RADIUS


def hand_speed(prev_xy: tuple[float, float], curr_xy: tuple[float, float], dt: float) -> float:
    if dt <= 0:
        return 0.0
    dx = curr_xy[0] - prev_xy[0]
    dy = curr_xy[1] - prev_xy[1]
    return ((dx ** 2 + dy ** 2) ** 0.5) / dt
