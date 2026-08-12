"""Thin wrapper around Seeed's reBotArm_control_py library.

Handles connect / enable / disable / e-stop and forwards Cartesian +
gripper targets to the arm's built-in IK controller (RebotArmEndPose).

The arm's control loop runs in its own background thread once started
(see reBotArm_control_py/controllers/rebotarm_endpose_controller.py) -
update_target() just writes the next setpoint, it never blocks on CAN I/O.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

# --- make Seeed's third-party control library importable -------------------
# It is vendored (not pip-installed) inside the ROS2 workspace checkout, and
# its own pyproject.toml caps python to <3.12 which doesn't match our env, so
# we import it by path (same trick their own example scripts use) instead of
# `pip install`-ing it and tripping that version gate.
_LIB_ROOT = Path("/home/andy/rebotarm_ros2/third_party/reBotArm_control_py")
if str(_LIB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LIB_ROOT))

# Some shells auto-source ROS2 Jazzy's setup.bash, which prepends
# /opt/ros/jazzy/.../site-packages to PYTHONPATH ahead of this conda env.
# That shadows our conda-forge pinocchio with a numpy-1.x-ABI build from
# apt and segfaults on import. Strip it before importing pinocchio.
sys.path = [p for p in sys.path if "/opt/ros" not in p]

from reBotArm_control_py.actuator import RebotArm  # noqa: E402
from reBotArm_control_py.controllers import RebotArmEndPose  # noqa: E402
from reBotArm_control_py.kinematics import compute_fk, load_robot_model  # noqa: E402

import numpy as np  # noqa: E402


# 0-based indices into the 6-element arm joint array / _q_target.
JOINT1_IDX, JOINT5_IDX, JOINT6_IDX = 0, 4, 5


def compute_ready_pose(
    forward_offset: float, raise_offset: float
) -> tuple[float, float, float]:
    """Ready-pose XYZ = the arm's q=0 end-effector position, nudged forward
    and up. Pure kinematics - no hardware connection needed to compute this.
    """
    model = load_robot_model()
    pos0, _rot0, _T0 = compute_fk(model, np.zeros(model.nq))
    return float(pos0[0] + forward_offset), float(pos0[1]), float(pos0[2] + raise_offset)


class RobotHandle:
    """Enable/disable/e-stop + Cartesian target forwarding for the arm."""

    # Max allowed change in the *requested* target per update_target() call.
    # move_to_ik() is instantaneous (no trajectory smoothing of its own) and
    # solve_ik() seeds from the arm's true current joint state each time, so
    # streaming it continuously at camera frame rate with un-clamped targets
    # means: every so often a call fails to converge (target silently
    # freezes - safe), and then a *later* call from a now-far-away hand
    # position succeeds, handing the MIT loop a big sudden jump to chase.
    # That was almost certainly the cause of the "freak out" - this clamp
    # forces every update to be a small, easy, nearby correction instead.
    # Bumped from 0.006/0.05 for responsiveness - still a deliberate safety
    # margin, not a max-speed target. Raise further only in small steps and
    # only once you're comfortable with how it feels; drop back to the
    # original values (in a comment above, if you ever need them again) if
    # it feels abrupt rather than just "faster."
    MAX_STEP_M = 0.010  # ~25cm/s max at 25fps
    MAX_ROT_STEP_RAD = 0.08  # ~2 rad/s max at 25fps

    def __init__(
        self,
        arm_control_mode: str = "mit",
        ready_forward_offset: float = 0.0508,
        ready_raise_offset: float = 0.0508,
    ) -> None:
        self._arm_control_mode = arm_control_mode
        self._rebotarm: RebotArm | None = None
        self._ctrl: RebotArmEndPose | None = None
        self._lock = threading.Lock()
        self.connected = False
        self.last_error: str | None = None
        self.ready_pose = compute_ready_pose(ready_forward_offset, ready_raise_offset)
        self._last_xyz: tuple[float, float, float] | None = None
        self._last_roll: float | None = None
        self._last_joint_targets: dict[int, float] = {}

    # -- lifecycle ------------------------------------------------------
    def enable(self) -> bool:
        """Connect (if needed) and enable motors. Safe to call repeatedly."""
        with self._lock:
            if self.connected:
                return True
            try:
                if self._rebotarm is None:
                    self._rebotarm = RebotArm()
                if self._ctrl is None:
                    self._ctrl = RebotArmEndPose(
                        self._rebotarm, arm_control_mode=self._arm_control_mode
                    )
                self._ctrl.start()
                self.connected = True
                self.last_error = None
            except Exception as e:  # noqa: BLE001 - surface any HW error to the UI
                self.last_error = f"{type(e).__name__}: {e}"
                self.connected = False
                return False
        # outside the lock: move_to_traj just kicks off its own send-thread
        self.move_to_ready()
        return True

    def move_to_ready(self, duration: float = 2.0, gripper_closed: float = 0.0) -> bool:
        """Smoothly move to the ready pose (raised + forward of q=0) and
        close the gripper. Used both right after enable() and any time the
        hand-tracking loop needs to bail back to a known-safe pose."""
        if not self.connected or self._ctrl is None:
            return False
        x, y, z = self.ready_pose
        self._ctrl.set_gripper_target(gripper_closed)
        # Anchor the step-clamp here too, so the *first* hand-tracked update
        # after unlocking is a small step from the ready pose, not an
        # unclamped jump straight to wherever the hand happens to be.
        self._last_xyz = (x, y, z)
        self._last_roll = 0.0  # ready pose orientation is rpy=(0,0,0)
        # Same anchor for the direct joint-space path (joint1/5/6 - see
        # update_joint_targets): the ready pose's own IK solution keeps the
        # base/wrist joints at ~0, so 0.0 is a good, safe first-step anchor.
        self._last_joint_targets = {JOINT1_IDX: 0.0, JOINT5_IDX: 0.0, JOINT6_IDX: 0.0}
        return self._ctrl.move_to_traj(x=x, y=y, z=z, duration=duration)

    def zero(self) -> bool:
        """Re-zero all joints at their CURRENT physical position.

        Only call this after manually, physically verifying the arm is
        sitting at its true mechanical home pose - it permanently redefines
        each motor's zero reference to wherever it happens to be right now.
        Requires the arm to be disabled first (set_zero() cuts torque
        internally anyway; this just makes that an explicit precondition
        instead of a surprise).

        Note: RobStride's get_state() never populates for this firmware
        (see JointGroup.get_positions()'s comment in the vendor lib), so
        set_zero()'s internal "wait for status_code==0" poll can never
        succeed - poll_max/poll_interval are kept small here so it fails
        fast per joint instead of blocking for ~10s x 7 joints.
        """
        with self._lock:
            if self.connected:
                self.last_error = "cannot zero while enabled - disable first"
                return False
            try:
                if self._rebotarm is None:
                    self._rebotarm = RebotArm()
                self._rebotarm.connect()
                self._rebotarm.set_zero(poll_max=5, poll_interval=0.02)
                self.last_error = None
                return True
            except Exception as e:  # noqa: BLE001
                self.last_error = f"{type(e).__name__}: {e}"
                return False

    def disable(self) -> None:
        """Graceful stop: ramps to home, disables torque, disconnects."""
        with self._lock:
            if self._ctrl is not None and self.connected:
                try:
                    self._ctrl.end()
                except Exception as e:  # noqa: BLE001
                    self.last_error = f"{type(e).__name__}: {e}"
            self.connected = False

    def estop(self) -> None:
        """Immediate torque-off, no homing. Use for emergencies."""
        with self._lock:
            if self._rebotarm is not None:
                try:
                    self._rebotarm.estop()
                except Exception as e:  # noqa: BLE001
                    self.last_error = f"{type(e).__name__}: {e}"
            self.connected = False

    # -- runtime ----------------------------------------------------------
    def update_target(
        self, x: float, y: float, z: float, gripper: float,
        roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0,
    ) -> bool:
        """Push a new end-effector target. No-op (returns False) if disabled.

        The requested (x, y, z) and roll are each clamped to MAX_STEP_M /
        MAX_ROT_STEP_RAD from the last values *we asked for* (not the arm's
        actual position - see class docstring note above) before being
        handed to move_to_ik()."""
        if not self.connected or self._ctrl is None:
            return False

        if self._last_xyz is not None:
            lx, ly, lz = self._last_xyz
            dx, dy, dz = x - lx, y - ly, z - lz
            dist = (dx * dx + dy * dy + dz * dz) ** 0.5
            if dist > self.MAX_STEP_M:
                scale = self.MAX_STEP_M / dist
                x, y, z = lx + dx * scale, ly + dy * scale, lz + dz * scale
        self._last_xyz = (x, y, z)

        if self._last_roll is not None:
            droll = roll - self._last_roll
            if abs(droll) > self.MAX_ROT_STEP_RAD:
                roll = self._last_roll + self.MAX_ROT_STEP_RAD * (1 if droll > 0 else -1)
        self._last_roll = roll

        ok = self._ctrl.move_to_ik(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw)
        self._ctrl.set_gripper_target(gripper)
        return ok

    def update_joint_targets(self, overrides: dict[int, float], gripper: float) -> bool:
        """Directly set specific joints' MIT targets, bypassing Cartesian IK.

        For relationships that are inherently joint-space (e.g. "joint5 = -
        joint1" to keep the end effector planar while the base swings),
        routing through move_to_ik() would actively fight itself: IK treats
        joint1 as a free variable it's allowed to use to hit a Cartesian
        target, so it would keep solving joint1 back toward whatever the
        last Cartesian target implied, fighting our direct override every
        frame. This writes straight into the same target array the
        background MIT + gravity-feedforward loop already reads (see
        RebotArmEndPose._loop_cb) - same safe send loop, just skipping the
        "solve a Cartesian pose to back out joint angles" step, which
        doesn't apply here anyway.

        Only the given joint indices are touched; any joint not in
        `overrides` keeps whatever value it was last driven to (e.g. the
        ready pose's solved values for joints not yet wired up). Each given
        joint is step-clamped the same way Cartesian updates are, and for
        the same reason - see MAX_ROT_STEP_RAD / class docstring.
        """
        if not self.connected or self._ctrl is None:
            return False
        for idx, val in overrides.items():
            prev = self._last_joint_targets.get(idx)
            if prev is not None:
                d = val - prev
                if abs(d) > self.MAX_ROT_STEP_RAD:
                    val = prev + self.MAX_ROT_STEP_RAD * (1 if d > 0 else -1)
            self._last_joint_targets[idx] = val
            self._ctrl._q_target[idx] = val
        self._ctrl.set_gripper_target(gripper)
        return True

    def current_pose(self):
        """Return (q_joints, ) best-effort; None if not connected."""
        if not self.connected or self._rebotarm is None:
            return None
        try:
            q, _, _ = self._rebotarm.get_state()
            return q
        except Exception:  # noqa: BLE001
            return None
