"""Thin wrapper around Seeed's reBotArm_control_py library.

Handles connect / disable / e-stop, and forwards targets to the arm's
built-in IK controller (RebotArmEndPose) via two complementary paths:
  - update_joint_targets(): direct per-joint MIT targets (e.g. joint6)
  - update_arm_target(): Cartesian goal (forward/lateral/height/tilt) plus
    wrist roll and gripper. It only records the goal; a 100 Hz servo thread
    does the smoothing, IK (joints 1-5, soft tool orientation - joints 4/5
    stay free; joint6 follows the hand's twist) and rate limiting - see
    RobotHandle's docstring and _servo_tick

The vendor controller's own loop runs in a background thread once started
(see reBotArm_control_py/controllers/rebotarm_endpose_controller.py) and
streams whatever is in its target arrays to the motors - neither path blocks
on CAN I/O, they just write the next setpoint(s).
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from pathlib import Path

# --- make Seeed's third-party control library importable -------------------
# It is vendored (not pip-installed) inside the ROS2 workspace checkout, and
# its own pyproject.toml caps python to <3.12 which doesn't match our env, so
# we import it by path (same trick their own example scripts use) instead of
# `pip install`-ing it and tripping that version gate.
#
# Defaults to ~/rebotarm_ros2/third_party/reBotArm_control_py (this used to
# be hardcoded to one specific machine's /home/andy - broke on every other
# machine/username, e.g. a fresh install.sh run on a different store's
# machine). REBOTARM_CONTROL_PY_PATH overrides this for a setup that keeps
# the checkout somewhere else (e.g. a shared, non-per-user install location).
_LIB_ROOT = Path(os.environ.get(
    "REBOTARM_CONTROL_PY_PATH",
    Path.home() / "rebotarm_ros2" / "third_party" / "reBotArm_control_py",
))
if str(_LIB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LIB_ROOT))

# Some shells auto-source ROS2 Jazzy's setup.bash, which prepends
# /opt/ros/jazzy/.../site-packages to PYTHONPATH ahead of this conda env.
# That shadows our conda-forge pinocchio with a numpy-1.x-ABI build from
# apt and segfaults on import. Strip it before importing pinocchio.
sys.path = [p for p in sys.path if "/opt/ros" not in p]

from reBotArm_control_py.actuator import RebotArm  # noqa: E402
from reBotArm_control_py.controllers import RebotArmEndPose  # noqa: E402
from reBotArm_control_py.kinematics import (  # noqa: E402
    compute_fk, load_robot_model, pad_q_for_model, pos_rot_to_se3, solve_ik,
)
from reBotArm_control_py.kinematics.inverse_kinematics import IKParams  # noqa: E402
from reBotArm_control_py.kinematics.robot_model import _resolve_urdf  # noqa: E402

import numpy as np  # noqa: E402
import pinocchio as pin  # noqa: E402

import mapping  # noqa: E402
from mapping import joint1_to_joint5  # noqa: E402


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


class SelfCollisionChecker:
    """Mesh-vs-mesh self-collision test on the URDF's own collision meshes
    (hpp-fcl via pinocchio). Only link pairs that aren't neighbours are
    checked - neighbouring links overlap at their joint by construction - and
    the gripper's own finger/body pairs are skipped. Used as a hard veto on
    the IK: a solution that would intersect the arm with itself is treated as
    out of reach. Base yaw never changes which links touch, so it needs no
    special handling."""

    def __init__(self, model) -> None:
        path, pkg = _resolve_urdf()
        gm = pin.buildGeomFromUrdf(model, path, pin.GeometryType.COLLISION,
                                   package_dirs=[pkg, str(Path(pkg).parent)])
        gm.addAllCollisionPairs()
        keep = []
        for cp in gm.collisionPairs:
            a, b = gm.geometryObjects[cp.first], gm.geometryObjects[cp.second]
            if abs(a.parentJoint - b.parentJoint) >= 2 and not (a.name.startswith("gripper") and b.name.startswith("gripper")):
                keep.append(cp)
        gm.removeAllCollisionPairs()
        for cp in keep:
            gm.addCollisionPair(cp)
        self._model, self._gm = model, gm
        self._gd = pin.GeometryData(gm)
        self._data = model.createData()

    def collides(self, q: np.ndarray) -> bool:
        qq = np.zeros(self._model.nq)
        qq[:6] = q[:6]
        return bool(pin.computeCollisions(self._model, self._data, self._gm, self._gd, qq, True))


def wrist_forward_offset(model, data, q: np.ndarray) -> float:
    """How far joint5's origin sits *ahead of* joint2's origin, in metres,
    measured along the arm's heading (the forward axis of the base-yaw frame,
    so it means the same thing whichever way joint1 has swung the arm).
    Negative = the wrist has folded back behind the shoulder. FK only."""
    qq = np.zeros(model.nq)
    qq[:6] = q[:6]
    pin.forwardKinematics(model, data, qq)
    h = data.oMi[1].rotation[:, 0]
    return float(h @ (data.oMi[5].translation - data.oMi[2].translation))


def _wrist_forward_row(model, data):
    """(c, g) for the "joint5 stays ahead of joint2" rule at the configuration
    the Jacobians were last computed for: c = forward offset (m), g = its
    gradient over joints 1-5. joint1 rotates both points and the heading
    together, so it cancels exactly (g[0] = 0); joint5's own motion doesn't
    move its origin. Needs pin.computeJointJacobians() called first."""
    h = data.oMi[1].rotation[:, 0]
    c = float(h @ (data.oMi[5].translation - data.oMi[2].translation))
    g = h @ pin.getJointJacobian(model, data, 5, pin.LOCAL_WORLD_ALIGNED)[:3, :5]
    g[0] = 0.0
    return c, g


def project_wrist_forward(model, data, q: np.ndarray):
    """Minimal-joint-motion correction (Newton steps along the rule's
    gradient) that pulls a configuration back out of "joint5 behind joint2"
    if it has strayed in. Used as a last-line guard on the commanded joints:
    the smoothers can cut a corner the IK solution itself never took, and
    projecting - rather than freezing - lets the arm slide along the boundary
    instead of sticking to it. Returns (q[6], offset_m)."""
    margin = mapping.WRIST_BEHIND_SHOULDER_HARD
    lo, hi = model.lowerPositionLimit[:5], model.upperPositionLimit[:5]
    qq = np.zeros(model.nq)
    qq[:6] = q[:6]
    c = margin
    for _ in range(4):
        pin.computeJointJacobians(model, data, qq)
        c, g = _wrist_forward_row(model, data)
        gg = float(g @ g)
        if c >= margin or gg < 1e-9:
            break
        qq[:5] = np.clip(qq[:5] + g * (margin - c + 1e-3) / gg, lo, hi)
    return qq[:6].copy(), c


def _solve_soft_ik(model, data, frame_id: int, q_seed: np.ndarray, pos: np.ndarray,
                   pitch: float, j6: float, q_pref: np.ndarray | None = None):
    """Position-first IK over joints 1-5 (joint6 is held at `j6`, it's the
    hand-driven wrist roll), shaped to behave like the arm is built.

    Prioritized damped least squares. The primary task is the end-effector
    position (3 DOF), solved exactly, together with one safety constraint:
    joint5's origin must stay ahead of joint2's (mapping.
    WRIST_BEHIND_SHOULDER_MARGIN) - the only restriction on the arm's travel
    beyond the hardware limits. The constraint row only joins the primary
    task while it is active (near or past its boundary) and is weighted above
    position, so if the two ever conflict the constraint wins and the target is
    reported unreachable. Everything else lives in the primary task's null
    space, so none of it can ever cost reach:
      * a weak, world-axis tool-orientation preference
        (mapping.WRIST_ORIENT_WEIGHTS: roll about forward-x, pitch about
        lateral-y, yaw about vertical-z), and
      * a pull toward `q_pref` (the ready posture: upper arm leaning back,
        forearm folded over it - see mapping's "arm posture shaping").
    Joints are weighted by mapping.SERVO_JOINT_COST in the pseudo-inverse
    (a metric, not a task): shoulder/elbow cheap, light wrist joints
    expensive, so the wrist stays calm and the big joints do the reaching.
    Joints at a bound are frozen via an active set (clamping after the fact
    would break the null-space projection), and the loop exits early once
    converged (the vendor solver always burns max_iter).
    Returns (q[6], error_m) where error_m = position error + any violation of
    the wrist-forward rule, so callers' "error < tolerance" test covers both."""
    W = np.array(mapping.WRIST_ORIENT_WEIGHTS, dtype=float)
    lo, hi = model.lowerPositionLimit[:5].copy(), model.upperPositionLimit[:5].copy()
    for i, bnd in enumerate(mapping.SERVO_JOINT_BOUNDS):
        if bnd is not None:
            lo[i], hi[i] = max(lo[i], bnd[0]), min(hi[i], bnd[1])
    winv = 1.0 / np.asarray(mapping.SERVO_JOINT_COST, dtype=float)
    kpost = np.asarray(mapping.SERVO_POSTURE_GAIN, dtype=float)
    margin = mapping.WRIST_BEHIND_SHOULDER_MARGIN if mapping.ENFORCE_WRIST_FORWARD else None
    q = np.zeros(model.nq)
    q[:6] = q_seed[:6]
    q[:5] = np.clip(q[:5], lo, hi)
    q[5] = j6
    pref = q[:5].copy() if q_pref is None else np.asarray(q_pref, dtype=float)[:5].copy()
    # Base yaw should point at the target. With 5 joints for a 3-DOF position
    # the leftover freedom is mostly a "base yaw vs wrist yaw" pair; pulling
    # joint1 toward the target's bearing (not toward 0) keeps it from winding
    # the base off-heading and cancelling with joint5 at its limit.
    pref[0] = math.atan2(float(pos[1]), float(pos[0]))
    R_t = pin.rpy.rpyToMatrix(0.0, float(pitch), 0.0)
    lam = mapping.FREE_WRIST_IK_DAMPING
    step = mapping.FREE_WRIST_IK_STEP
    eye5 = np.eye(5)
    CW, BUF = 10.0, 0.01   # constraint row weight vs position; activation buffer past the margin (m)
    for _ in range(mapping.FREE_WRIST_IK_MAX_ITER):
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)
        T = data.oMf[frame_id]
        ep = pos - T.translation
        eo = W * pin.log3(R_t @ T.rotation.T)
        J = pin.getFrameJacobian(model, data, frame_id, pin.LOCAL_WORLD_ALIGNED)[:, :5]
        Jo = J[3:] * W[:, None]
        Ja, ea = J[:3], ep
        if margin is not None:
            c, g = _wrist_forward_row(model, data)
            if c < margin + BUF:   # active: pushed back out to margin + BUF, ahead of position in the weighting
                Ja = np.vstack([Ja, CW * g[None, :]])
                ea = np.concatenate([ep, [CW * (margin + BUF - c)]])
        eye_k = np.eye(Ja.shape[0])
        # Active set for joint limits: a joint pinned at a bound whose step
        # would push it further out is frozen (cost -> infinity, so it drops
        # out of the pseudo-inverse) and the step is recomputed with the rest.
        free = winv.copy()
        for _pass in range(3):
            JaW = free[:, None] * Ja.T                   # W^-1 Ja^T, frozen joints zeroed
            Ja_pinv = JaW @ np.linalg.inv(Ja @ JaW + lam * eye_k)
            dq1 = Ja_pinv @ ea
            N = eye5 - Ja_pinv @ Ja
            grad = Jo.T @ eo + kpost * (pref - q[:5])    # what the secondary goals want, in joint space
            dq = step * (dq1 + N @ (free * grad))
            blocked = ((q[:5] <= lo + 1e-6) & (dq < 0)) | ((q[:5] >= hi - 1e-6) & (dq > 0))
            blocked &= free > 0
            if not blocked.any():
                break
            free = np.where(blocked, 0.0, free)
        q[:5] = np.clip(q[:5] + dq, lo, hi)
        if float(np.linalg.norm(ep)) < 2e-4 and float(np.linalg.norm(dq)) < 1e-3:
            break
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    err = float(np.linalg.norm(pos - data.oMf[frame_id].translation))
    if margin is not None:
        h = data.oMi[1].rotation[:, 0]
        err += max(0.0, mapping.WRIST_BEHIND_SHOULDER_HARD - float(h @ (data.oMi[5].translation - data.oMi[2].translation)))
    return q[:6].copy(), err


def _joint_smooth(q_cmd: np.ndarray, qd_cmd: np.ndarray, q_target: np.ndarray, dt: float):
    """Per-joint critically damped follower (mapping.JOINT_SMOOTH_TIMES /
    JOINT_MAX_SPEEDS, j1..j6) from the commanded joints toward the IK
    solution: continuous velocity (no corners when IK shifts), wrist joints
    slower and softer than the base. Returns (q, qd) - the velocity is what
    gets sent as feed-forward."""
    out, vel = np.empty(6), np.empty(6)
    for i in range(6):
        o, v = _smooth_damp(q_cmd[i:i + 1], qd_cmd[i:i + 1], q_target[i:i + 1],
                            mapping.JOINT_SMOOTH_TIMES[i], mapping.JOINT_MAX_SPEEDS[i], dt)
        out[i], vel[i] = o[0], v[0]
    return out, vel


def _smooth_damp(cur: np.ndarray, vel: np.ndarray, target: np.ndarray,
                 smooth_time: float, max_speed: float, dt: float):
    """Critically damped follower with a speed cap (the classic "SmoothDamp"
    formulation). Moves `cur` toward `target` with continuous velocity -
    no overshoot, no corners when the target jumps or stops - and an
    exponential-ish ease-in/out whose time scale is `smooth_time`. Works on
    vectors (speed cap applies to the vector's norm). Frame-rate independent
    (dt-based), which is the point: it turns the camera's ~30 Hz, slightly
    jittery target stream into a clean continuous trajectory sampled at the
    servo rate. Returns (new_cur, new_vel)."""
    smooth_time = max(1e-4, smooth_time)
    omega = 2.0 / smooth_time
    x = omega * dt
    e = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x)
    change = cur - target
    max_change = max_speed * smooth_time
    n = float(np.linalg.norm(change))
    if n > max_change:
        change = change * (max_change / n)
    tgt = cur - change
    temp = (vel + omega * change) * dt
    new_vel = (vel - omega * temp) * e
    out = tgt + (change + temp) * e
    if float(np.dot(target - cur, out - target)) > 0.0:  # would overshoot: land on it
        out = target.copy()
        new_vel = (out - cur) / dt
    return out, new_vel


class RobotHandle:
    """Enable/disable/e-stop + Cartesian target forwarding for the arm.

    Hand tracking only *sets a goal* (update_arm_target, ~30 Hz, whenever a
    camera frame is processed). A dedicated servo thread (SERVO_RATE_HZ)
    does the rest: critically damped Cartesian follower -> warm-started IK
    -> per-joint rate limit -> MIT position + velocity-feedforward setpoint.
    The camera thread therefore never blocks on IK or CAN, and the arm's
    command stream is smooth and evenly spaced regardless of camera jitter."""

    # Per-call step clamp for update_joint_targets() only - the scripted
    # joint-space moves (shake / dance) and any direct joint override. The
    # hand-tracking path no longer uses this: its smoothing, speed limits
    # and IK sanity checks live in the servo thread (see _servo_tick and
    # mapping.SERVO_*), which is dt-based rather than per-camera-frame.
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
        self._last_pitch: float | None = None
        self._last_joint_targets: dict[int, float] = {}

        # servo state (see _servo_tick) - all guarded by _servo_lock
        self._servo_lock = threading.Lock()
        self._servo_thread: threading.Thread | None = None
        self._servo_stop = threading.Event()
        self._servo_active = False
        self._goal: np.ndarray | None = None    # [x, y, z, pitch, joint6, gripper]
        self._reached = True
        self._ik_data = None
        self._ik_params = IKParams(
            max_iter=mapping.SERVO_IK_MAX_ITER, tolerance=1e-4,
            step_size=mapping.SERVO_IK_STEP_SIZE, damping=1e-6,
        )
        self._fail_streak = 0
        self._tick = 0
        self._selfcol: SelfCollisionChecker | None = None
        self._hold_ticks = 0

    # -- lifecycle ------------------------------------------------------
    def clear_errors(self) -> bool:
        """Clear any latched motor fault on every joint - the SDK-level
        equivalent of the power-cycle that's otherwise been needed to
        recover a joint (seen on 3/4) that goes unresponsive after an
        E-STOP. Safe to call whether or not a fault is actually present;
        enable() always does this first now so a normal ENABLE click
        recovers on its own instead of needing a restart."""
        try:
            if self._rebotarm is None:
                self._rebotarm = RebotArm()
            self._rebotarm.connect()  # idempotent; ensures motors are registered
            for m in self._rebotarm._motor_map.values():
                try:
                    m.clear_error()
                except Exception as e:  # noqa: BLE001
                    print(f"[clear_errors] {e}")
            time.sleep(0.1)  # let the firmware settle before we try to enable
            return True
        except Exception as e:  # noqa: BLE001
            self.last_error = f"{type(e).__name__}: {e}"
            return False

    def enable(self) -> bool:
        """Connect (if needed), clear any latched faults, and enable
        motors. Safe to call repeatedly."""
        with self._lock:
            if self.connected:
                return True
            try:
                self.clear_errors()
                if self._ctrl is None:
                    self._ctrl = RebotArmEndPose(
                        self._rebotarm, arm_control_mode=self._arm_control_mode
                    )
                self._ctrl.start()
                self.connected = True
                self.last_error = None
                self._start_servo()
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
        with self._servo_lock:  # hand the setpoint stream over to the trajectory sender
            self._servo_active = False
            self._goal = None
            self._ctrl._qd_target[:] = 0.0
        self._ctrl.set_gripper_target(gripper_closed)
        # Anchor the step-clamp here too, so the *first* hand-tracked update
        # after unlocking is a small step from the ready pose, not an
        # unclamped jump straight to wherever the hand happens to be.
        self._last_xyz = (x, y, z)
        self._last_pitch = 0.0  # ready pose orientation is rpy=(0,0,0)
        # Same anchor for the directly-overridden joints (5/6 - see
        # update_arm_target): the ready pose's own IK solution keeps the
        # wrist joints at ~0, so 0.0 is a good, safe first-step anchor.
        # (joint1 isn't in here - it's no longer directly commanded, see
        # update_arm_target's docstring.)
        self._last_joint_targets = {JOINT5_IDX: 0.0, JOINT6_IDX: 0.0}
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
        self._stop_servo()  # must stop writing setpoints before the home ramp does
        with self._lock:
            if self._ctrl is not None and self.connected:
                try:
                    self._ctrl.end()
                except Exception as e:  # noqa: BLE001
                    self.last_error = f"{type(e).__name__}: {e}"
            self.connected = False

    def estop(self) -> None:
        """Immediate torque-off, no homing. Use for emergencies."""
        self._stop_servo()
        with self._lock:
            if self._rebotarm is not None:
                try:
                    self._rebotarm.estop()
                except Exception as e:  # noqa: BLE001
                    self.last_error = f"{type(e).__name__}: {e}"
            self.connected = False

    # -- runtime ----------------------------------------------------------
    def _clamp_and_set_joint(self, idx: int, val: float) -> None:
        """Step-clamp a single joint against its own last commanded value,
        then write it straight into the MIT target array. Shared by
        update_joint_targets() and update_arm_target()."""
        prev = self._last_joint_targets.get(idx)
        if prev is not None:
            d = val - prev
            if abs(d) > self.MAX_ROT_STEP_RAD:
                val = prev + self.MAX_ROT_STEP_RAD * (1 if d > 0 else -1)
        self._last_joint_targets[idx] = val
        self._ctrl._q_target[idx] = val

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
        ready pose's solved values for joints not yet wired up).
        """
        if not self.connected or self._ctrl is None:
            return False
        with self._servo_lock:  # direct joint control and the servo can't both own the setpoints
            self._servo_active = False
        for idx, val in overrides.items():
            self._clamp_and_set_joint(idx, val)
        self._ctrl.set_gripper_target(gripper)
        return True

    def update_arm_target(
        self, forward_x: float, lateral_y: float, height_z: float,
        pitch: float, joint6: float, gripper: float,
    ) -> bool:
        """Set the goal for the full current mapping: (forward_x, lateral_y,
        height_z, pitch) is a genuine Cartesian target - whole-arm IK solves
        it, which naturally includes finding whatever joint1 angle points
        the arm at the requested lateral position (we don't compute or
        command joint1 ourselves; letting IK own it is simpler and more
        correct now that lateral is a real Cartesian input). joint5 is
        derived from the joint1 angle IK landed on so the end effector stays
        planar; joint6 (wrist roll) and the gripper are direct.

        This only records the goal - cheap, never blocks. The servo thread
        (_servo_tick) does the smoothing, IK and sending. Returns whether
        the servo's most recent IK solve reached the (smoothed) target, for
        the HUD's "[TARGET UNREACHABLE]" tag."""
        if not self.connected or self._ctrl is None:
            return False
        with self._servo_lock:
            self._goal = np.array([forward_x, lateral_y, height_z, pitch, joint6, gripper], dtype=float)
            if not self._servo_active:
                if getattr(self._ctrl, "_moving", False):
                    return False  # ready-pose trajectory still playing; don't fight it
                self._init_servo_state()
                self._servo_active = True
            return self._reached

    # -- servo thread -------------------------------------------------------
    def _start_servo(self) -> None:
        self._stop_servo()
        self._selfcol = None
        if mapping.SELF_COLLISION_VETO:
            try:
                self._selfcol = SelfCollisionChecker(self._ctrl._model)
            except Exception as e:  # noqa: BLE001 - no meshes / no hpp-fcl: run without the veto, but say so
                self.last_error = f"self-collision check unavailable ({type(e).__name__}: {str(e)[:60]})"
                print(f"[robot] {self.last_error}", file=sys.stderr)
        self._ik_data = self._ctrl._model.createData()  # own IK scratch: the vendor's is shared with its 100 Hz gravity callback
        self._servo_stop = threading.Event()
        self._servo_thread = threading.Thread(
            target=self._servo_loop, args=(self._servo_stop,), name="arm-servo", daemon=True
        )
        self._servo_thread.start()

    def _stop_servo(self) -> None:
        self._servo_stop.set()
        t = self._servo_thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=1.0)
        self._servo_thread = None
        with self._servo_lock:
            self._servo_active = False
            self._goal = None

    def _init_servo_state(self) -> None:
        """Seed the follower from where the arm was last *commanded* (the
        ready pose's trajectory end) - not from get_state(), which does CAN
        I/O and lags the command - so the first tracked tick is continuous
        with whatever was being sent. Caller holds _servo_lock."""
        ctrl = self._ctrl
        q0 = np.array(ctrl._q_target, dtype=float)
        x, y, z = self._last_xyz if self._last_xyz is not None else tuple(self._goal[:3])
        self._pos = np.array([x, y, z], dtype=float)
        self._pos_vel = np.zeros(3)
        self._ang = np.array([self._last_pitch or 0.0, q0[JOINT6_IDX]], dtype=float)  # [pitch, joint6]
        self._ang_vel = np.zeros(2)
        self._grip = np.array([float(ctrl._gripper_target)])
        self._grip_vel = np.zeros(1)
        self._good_pos = self._pos.copy()
        self._good_pitch = float(self._ang[0])
        self._q_ik = q0.copy()      # raw IK solution (seed for the next solve)
        self._q_cmd = q0.copy()     # what's actually sent (joint5/6 overridden)
        self._qd_cmd = np.zeros(6)  # its velocity (per-joint smoother state / feed-forward)
        self._q_pref = q0[:5].copy()  # posture the IK leans toward: the ready pose (upper arm back, forearm over it)
        self._fail_streak = 0
        self._tick = 0
        self._reached = True
        self._hold_ticks = 0

    def _servo_loop(self, stop: threading.Event) -> None:
        period = 1.0 / mapping.SERVO_RATE_HZ
        next_t = last = time.monotonic()
        while not stop.is_set():
            now = time.monotonic()
            dt = min(max(now - last, 1e-3), 0.05)
            last = now
            try:
                with self._servo_lock:
                    if self._servo_active and self._goal is not None and self._ctrl is not None:
                        self._servo_tick(dt)
            except Exception as e:  # noqa: BLE001 - never let the thread die silently mid-motion
                self.last_error = f"servo: {type(e).__name__}: {e}"
                with self._servo_lock:
                    self._servo_active = False  # freeze at last setpoint; next update_arm_target re-seeds
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                stop.wait(delay)
            else:
                next_t = time.monotonic()  # overloaded: skip ahead rather than spiral

    def _servo_tick(self, dt: float) -> None:
        """One 100 Hz step. Caller holds _servo_lock."""
        ctrl = self._ctrl
        goal = self._goal.copy()
        r = float(np.hypot(goal[0], goal[1]))   # near-base keep-out (see mapping.WORKSPACE_MIN_RADIUS)
        if r < mapping.WORKSPACE_MIN_RADIUS:
            if r < 1e-6:
                goal[0], goal[1] = mapping.WORKSPACE_MIN_RADIUS, 0.0
            else:
                goal[0] *= mapping.WORKSPACE_MIN_RADIUS / r
                goal[1] *= mapping.WORKSPACE_MIN_RADIUS / r

        # 1. Cartesian follower (critically damped, speed-capped)
        pos, pos_vel = _smooth_damp(
            self._pos, self._pos_vel, goal[:3],
            mapping.SERVO_SMOOTH_TIME_POS, mapping.SERVO_MAX_SPEED_M_S, dt)
        ang_p, ang_pv = _smooth_damp(
            self._ang[:1], self._ang_vel[:1], goal[3:4],
            mapping.SERVO_SMOOTH_TIME_ANGLE, mapping.SERVO_MAX_ANGLE_SPEED, dt)
        ang_j, ang_jv = _smooth_damp(
            self._ang[1:], self._ang_vel[1:], goal[4:5],
            mapping.SERVO_SMOOTH_TIME_ANGLE, mapping.SERVO_MAX_ANGLE_SPEED, dt)
        grip, grip_v = _smooth_damp(
            self._grip, self._grip_vel, goal[5:6],
            mapping.SERVO_SMOOTH_TIME_GRIPPER, mapping.SERVO_MAX_GRIPPER_SPEED, dt)
        pitch = float(ang_p[0])
        self._ang = np.array([pitch, float(ang_j[0])])
        self._ang_vel = np.array([float(ang_pv[0]), float(ang_jv[0])])
        self._grip, self._grip_vel = grip, grip_v

        # 2. IK, warm-started from our own previous solution. After a failed
        # solve, retry only every 4th tick (a failing solve is the expensive
        # case) and keep the Cartesian target parked at the last reachable
        # point so it can't run away into unreachable space and come back
        # as a jump.
        self._tick += 1
        q_ik = self._q_ik
        if (mapping.FREE_WRIST and self._fail_streak >= mapping.IK_RESEED_AFTER_TICKS
                and self._last_xyz is not None):
            # Stuck: the point we parked at is only reachable in a contorted
            # way (or not at all), so holding there can never recover. Walk the
            # target back toward the ready pose - always well-conditioned - and
            # let the re-seed below pick up a clean solution on the way.
            ready = np.asarray(self._last_xyz, dtype=float)
            pos = self._good_pos + np.clip(ready - self._good_pos, -mapping.IK_RETREAT_STEP_M, mapping.IK_RETREAT_STEP_M)
            pos_vel = np.zeros(3)
            self._good_pos = pos.copy()   # commit the retreat step: walking toward ready is always safe, so a failed solve must not undo it
        if self._fail_streak == 0 or self._tick % 4 == 0:
            if mapping.FREE_WRIST:
                q_new, ik_err = _solve_soft_ik(
                    ctrl._model, self._ik_data, ctrl._end_frame_id, self._q_ik,
                    pos, pitch, float(self._ang[1]), self._q_pref)
            else:
                T = pos_rot_to_se3(pos, roll=0.0, pitch=pitch, yaw=0.0)
                res = solve_ik(
                    ctrl._model, self._ik_data, ctrl._end_frame_id, T,
                    pad_q_for_model(ctrl._model, self._q_ik, ctrl._n),
                    self._ik_params, controlled_joints=ctrl._n,
                )
                q_new, ik_err = res.q[: ctrl._n], res.error
            if (mapping.FREE_WRIST and ik_err >= mapping.SERVO_IK_ACCEPT_ERR
                    and self._fail_streak >= mapping.IK_RESEED_AFTER_TICKS):
                # Stranded in the wrong branch (e.g. wrapped up from chasing a near
                # target): try again from the ready posture and switch if that works.
                q_alt, e_alt = _solve_soft_ik(
                    ctrl._model, self._ik_data, ctrl._end_frame_id,
                    np.concatenate([self._q_pref, [self._ang[1]]]),
                    pos, pitch, float(self._ang[1]), self._q_pref)
                if (np.all(np.isfinite(q_alt)) and e_alt < mapping.SERVO_IK_ACCEPT_ERR
                        and not (self._selfcol is not None and self._selfcol.collides(q_alt))):
                    q_new, ik_err = q_alt, e_alt
            if (self._selfcol is not None and np.all(np.isfinite(q_new))
                    and ik_err < mapping.SERVO_IK_ACCEPT_ERR and self._selfcol.collides(q_new)):
                ik_err = float("inf")   # hard veto: this pose would intersect the arm with itself -> out of reach
            if np.all(np.isfinite(q_new)) and ik_err < mapping.SERVO_IK_ACCEPT_ERR:
                q_ik = q_new
                self._fail_streak = 0
                self._good_pos, self._good_pitch = pos.copy(), pitch
                self._reached = True
            else:
                self._fail_streak += 1
                self._reached = False
        if self._fail_streak:
            pos, pos_vel = self._good_pos.copy(), np.zeros(3)
            self._ang[0], self._ang_vel[0] = self._good_pitch, 0.0
        self._pos, self._pos_vel = pos, pos_vel

        if mapping.FREE_WRIST:
            # 3. Raw IK solution: sanity-limit how far it may jump per tick
            # (a branch flip must not reach the smoother as a step), then
            # let each joint follow it with its own speed cap and smoothing -
            # wrist joints slower/softer than the base (mapping.JOINT_*).
            cap = 1.5 * np.asarray(mapping.JOINT_MAX_SPEEDS) * dt
            q_ik = self._q_ik + np.clip(q_ik - self._q_ik, -cap, cap)
            self._q_ik = q_ik
            target = q_ik.copy()
            target[JOINT6_IDX] = self._ang[1]
            q_cmd, qd = _joint_smooth(self._q_cmd, self._qd_cmd, target, dt)
            if mapping.ENFORCE_WRIST_FORWARD:
                # Last-line guard: the per-joint smoothers can cut a corner the
                # IK solution never took. Pull the command back out of
                # "joint5 behind joint2" if it strayed (slides along the
                # boundary rather than sticking to it).
                q_safe, _c = project_wrist_forward(ctrl._model, self._ik_data, q_cmd)
                if not np.array_equal(q_safe, q_cmd):
                    vmax = np.asarray(mapping.JOINT_MAX_SPEEDS)
                    if np.all(np.abs(q_safe - self._q_cmd) <= 2.0 * vmax * dt):
                        q_cmd = q_safe                     # small correction: slide along the boundary
                        qd = np.clip((q_cmd - self._q_cmd) / dt, -vmax, vmax)
                    else:                                  # would need a lurch: hold where we are instead
                        q_cmd, qd = self._q_cmd.copy(), np.zeros(6)
                        self._reached = False
            if self._selfcol is not None:
                # The IK solution was vetted above, but what's *sent* is the
                # smoothed command, and per-joint smoothers running at different
                # speeds can briefly produce a pose the IK never visited. Vet that
                # too. On a hit: try progressively shorter steps from the last
                # good command; failing that hold in place (and after a short
                # hold, head for the vetted IK solution instead, so a hold can
                # never become permanent).
                prev = self._q_cmd
                if self._selfcol.collides(q_cmd):
                    chosen = None
                    for a in (0.5, 0.25, 0.1):
                        q_try = prev + a * (q_cmd - prev)
                        if not self._selfcol.collides(q_try):
                            chosen = q_try
                            break
                    if chosen is None and self._hold_ticks > 30:
                        q_try = prev + 0.2 * (target - prev)
                        if not self._selfcol.collides(q_try):
                            chosen = q_try
                    if chosen is None:
                        q_cmd, qd = prev.copy(), np.zeros(6)
                        self._hold_ticks += 1
                        self._reached = False
                    else:
                        vmax = np.asarray(mapping.JOINT_MAX_SPEEDS)
                        q_cmd, qd = chosen, np.clip((chosen - prev) / dt, -vmax, vmax)
                        self._hold_ticks = 0
                else:
                    self._hold_ticks = 0
        else:
            # Legacy path: global rate limit, joint5 slaved to joint1 (planar).
            cap = mapping.JOINT_MAX_SPEED * dt
            q_ik = self._q_ik + np.clip(q_ik - self._q_ik, -cap, cap)
            self._q_ik = q_ik
            q_cmd = q_ik.copy()
            q_cmd[JOINT6_IDX] = self._ang[1]
            q_cmd[JOINT5_IDX] = joint1_to_joint5(float(q_ik[JOINT1_IDX]))
            for idx in (JOINT5_IDX, JOINT6_IDX):
                q_cmd[idx] = self._q_cmd[idx] + float(np.clip(q_cmd[idx] - self._q_cmd[idx], -cap, cap))
            qd = np.clip((q_cmd - self._q_cmd) / dt, -mapping.JOINT_MAX_SPEED, mapping.JOINT_MAX_SPEED)

        # 4. Send: position + (optionally) the velocity we're actually moving at
        self._q_cmd, self._qd_cmd = q_cmd, qd
        ctrl._q_target[:] = q_cmd
        ctrl._qd_target[:] = qd if mapping.USE_VELOCITY_FEEDFORWARD else 0.0
        ctrl.set_gripper_target(float(np.clip(grip[0], mapping.GRIPPER_CLOSED, mapping.GRIPPER_OPEN_MAX)))
        self._last_joint_targets[JOINT5_IDX] = float(q_cmd[JOINT5_IDX])
        self._last_joint_targets[JOINT6_IDX] = float(q_cmd[JOINT6_IDX])

    def current_pose(self):
        """Return (q_joints, ) best-effort; None if not connected."""
        if not self.connected or self._rebotarm is None:
            return None
        try:
            q, _, _ = self._rebotarm.get_state()
            return q
        except Exception:  # noqa: BLE001
            return None

    def current_joint_target(self, idx: int) -> float | None:
        """Best-effort read of joint `idx`'s current commanded MIT target
        (the same array _clamp_and_set_joint/move_to_ik write into) - not
        the arm's true physical position (get_state() never reliably
        populates on this firmware, see zero()'s docstring), but exactly
        what a direct joint override like update_joint_targets steps its
        clamp from. None if not connected. Meant for callers that want to
        center a scripted joint-space motion on wherever the arm actually
        landed rather than assuming a value - e.g. the "rock on" easter
        egg's dance reads joint1's ready-pose value this way instead of
        assuming it's ~0, since that depends on the arm's mount geometry."""
        if not self.connected or self._ctrl is None:
            return None
        try:
            return float(self._ctrl._q_target[idx])
        except Exception:  # noqa: BLE001
            return None
