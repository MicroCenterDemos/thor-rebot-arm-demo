#!/usr/bin/env python3
"""Hand-tracking teleop GUI for the reBot Arm B601-RS.

Flow:
  DISABLED --[ENABLE]--> arm moves to READY pose (raised + forward of home)
  READY    --[right hand held in the green zone for 3s straight]--> TRACKING
  TRACKING --[hand lost, or moves too fast]--> back to READY (re-arm the gate)

While TRACKING, the hand maps 1:1 onto an adjustable workspace box (drag its
edges via the box icon, upper right):
  - hand X (mirrored)      -> lateral position within the box
  - hand Y                 -> height within the box; the bottom also tilts
                               the end effector forward, like reaching down
                               for something on a table
  - hand size (depth proxy) -> forward reach within the box
  - hand rotation           -> joint6 (wrist roll, not part of the box)
  - thumb-index pinch       -> gripper
joint1 (base yaw) and joint5 (kept planar) are solved/derived automatically
from the above - see robot_control.update_arm_target().

Run:
    conda activate handteleop
    python app.py [--camera 0]

Safety notes (read before pressing ENABLE on real hardware):
  - ENABLE drives the arm through joint-zero on its way to the ready pose
    (vendor control loop behavior) - make sure the arm starts near home and
    clear of obstacles.
  - The per-joint/height/tilt ranges, the ready-pose offsets, the
    rapid-motion threshold, and the gripper open/close range in mapping.py
    are untuned placeholders - verify them before trusting this near people
    or objects.
  - E-STOP (button, or the space bar) cuts torque immediately, with no
    homing motion. DISABLE is the polite version: it ramps home first.
"""
from __future__ import annotations

import argparse
import sys
import time

import cv2

import mapping
from box_editor import BoxEditor
from hand_tracking import HandTracker, draw_engage_guide, draw_landmarks
from mapping import (
    EmaSmoother, hand_scale_to_forward, hand_to_gripper,
    hand_to_height_and_tilt, hand_to_joint6, hand_to_lateral,
)
from robot_control import RobotHandle
from settings_panel import SettingsPanel

WINDOW = "reBot Arm - Hand Teleop"
FRAME_W, FRAME_H = 960, 540

BUTTONS = {
    "ENABLE": (10, 10, 150, 50),
    "DISABLE": (170, 10, 310, 50),
    "E-STOP": (330, 10, 470, 50),
    "ZERO": (490, 10, 630, 50),
}

ZONE_CENTER_PX = (
    int(mapping.LOCK_ZONE_CENTER[0] * FRAME_W),
    int(mapping.LOCK_ZONE_CENTER[1] * FRAME_H),
)
ZONE_RADIUS_PX = int(mapping.LOCK_ZONE_RADIUS * FRAME_H)


def point_in_box(px, py, box) -> bool:
    x0, y0, x1, y1 = box
    return x0 <= px <= x1 and y0 <= py <= y1


class App:
    def __init__(self, camera_index: int):
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera index {camera_index}. "
                "Plug in a USB webcam and check `ls /dev/video*`, "
                "or pass a different --camera index."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        # Default V4L2 capture queues a few frames deep; if our loop ever
        # falls slightly behind the camera, read() then hands back a stale
        # buffered frame instead of the current one, and that lag compounds
        # every frame it can't catch up. Pin the queue to 1 so read() always
        # returns the newest frame available. (Silently ignored by backends
        # that don't support it - harmless either way.)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # num_hands=1: we only ever act on one hand's data. 2 was for the
        # "is this a detection failure or a wrong-hand-label failure"
        # debugging phase (see hand_tracking.HandObservation.matches_target)
        # - that's served its purpose, and running 2-hand landmark inference
        # every frame costs real latency for a debug view we don't need
        # day-to-day. A single wrong hand in frame still reports correctly
        # (matches_target=False) with num_hands=1; you just can't see both
        # hands debugged at once anymore.
        self.tracker = HandTracker(num_hands=1)
        self.smoother = EmaSmoother()
        self.robot = RobotHandle(
            ready_forward_offset=mapping.READY_FORWARD_OFFSET,
            ready_raise_offset=mapping.READY_RAISE_OFFSET,
        )
        # mapping.py has no hardware/URDF access, so the box starts centered
        # on the arm's *real* ready pose only once we know it.
        mapping.init_box_defaults(self.robot.ready_pose)

        # engage-gate state
        self.engaged = False
        self.lock_started: float | None = None
        self.prev_xy: tuple[float, float] | None = None
        self.prev_t: float | None = None
        self._fwd = 0.0
        self._lat = 0.0
        self._hgt = 0.0
        self._pitch = 0.0
        self._j6 = 0.0
        self._grip = 0.0
        self._reached = True

        self.pending_action: str | None = None
        self.settings = SettingsPanel(FRAME_W, FRAME_H)
        self.box_editor = BoxEditor(FRAME_W, FRAME_H)
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, userdata) -> None:
        if self.settings.handle_mouse(event, x, y):
            return  # gear/panel consumed this event
        if self.box_editor.handle_mouse(event, x, y):
            return  # box icon/panel consumed this event
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for name, box in BUTTONS.items():
            if point_in_box(x, y, box):
                self.pending_action = name

    def _reset_gate(self) -> None:
        self.engaged = False
        self.lock_started = None
        self.prev_xy = None
        self.prev_t = None
        self._fwd = 0.0
        self._lat = 0.0
        self._hgt = 0.0
        self._pitch = 0.0
        self._j6 = 0.0
        self._grip = 0.0
        self._reached = True
        self.smoother.reset()

    def _return_to_ready(self) -> None:
        self.robot.move_to_ready()
        self._reset_gate()

    # -- per-frame engage-gate / tracking logic --------------------------
    def _update_control(self, obs, now: float) -> bool:
        """Returns True if a fresh tracking update was applied this frame
        (values are stashed on self._fwd/_lat/_hgt/_pitch/_j6/_grip for the HUD)."""
        if not self.robot.connected:
            return False

        if not self.engaged:
            in_zone = (
                obs.present and obs.matches_target
                and mapping.in_lock_zone(*obs.palm_xy_norm)
            )
            if in_zone:
                if self.lock_started is None:
                    self.lock_started = now
                elapsed = now - self.lock_started
                if elapsed >= mapping.LOCK_IN_SECONDS:
                    self.engaged = True
                    self.lock_started = None
                    self.smoother.reset()
                    self.prev_xy = None
            else:
                self.lock_started = None
            return False

        # -- engaged: following the hand --
        if not (obs.present and obs.matches_target):
            self._return_to_ready()
            return False

        x, y, p, rot, scale = self.smoother.update(
            *obs.palm_xy_norm, obs.pinch_norm, obs.rotation_rad, obs.hand_scale
        )
        if self.prev_xy is not None and self.prev_t is not None:
            speed = mapping.hand_speed(self.prev_xy, (x, y), now - self.prev_t)
            if speed > mapping.RAPID_MOVE_THRESHOLD:
                self._return_to_ready()
                return False
        self.prev_xy, self.prev_t = (x, y), now

        fwd = hand_scale_to_forward(scale)
        lat = hand_to_lateral(x)
        hgt, pitch = hand_to_height_and_tilt(y)
        j6 = hand_to_joint6(rot)
        grip = hand_to_gripper(p)
        reached = self.robot.update_arm_target(fwd, lat, hgt, pitch, j6, grip)

        self._fwd, self._lat, self._hgt = fwd, lat, hgt  # stashed for HUD only
        self._pitch, self._j6, self._grip = pitch, j6, grip
        self._reached = reached
        return True

    def _draw_gate_guide(self, frame, obs, now: float) -> None:
        if not self.robot.connected or self.engaged:
            return
        if self.lock_started is not None:
            progress = min(1.0, (now - self.lock_started) / mapping.LOCK_IN_SECONDS)
            color = (0, 255, 255)
        else:
            progress = None
            color = (0, 200, 0)
        draw_engage_guide(frame, ZONE_CENTER_PX, ZONE_RADIUS_PX, color, progress)

    def _draw_buttons(self, frame) -> None:
        status_color = (0, 200, 0) if self.robot.connected else (60, 60, 60)
        zero_color = (40, 40, 40) if self.robot.connected else (180, 105, 0)
        colors = {
            "ENABLE": status_color, "DISABLE": (60, 60, 60),
            "E-STOP": (0, 0, 220), "ZERO": zero_color,
        }
        for name, (x0, y0, x1, y1) in BUTTONS.items():
            cv2.rectangle(frame, (x0, y0), (x1, y1), colors[name], -1)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), 1)
            cv2.putText(frame, name, (x0 + 8, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2, cv2.LINE_AA)
        if not self.robot.connected:
            x0, y0, x1, y1 = BUTTONS["ZERO"]
            cv2.putText(frame, "only if arm is physically at home!", (x0 - 40, y1 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 165, 255), 1, cv2.LINE_AA)

    def _state_str(self) -> str:
        if not self.robot.connected:
            return "DISABLED"
        if self.engaged:
            return "TRACKING"
        if self.lock_started is not None:
            return "READY (hold still to unlock...)"
        return f"READY (put {self.settings.want_handedness.lower()} hand in the circle)"

    def _draw_hud(self, frame, obs, has_target: bool, fps: float) -> None:
        if obs.present:
            tag = "OK" if obs.matches_target else "WRONG HAND"
            hand_str = f"YES ({obs.handedness} {obs.handedness_score:.2f}) [{tag}]"
        else:
            hand_str = "no"
        lines = [
            f"FPS: {fps:4.1f}   hand: {hand_str}",
            f"state: {self._state_str()}"
            + (f"   ERROR: {self.robot.last_error}" if self.robot.last_error else ""),
        ]
        if has_target:
            m2in = lambda m: m / 0.0254  # noqa: E731 - matches box_editor.py's units
            reach_tag = "" if self._reached else "  [TARGET UNREACHABLE]"
            lines.append(
                f"fwd={m2in(self._fwd):+.1f}in lat={m2in(self._lat):+.1f}in "
                f"hgt={m2in(self._hgt):+.1f}in pitch={self._pitch:+.3f} "
                f"joint6={self._j6:+.3f} grip={self._grip:+.3f}{reach_tag}"
            )
        for i, text in enumerate(lines):
            y = FRAME_H - 15 - (len(lines) - 1 - i) * 22
            cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1, cv2.LINE_AA)

    def _handle_action(self) -> None:
        action, self.pending_action = self.pending_action, None
        if action == "ENABLE":
            ok = self.robot.enable()
            self._reset_gate()
            if not ok:
                print(f"[enable] failed: {self.robot.last_error}")
        elif action == "DISABLE":
            self.robot.disable()
            self._reset_gate()
        elif action == "E-STOP":
            self.robot.estop()
            self._reset_gate()
        elif action == "ZERO":
            ok = self.robot.zero()
            if not ok:
                print(f"[zero] failed: {self.robot.last_error}")

    def run(self) -> None:
        t_last = time.monotonic()
        fps = 0.0
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    print("[camera] frame read failed, stopping")
                    break
                frame = cv2.flip(frame, 1)  # mirror, per requested X-axis mapping

                obs = self.tracker.process(frame, want_handedness=self.settings.want_handedness)
                draw_landmarks(frame, obs)

                now = time.monotonic()  # single timestamp, reused for both fps and control logic
                fps = 1.0 / max(now - t_last, 1e-6)
                t_last = now

                has_target = self._update_control(obs, now)
                self._draw_gate_guide(frame, obs, now)

                self._draw_buttons(frame)
                self._draw_hud(frame, obs, has_target, fps)
                self.settings.draw(frame)
                self.box_editor.draw(frame)
                cv2.imshow(WINDOW, frame)

                self._handle_action()

                key = cv2.waitKey(1) & 0xFF
                try:
                    window_closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                except cv2.error:
                    window_closed = True  # window handle already gone
                if key == ord("q") or window_closed:
                    break
                if key == ord(" "):
                    self.robot.estop()
                    self._reset_gate()
        finally:
            self.robot.disable()
            self.tracker.close()
            self.cap.release()
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0, help="cv2 VideoCapture index")
    args = parser.parse_args()

    try:
        App(args.camera).run()
    except RuntimeError as e:
        print(f"[fatal] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
