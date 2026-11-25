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
  - hand depth              -> forward reach within the box (hand size,
                               continuously corrected by a monocular depth
                               model - see depth_estimation.py)
  - hand rotation           -> joint6 (wrist roll, not part of the box)
  - thumb-index pinch       -> gripper
joint1 (base yaw) and the free wrist joints 4/5 are solved automatically
from the above - see robot_control.update_arm_target().

Top-right icon row: gear (settings), cube (box editor), floppy (presets), and
the DEPTH box, which overlays the colorized depth map on the video.

Easter eggs (either works from READY or TRACKING, and drops the engage gate
afterward - see App._update_gesture_egg/_advance_shake and
_update_rock_egg/_advance_dance):
  - Hold up a middle finger (others curled) for a second and the arm returns
    to ready, shakes its wrist side to side like shaking its head "no", and
    returns to ready again.
  - Hold up "rock on" (thumb + pinky extended, others curled) for a second
    and the arm returns to ready, does a scripted little dance - the whole
    arm swaying side to side plus a gentle wrist counter-sway and hand
    ease, all direct joint moves (see mapping.dance_targets()), never
    Cartesian IK - and returns to ready again.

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

Keys: 'f' toggles fullscreen, 'q' quits (disables the arm first), space bar
is E-STOP. The hand-scale -> forward-reach depth mapping self-calibrates
on every engage (see mapping.hand_scale_to_forward) - no key for this.
"""
from __future__ import annotations

import argparse
import collections
import functools
import math
import sys
import threading
import time

import cv2
import numpy as np

import mapping
from box_editor import BoxEditor
from camera import LatestFrameGrabber
from depth_estimation import DepthEstimator
from depth_panel import DepthToggle
from display_utils import get_screen_resolution
from hand_tracking import HandTracker, draw_engage_guide, draw_landmarks
from presets import PresetsPanel
from mapping import (
    OneEuroFilter, hand_scale_to_forward, hand_to_gripper,
    hand_to_height_and_tilt, hand_to_joint6, hand_to_lateral,
)
from robot_control import RobotHandle, JOINT1_IDX, JOINT6_IDX
from settings_panel import SettingsPanel, display_hand_label
from ui_layout import BASE_BORDER_THICKNESS, BASE_STRIPE_WIDTH, SAFE_MARGIN, outlined_text

WINDOW = "reBot Arm - Hand Teleop"

# Design-baseline resolution every pixel constant below (buttons, fonts,
# border thickness, and every sub-panel's own layout) was originally sized
# for. App.__init__ negotiates the *actual* capture resolution with the
# camera (ideally matching the real display, so fullscreen doesn't have to
# stretch/blur a small buffer up) and derives self.ui_scale = actual/base
# from it; every place that used to reference a fixed pixel number now
# multiplies by self.ui_scale instead.
BASE_W, BASE_H = 960, 540


def point_in_box(px, py, box) -> bool:
    x0, y0, x1, y1 = box
    return x0 <= px <= x1 and y0 <= py <= y1


# Caution-tape border thickness/stripe width now live in ui_layout.py,
# alongside SAFE_MARGIN - the other UI modules (settings_panel.py,
# box_editor.py, presets.py) need to know how much edge space the border
# eats up too, to keep their own icons/panels from rendering under it.
_CAUTION_YELLOW = (0, 210, 255)  # BGR
_CAUTION_BLACK = (0, 0, 0)


def _stripe_pattern(ys: np.ndarray, xs: np.ndarray, stripe_width: int) -> np.ndarray:
    diag = (xs + ys) // stripe_width
    out = np.empty((*diag.shape, 3), dtype=np.uint8)
    out[diag % 2 == 0] = _CAUTION_YELLOW
    out[diag % 2 != 0] = _CAUTION_BLACK
    return out


@functools.lru_cache(maxsize=32)
def _caution_patch(x0: int, y0: int, x1: int, y1: int, stripe_width: int) -> np.ndarray:
    """The stripe pattern for one rect, computed once per (rect, stripe
    width) and reused every frame - the geometry only changes on a window
    resize. (Rebuilding it with np.mgrid every frame was a measurable slice
    of the main loop's time, i.e. added camera-to-arm latency.)"""
    yy, xx = np.mgrid[y0:y1, x0:x1]
    patch = _stripe_pattern(yy, xx, stripe_width)
    patch.setflags(write=False)
    return patch


def _fill_caution_rect(frame: np.ndarray, x0: int, y0: int, x1: int, y1: int, stripe_width: int) -> None:
    """Fills frame[y0:y1, x0:x1] with a diagonal black/yellow hazard-stripe
    pattern, in place. Vectorized (numpy) rather than per-pixel Python -
    this runs every frame, so it needs to be cheap. Shared by the thin
    frame-edge border below and by App._compose_canvas's letterbox margins
    (the gap left over when the camera's aspect ratio doesn't exactly match
    the window's) - same look either way, instead of a bare/white gap."""
    if y1 <= y0 or x1 <= x0:
        return
    frame[y0:y1, x0:x1] = _caution_patch(x0, y0, x1, y1, stripe_width)


def draw_caution_border(frame: np.ndarray, thickness: int, stripe_width: int) -> None:
    """Draws a diagonal black/yellow hazard-stripe border around the full
    frame edge, in place."""
    h, w = frame.shape[:2]
    t = thickness
    _fill_caution_rect(frame, 0, 0, w, t, stripe_width)
    _fill_caution_rect(frame, 0, h - t, w, h, stripe_width)
    _fill_caution_rect(frame, 0, 0, t, h, stripe_width)
    _fill_caution_rect(frame, w - t, 0, w, h, stripe_width)


class TrackingWorker:
    """Runs HandTracker.process on its own thread, one frame at a time, so
    tracking frame k overlaps drawing frame k-1 (see App.run's pipelined
    mode). submit() then wait() strictly alternate."""

    def __init__(self, tracker: HandTracker):
        self._tracker = tracker
        self._cv = threading.Condition()
        self._job = None
        self._result = None
        self._pending = False
        self._error: BaseException | None = None
        threading.Thread(target=self._loop, name="tracking", daemon=True).start()

    def submit(self, frame, want_handedness, follow) -> None:
        with self._cv:
            self._job = (frame, want_handedness, follow)
            self._pending = True
            self._cv.notify_all()

    def wait(self):
        """Result of the last submit() (None if nothing was submitted)."""
        with self._cv:
            if not self._pending and self._result is None:
                return None
            self._cv.wait_for(lambda: not self._pending)
            if self._error is not None:
                err, self._error = self._error, None
                raise err
            res, self._result = self._result, None
            return res

    def _loop(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._job is not None)
                frame, want, follow = self._job
                self._job = None
            try:
                res = self._tracker.process(frame, want_handedness=want, follow=follow)
                err = None
            except BaseException as e:  # noqa: BLE001 - re-raised on the main thread
                res, err = None, e
            with self._cv:
                self._result, self._error, self._pending = res, err, False
                self._cv.notify_all()


class App:
    def __init__(self, camera_index: int, hand_model: str | None = None):
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera index {camera_index}. "
                "Plug in a USB webcam and check `ls /dev/video*`, "
                "or pass a different --camera index."
            )
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        # Ask for the configured rate (60 by default); a camera that can't do
        # it just delivers its own max (the Brio 100 here: 30).
        self.cap.set(cv2.CAP_PROP_FPS, mapping.CAMERA_FPS)
        # Two driver buffers, not one: with a single V4L2 buffer every frame
        # that arrives while it's being dequeued is dropped, which measured
        # as exactly HALF the camera's rate (15 fps from a 30 fps webcam).
        # Staleness isn't a concern either way - camera.LatestFrameGrabber
        # reads continuously in its own thread and always serves the newest
        # frame.
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

        # Request capture at the real display's resolution - a webcam that
        # actually supports it gives hand-tracking more detail to work with.
        # Webcams commonly can't do arbitrary sizes and silently clamp to
        # their nearest supported mode, so read back what we *actually* got
        # from a real frame rather than trusting the request. Note this is
        # now decoupled from the *render* size (self.frame_w/frame_h,
        # below): the camera capture can be whatever the camera supports,
        # because every frame gets fit into a canvas sized to the window's
        # actual current size (see _compose_canvas) rather than assuming
        # the two match.
        screen_w, screen_h = get_screen_resolution()
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, screen_w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, screen_h)
        ok, probe_frame = self.cap.read()
        if ok and probe_frame is not None:
            cap_h, cap_w = probe_frame.shape[:2]
        else:
            cap_w, cap_h = BASE_W, BASE_H  # camera not ready yet - fall back

        # From here on the camera is read by a background thread that always
        # yields the newest frame (see camera.py) - run() never touches
        # self.cap directly again.
        self.grabber = LatestFrameGrabber(self.cap)

        self.fullscreen = False
        self._video_rect = (0, 0, cap_w, cap_h)  # (x_off, y_off, w, h) of the video within the canvas; _compose_canvas keeps this current
        # WINDOW_NORMAL: resizable (also required for the WND_PROP_FULLSCREEN
        # toggle below to work - AUTOSIZE locks the window to the image
        # size). WINDOW_GUI_NORMAL: the Qt backend's default adds its own
        # toolbar/statusbar chrome below the image, which read as a "large
        # white border" - this strips that back to a plain window, like the
        # GTK backend's default look. WINDOW_FREERATIO: also Qt-specific -
        # its default (KEEPRATIO) letterboxes the image itself with the Qt
        # widget's own (light-colored) background whenever the Mat we hand
        # imshow isn't exactly the window's pixel size; _compose_canvas
        # always hands it a Mat that already *is* exactly that size, but
        # this makes sure Qt never tries to double up on that letterboxing
        # (or fight it) on its own.
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL | cv2.WINDOW_FREERATIO)
        cv2.resizeWindow(WINDOW, cap_w, cap_h)
        cv2.setMouseCallback(WINDOW, self._on_mouse)

        # Give the window manager a moment to apply the requested geometry,
        # then read back what it actually granted - decorations/tiling can
        # differ from the request. This getWindowImageRect() call is also
        # exactly the mechanism that keeps everything right through every
        # later manual resize or fullscreen toggle: run()'s loop repeats it
        # every frame and re-derives all UI geometry from whatever it
        # reports, so there's nothing fullscreen-specific left to get wrong.
        cv2.waitKey(1)
        _, _, win_w, win_h = cv2.getWindowImageRect(WINDOW)
        if win_w <= 0 or win_h <= 0:
            win_w, win_h = cap_w, cap_h

        # Panels compute their own layout from whatever render size they're
        # given; _apply_render_size (called just below, and again every
        # frame the window's actual size changes) is what keeps them - and
        # the buttons/HUD/border below - matching it exactly.
        self.settings = SettingsPanel(win_w, win_h)
        self.box_editor = BoxEditor(win_w, win_h)
        self.presets = PresetsPanel(win_w, win_h, right_edge_x=self.box_editor.icon_box[0])
        self.depth_toggle = DepthToggle(win_w, win_h, right_edge_x=self.presets.icon_box[0])
        self.frame_w = self.frame_h = None  # force _apply_render_size's change-check to run once
        self._apply_render_size(win_w, win_h)

        # num_hands=1: we only ever act on one hand's data. 2 was for the
        # "is this a detection failure or a wrong-hand-label failure"
        # debugging phase (see hand_tracking.HandObservation.matches_target)
        # - that's served its purpose, and running 2-hand landmark inference
        # every frame costs real latency for a debug view we don't need
        # day-to-day. A single wrong hand in frame still reports correctly
        # (matches_target=False) with num_hands=1; you just can't see both
        # hands debugged at once anymore.
        self.tracker = HandTracker(num_hands=1, backend=hand_model or mapping.HAND_MODEL)
        # Pipelined tracking (mapping.PIPELINE_TRACKING): decided once the
        # camera's real frame rate is known - see run().
        self._track_worker: TrackingWorker | None = None
        self._pipeline_decided = mapping.PIPELINE_TRACKING in ("on", "off")
        self._held = None                  # (frame, t_frame) waiting for its tracking result
        self._cam_t0, self._cam_n = None, 0
        # Monocular depth model: loads (and, on a machine that skipped
        # install.sh, downloads) in its own thread right now, so the window
        # is up immediately and depth simply starts contributing once ready.
        self.depth = DepthEstimator()
        self._depth_last_t = 0.0           # newest depth result already consumed
        self._depth_n0: float | None = None  # hand pop-out ratio at engage time (see _update_depth_bias)
        self._lock_depth_n: list[float] = []
        self._depth_bias = 0.0             # ln-inverse-depth correction to hand size, from the depth map
        self._depth_bias_applied = 0.0     # ... after a short low-pass, so 5 Hz depth updates don't step the arm
        self._depth_fresh_t = 0.0
        self._lnrho_hist: collections.deque = collections.deque(maxlen=90)  # (t, filtered ln hand_scale)
        self._prev_frame_t: float | None = None
        # palm facing (HUD only now - palm orientation no longer gates
        # anything; see hand_tracking's orientation-invariant geometry) and
        # the last twist reading taken while the hand axis was in view.
        self._facing = 1.0
        self._last_good_rot = 0.0
        self._legend = cv2.applyColorMap(np.linspace(255, 0, 120, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)
        self.smoother = OneEuroFilter(mapping.FILTER_MIN_CUTOFF_HZ, mapping.FILTER_BETA)
        self.robot = RobotHandle(
            ready_forward_offset=mapping.READY_FORWARD_OFFSET,
            ready_raise_offset=mapping.READY_RAISE_OFFSET,
        )
        # No-op by default (the box is the hardcoded "good" preset); with
        # mapping.CENTER_BOX_ON_READY_POSE it centres the box on the ready pose.
        mapping.init_box_defaults(self.robot.ready_pose)

        # engage-gate state
        self.engaged = False
        self.lock_started: float | None = None
        self.prev_xy: tuple[float, float] | None = None
        self.prev_t: float | None = None
        # brief-dropout tolerance while engaged - see mapping.
        # TRACKING_LOSS_GRACE_SECONDS/RAPID_MOVE_CONFIRM_SECONDS and
        # _update_control for how these two are used.
        self.hand_lost_since: float | None = None
        self.rapid_move_since: float | None = None
        # depth (hand-scale -> forward reach) auto-origin: accumulated
        # while the hand holds in the lock zone, resolved into
        # self._scale_origin the moment the lock-in completes - see
        # _update_control and mapping.hand_scale_to_forward.
        self._lock_scale_sum: float = 0.0
        self._lock_scale_n: int = 0
        self._scale_origin: float | None = None
        self._fwd = 0.0
        self._lat = 0.0
        self._hgt = 0.0
        self._pitch = 0.0
        self._j6 = 0.0
        self._grip = 0.0
        self._reached = True

        # "rude gesture" easter egg state - see _update_gesture_egg/_advance_shake
        self.gesture_hold_start: float | None = None
        self.shake_phase: str | None = None  # None | "return1" | "shaking" | "return2"
        self.shake_phase_start: float | None = None
        self.shake_cooldown_until: float = 0.0

        # "rock on" easter egg state - see _update_rock_egg/_advance_dance
        self.rock_hold_start: float | None = None
        self.dance_phase: str | None = None  # None | "return1" | "dancing" | "return2"
        self.dance_phase_start: float | None = None
        self.dance_cooldown_until: float = 0.0
        self._dance_joint1_center: float = 0.0  # read from the arm once the dance starts - see _advance_dance

        self.pending_action: str | None = None

    def _apply_render_size(self, w: int, h: int) -> None:
        """Recomputes every resolution-dependent piece of UI geometry
        (buttons, border, and every sub-panel's own layout) for a new
        render size w x h - the window's actual current client-area size,
        not the camera's capture size. Called once from __init__ and then
        again every frame run()'s getWindowImageRect() check finds the
        window's actual size has changed - covers manual resizing and
        fullscreen toggling with the same code path, since both just show
        up here as "the size changed"."""
        if (w, h) == (self.frame_w, self.frame_h):
            return
        self.frame_w, self.frame_h = w, h
        # How far everything below scales up from the design-baseline pixel
        # constants. min(), not the average/either alone, so a window whose
        # aspect ratio doesn't match the 16:9 design doesn't stretch the UI
        # non-uniformly - it just leaves a small unused margin on one axis.
        self.ui_scale = min(w / BASE_W, h / BASE_H)

        def s(*vals: float) -> tuple[int, ...]:
            """Scale one or more base-resolution pixel values by ui_scale."""
            scaled = tuple(int(round(v * self.ui_scale)) for v in vals)
            return scaled[0] if len(vals) == 1 else scaled

        self._scale_px = s  # exposed for the drawing methods below

        # Anchored to SAFE_MARGIN (not a raw small margin) so the button
        # row's top/left edges clear the caution border instead of
        # rendering partly underneath it - same button size/gap as before
        # (140x40, 20px gaps), just shifted in from the corner.
        btn_w, btn_h, btn_gap = 140, 40, 20
        self.buttons = {}
        bx = SAFE_MARGIN
        for name in ("ENABLE", "DISABLE", "E-STOP", "ZERO"):
            self.buttons[name] = s(bx, SAFE_MARGIN, bx + btn_w, SAFE_MARGIN + btn_h)
            bx += btn_w + btn_gap

        self.border_thickness = max(1, s(BASE_BORDER_THICKNESS))
        self.stripe_width = max(1, s(BASE_STRIPE_WIDTH))

        self.settings.resize(w, h)
        self.box_editor.resize(w, h)
        self.presets.resize(w, h, right_edge_x=self.box_editor.icon_box[0])
        self.depth_toggle.resize(w, h, right_edge_x=self.presets.icon_box[0])

    def _toggle_fullscreen(self) -> None:
        self.fullscreen = not self.fullscreen
        cv2.setWindowProperty(
            WINDOW, cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL,
        )

    def _on_mouse(self, event, x, y, flags, userdata) -> None:
        # Only one of these three ever open at once - their geometry isn't
        # guaranteed non-overlapping otherwise (found live: settings' panel
        # can grow tall enough to run into box_editor's bottom-anchored
        # one). Icon clicks are checked *before* delegating to whichever
        # panel is currently open: each panel's own handle_mouse treats any
        # click outside its own panel_box (while open) as "close me, and
        # consume the click" - if we delegated in a fixed settings -> box_
        # editor -> presets order like a plain click, clicking a
        # *different* panel's icon while one is open would just get eaten
        # by the open one's own close-on-outside-click logic, and only
        # close it rather than switching straight to the one just clicked
        # (would've taken two clicks: one to close, one to actually open).
        if self.depth_toggle.handle_mouse(event, x, y):  # a plain toggle - no panel to open/close
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            for panel in (self.settings, self.box_editor, self.presets):
                if point_in_box(x, y, panel.icon_box):
                    was_open = panel.open
                    self.settings.close()
                    self.box_editor.close()
                    self.presets.close()
                    if not was_open:
                        panel.handle_mouse(event, x, y)  # its own icon-click toggle logic opens it
                    return

        if self.settings.handle_mouse(event, x, y):
            return
        if self.box_editor.handle_mouse(event, x, y):
            return
        if self.presets.handle_mouse(event, x, y):
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for name, box in self.buttons.items():
            if point_in_box(x, y, box):
                self.pending_action = name

    def _reset_gate(self) -> None:
        self.engaged = False
        self.lock_started = None
        self.prev_xy = None
        self.prev_t = None
        self.hand_lost_since = None
        self.rapid_move_since = None
        self._lock_scale_sum = 0.0
        self._lock_scale_n = 0
        self._lock_depth_n = []
        self._depth_bias = self._depth_bias_applied = 0.0
        self._lnrho_hist.clear()
        self._prev_frame_t = None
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

    # -- monocular depth assist --------------------------------------------
    def _new_depth_result(self):
        """The newest depth result, once - None if there isn't one that
        hasn't already been consumed."""
        res = self.depth.latest()
        if res is None or res.t <= self._depth_last_t:
            return None
        self._depth_last_t = res.t
        return res

    def _update_depth_bias(self, t_frame: float, now: float) -> float:
        """Complementary filter between two depth cues, returning the
        ln-factor to apply to the (filtered) hand size.

        Hand size is smooth and fast (30 Hz) but only a proxy: it also moves
        with finger curl and wrist tilt. The depth map is an independent,
        slow (~5 Hz), noisier measurement of the hand's actual distance. Each
        new depth frame gives an inverse-depth ratio rho_d for the hand
        relative to engage time; the gap between that and the hand-size
        ratio rho_s *at the same instant* (looked up in a short history,
        since depth lags the camera) is how wrong hand size currently is.
        `bias` low-passes that gap (DEPTH_BIAS_GAIN per frame) and is added
        to ln(hand_size): hand size supplies the fast motion, depth trims
        its slow drift. rho_d comes from the pop-out ratio r = n/n0 as
        rho_d = u + r*(1-u): the hand's disparity is measured above the
        background's, and u = DEPTH_BG_RATIO is the assumed hand/background
        distance ratio that puts the background's own disparity back in.
        With no usable depth (disabled, not ready, stale, no engage
        reference) the correction relaxes back to zero rather than
        freezing at a stale value."""
        dt = 0.033 if self._prev_frame_t is None else min(max(t_frame - self._prev_frame_t, 1e-3), 0.2)
        self._prev_frame_t = t_frame
        cfg = mapping
        if cfg.DEPTH_ASSIST and self._depth_n0 and self._scale_origin:
            res = self._new_depth_result()
            if res is not None and res.valid and len(self._lnrho_hist) >= 2:
                ts, vals = zip(*self._lnrho_hist)
                if ts[0] <= res.t <= ts[-1] + 0.1:
                    u = cfg.DEPTH_BG_RATIO
                    rho_d = u + (res.n / self._depth_n0) * (1.0 - u)
                    ln_s = float(np.interp(res.t, ts, vals)) - math.log(self._scale_origin)
                    gap = math.log(max(rho_d, 0.05)) - ln_s
                    if abs(gap) < 2.0 * cfg.DEPTH_MAX_BIAS:  # wild disagreement = bad depth frame, ignore
                        self._depth_bias += cfg.DEPTH_BIAS_GAIN * (gap - self._depth_bias)
                        self._depth_bias = max(-cfg.DEPTH_MAX_BIAS, min(cfg.DEPTH_MAX_BIAS, self._depth_bias))
                        self._depth_fresh_t = now
            if now - self._depth_fresh_t > cfg.DEPTH_STALE_S:
                self._depth_bias *= math.exp(-dt / 1.0)
        else:
            self._depth_bias *= math.exp(-dt / 0.5)
        self._depth_bias_applied += (self._depth_bias - self._depth_bias_applied) * (1.0 - math.exp(-dt / 0.25))
        return self._depth_bias_applied

    def _depth_status(self) -> str:
        if not mapping.DEPTH_ASSIST:
            return "depth assist: off"
        if not self.depth.ready:
            return self.depth.status
        res = self.depth.latest()
        ms = f" {res.infer_ms:.0f}ms" if res is not None else ""
        if self.engaged:
            return (f"depth: bias {self._depth_bias_applied:+.2f}{ms}" if self._depth_n0
                    else f"depth: no engage ref (hand size only){ms}")
        return f"{self.depth.status}{ms}"

    def _apply_depth_overlay(self, frame: np.ndarray, res) -> None:
        """Blends the colorized depth map over the video (in place). Done on
        the full-res frame, before the skeleton is drawn, so the landmarks
        stay on top."""
        h, w = frame.shape[:2]
        vis = cv2.resize(res.vis, (w, h), interpolation=cv2.INTER_LINEAR)
        a = mapping.DEPTH_OVERLAY_ALPHA
        cv2.addWeighted(vis, a, frame, 1.0 - a, 0, dst=frame)
        if res.hand_xy is not None:  # where the depth sample is taken from
            c = (int(res.hand_xy[0] * w), int(res.hand_xy[1] * h))
            cv2.circle(frame, c, max(6, h // 60), (255, 255, 255), 2, cv2.LINE_AA)

    def _draw_depth_legend(self, canvas: np.ndarray) -> None:
        x_off, y_off, vid_w, vid_h = self._video_rect
        s = self._scale_px
        bw, bh = s(14), s(120)
        x1 = x_off + vid_w - s(SAFE_MARGIN) - s(30)
        y0 = y_off + vid_h // 2 - bh // 2
        canvas[y0:y0 + bh, x1:x1 + bw] = cv2.resize(self._legend, (bw, bh), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(canvas, (x1, y0), (x1 + bw, y0 + bh), (255, 255, 255), 1)
        for label, y in (("near", y0 - s(6)), ("far", y0 + bh + s(14))):
            cv2.putText(canvas, label, (x1 - s(6), y), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * self.ui_scale,
                        (255, 255, 255), max(1, s(1)), cv2.LINE_AA)

    # -- per-frame engage-gate / tracking logic --------------------------
    def _update_control(self, obs, now: float, t_frame: float) -> bool:
        """Returns True if a fresh tracking update was applied this frame
        (values are stashed on self._fwd/_lat/_hgt/_pitch/_j6/_grip for the HUD).
        `t_frame` is the camera frame's capture timestamp - what the filters
        run on - while `now` drives the gate/grace timers."""
        if not self.robot.connected:
            return False

        if obs.present and obs.matches_target:  # smoothed so one noisy frame can't flip the gate
            self._facing += 0.4 * (obs.palm_facing - self._facing)

        if not self.engaged:
            in_zone = (
                obs.present and obs.matches_target
                and mapping.in_lock_zone(*obs.wrist_xy_norm)
            )
            if in_zone:
                if self.lock_started is None:
                    self.lock_started = now
                    self._lock_scale_sum = 0.0
                    self._lock_scale_n = 0
                    self._lock_depth_n = []
                res = self._new_depth_result()
                if res is not None and res.valid and res.t >= self.lock_started:
                    self._lock_depth_n.append(res.n)
                # Accumulate hand_scale for the whole hold, not just its
                # last frame, so a single noisy landmark reading right at
                # the 3s mark can't skew the auto-calibrated origin below.
                self._lock_scale_sum += obs.hand_scale
                self._lock_scale_n += 1
                elapsed = now - self.lock_started
                if elapsed >= mapping.LOCK_IN_SECONDS:
                    self.engaged = True
                    self.lock_started = None
                    self._last_good_rot = obs.rotation_rad
                    self.smoother.reset()
                    self.prev_xy = None
                    # Auto-calibrated depth origin (see mapping.
                    # hand_scale_to_forward): whatever hand_scale averaged
                    # while this user held their hand still to engage
                    # becomes their own personal "neutral reach" point -
                    # self-adjusts for hand size/camera distance with no
                    # manual calibration step.
                    self._scale_origin = self._lock_scale_sum / self._lock_scale_n
                    # Same idea for the depth map: the hand's pop-out ratio
                    # while holding still becomes the "1.0" the depth
                    # correction is measured against. Needs a couple of
                    # samples, else depth assist sits this engage out.
                    self._depth_n0 = (
                        float(np.median(self._lock_depth_n)) if len(self._lock_depth_n) >= 2 else None
                    )
                    self._depth_bias = self._depth_bias_applied = 0.0
                    self._lnrho_hist.clear()
                    self._prev_frame_t = None
            else:
                self.lock_started = None
            return False

        # -- engaged: following the hand --
        # Palm orientation deliberately does NOT gate tracking: position,
        # depth and pinch are orientation-invariant (hand_tracking.process),
        # so turning the palm away just keeps following the hand.
        if not (obs.present and obs.matches_target):
            # Don't instantly bail to READY on a single dropped/mislabeled
            # frame - MediaPipe misses a frame here and there (motion blur,
            # a finger occluding the palm, a borderline handedness flicker)
            # even when the user's hand never left the frame. Hold the arm
            # at its last commanded target through a short grace window;
            # only treat it as a real loss - and pay the full re-lock -
            # once the gap outlasts TRACKING_LOSS_GRACE_SECONDS.
            if self.hand_lost_since is None:
                self.hand_lost_since = now
            elif now - self.hand_lost_since >= mapping.TRACKING_LOSS_GRACE_SECONDS:
                self._return_to_ready()
            return False
        if self.hand_lost_since is not None:
            # Hand's back within the grace window. prev_xy/prev_t are stale
            # from before the gap - comparing against them would measure
            # "speed" across however long the hand was gone (including
            # legitimate motion while briefly occluded) and could trip the
            # rapid-move safety check below on nothing but the dropout
            # itself. Just re-anchor and resume, rather than treating the
            # gap as a move.
            self.hand_lost_since = None
            self.prev_xy, self.prev_t = None, None

        # One Euro filter on (x, y, pinch, rotation, ln(scale)) - depth in
        # log space so a given relative size change filters the same near or far.
        # Twist: only trusted while the hand's axis lies mostly in the image
        # plane; with the fingers pointing at the camera the in-plane angle
        # is noise, so the last good reading is held (no spin, no snap).
        if obs.rotation_conf >= mapping.ROTATION_MIN_CONF:
            self._last_good_rot = obs.rotation_rad
        x, y, p, rot, log_scale = self.smoother.update(
            t_frame, *obs.wrist_xy_norm, obs.pinch_norm, self._last_good_rot,  # the wrist drives position
            math.log(max(obs.hand_scale, 1e-6)),
        )
        self._lnrho_hist.append((t_frame, log_scale))
        scale = math.exp(log_scale + self._update_depth_bias(t_frame, now))
        if self.prev_xy is not None and self.prev_t is not None:
            speed = mapping.hand_speed(self.prev_xy, (x, y), t_frame - self.prev_t)
            if speed > mapping.RAPID_MOVE_THRESHOLD:
                # Same reasoning as the loss grace period above: a single
                # noisy landmark frame can spike the smoothed position
                # enough to look like a fast move for one tick. Require the
                # overspeed to persist before treating it as a real rapid
                # motion worth an e-stop-adjacent reset - meanwhile hold
                # position (prev_xy/prev_t stay anchored to the last good
                # sample, so a sustained fast move still confirms quickly
                # rather than resetting the clock every frame).
                if self.rapid_move_since is None:
                    self.rapid_move_since = now
                elif now - self.rapid_move_since >= mapping.RAPID_MOVE_CONFIRM_SECONDS:
                    self._return_to_ready()
                return False
            self.rapid_move_since = None
        self.prev_xy, self.prev_t = (x, y), t_frame

        fwd = hand_scale_to_forward(scale, self._scale_origin)
        lat = hand_to_lateral(x)
        hgt, pitch = hand_to_height_and_tilt(y)
        j6 = hand_to_joint6(rot)
        grip = hand_to_gripper(p)
        reached = self.robot.update_arm_target(fwd, lat, hgt, pitch, j6, grip)

        self._fwd, self._lat, self._hgt = fwd, lat, hgt  # stashed for HUD only
        self._pitch, self._j6, self._grip = pitch, j6, grip
        self._reached = reached
        return True

    # -- "rude gesture" easter egg ---------------------------------------
    def _update_gesture_egg(self, obs, now: float) -> bool:
        """Sustained "middle finger" gesture -> the arm returns to ready,
        shakes its wrist (joint6) side to side like shaking its head "no",
        then returns to ready again. Works from either READY or TRACKING
        (dropping the engage gate, same as any other return-to-ready - the
        hand has to be re-presented in the lock zone afterward), takes over
        the arm entirely while active, and won't re-trigger for
        SHAKE_COOLDOWN_SECONDS after finishing. Returns True while it owns
        control this frame, telling run() to skip _update_control."""
        if not self.robot.connected:
            self.gesture_hold_start = None
            self.shake_phase = None
            return False

        if self.shake_phase is not None:
            self._advance_shake(now)
            return True

        if now < self.shake_cooldown_until:
            return False

        gesture_now = obs.present and obs.matches_target and obs.rude_gesture
        if not gesture_now:
            self.gesture_hold_start = None
            return False
        if self.gesture_hold_start is None:
            self.gesture_hold_start = now
        if now - self.gesture_hold_start < mapping.GESTURE_HOLD_SECONDS:
            return False  # held, but not long enough yet - no control action

        self.gesture_hold_start = None
        self._reset_gate()
        self.robot.move_to_ready(duration=mapping.SHAKE_RETURN_DURATION)
        self.shake_phase = "return1"
        self.shake_phase_start = now
        return True

    def _advance_shake(self, now: float) -> None:
        """One tick of whichever shake phase is active. joint6 is chosen
        deliberately over joint1 (base yaw): it's already part of the
        codebase's established direct-override pattern (update_arm_target
        does the same thing every frame for the planar-keeping joint5/6
        override), with a known-safe center (0.0, same as the ready pose's
        own orientation) and no dependency on reading back an IK solve
        that might not have landed yet - unlike joint1, which the app
        deliberately stopped commanding directly (see mapping.py's
        docstring) after exactly this class of drift/race issue."""
        elapsed = now - self.shake_phase_start
        if self.shake_phase == "return1":
            if elapsed >= mapping.SHAKE_RETURN_DURATION:
                self.shake_phase, self.shake_phase_start = "shaking", now
            return

        if self.shake_phase == "shaking":
            shake_duration = mapping.SHAKE_CYCLES * mapping.SHAKE_PERIOD_SECONDS
            if elapsed >= shake_duration:
                self.robot.update_joint_targets({JOINT6_IDX: 0.0}, gripper=0.0)
                self.robot.move_to_ready(duration=mapping.SHAKE_RETURN_DURATION)
                self.shake_phase, self.shake_phase_start = "return2", now
                return
            j6 = mapping.SHAKE_AMPLITUDE_RAD * np.sin(2 * np.pi * elapsed / mapping.SHAKE_PERIOD_SECONDS)
            self.robot.update_joint_targets({JOINT6_IDX: float(j6)}, gripper=0.0)
            return

        if self.shake_phase == "return2":
            if elapsed >= mapping.SHAKE_RETURN_DURATION:
                self.shake_phase, self.shake_phase_start = None, None
                self.shake_cooldown_until = now + mapping.SHAKE_COOLDOWN_SECONDS
            return

    # -- "rock on" easter egg --------------------------------------------
    def _update_rock_egg(self, obs, now: float) -> bool:
        """Sustained "rock on" gesture (thumb + pinky extended) -> the arm
        returns to ready, does a scripted little dance (see
        mapping.dance_targets()), then returns to ready again. Same
        shape/reasoning as _update_gesture_egg, just a different trigger
        and a dance instead of a shake - see that method's docstring for
        the parts that carry over unchanged (works from READY or TRACKING,
        drops the engage gate, cooldown against instant re-trigger)."""
        if not self.robot.connected:
            self.rock_hold_start = None
            self.dance_phase = None
            return False

        if self.dance_phase is not None:
            self._advance_dance(now)
            return True

        if now < self.dance_cooldown_until:
            return False

        gesture_now = obs.present and obs.matches_target and obs.rock_gesture
        if not gesture_now:
            self.rock_hold_start = None
            return False
        if self.rock_hold_start is None:
            self.rock_hold_start = now
        if now - self.rock_hold_start < mapping.ROCK_HOLD_SECONDS:
            return False

        self.rock_hold_start = None
        self._reset_gate()
        self.robot.move_to_ready(duration=mapping.DANCE_RETURN_DURATION)
        self.dance_phase = "return1"
        self.dance_phase_start = now
        return True

    def _advance_dance(self, now: float) -> None:
        """One tick of whichever dance phase is active. "dancing" drives
        the arm through mapping.dance_targets() via update_joint_targets()
        - pure joint-space, the same direct-override mechanism the shake
        gesture already uses reliably, never Cartesian IK - see
        mapping.py's dance-constants comment for why (two earlier,
        IK-based versions of this looked bad in practice)."""
        elapsed = now - self.dance_phase_start
        if self.dance_phase == "return1":
            if elapsed >= mapping.DANCE_RETURN_DURATION:
                # Read joint1's real ready-pose value now, not assumed to
                # be 0 - by this point move_to_ready()'s own duration
                # (passed as DANCE_RETURN_DURATION, matching this wait)
                # has elapsed, so its trajectory has actually finished.
                joint1_now = self.robot.current_joint_target(JOINT1_IDX)
                self._dance_joint1_center = joint1_now if joint1_now is not None else 0.0
                self.dance_phase, self.dance_phase_start = "dancing", now
            return

        if self.dance_phase == "dancing":
            dance_duration = mapping.DANCE_CYCLES * mapping.DANCE_PERIOD_SECONDS
            if elapsed >= dance_duration:
                # Nudge joint1/joint6 back toward center first (same
                # step-clamped path as every other frame) before the
                # closing move_to_ready() re-solves the full arm - mirrors
                # _advance_shake's finish for the same reason.
                self.robot.update_joint_targets(
                    {JOINT1_IDX: self._dance_joint1_center, JOINT6_IDX: 0.0}, gripper=0.0
                )
                self.robot.move_to_ready(duration=mapping.DANCE_RETURN_DURATION)
                self.dance_phase, self.dance_phase_start = "return2", now
                return
            j1, j6, grip = mapping.dance_targets(elapsed, self._dance_joint1_center)
            self.robot.update_joint_targets({JOINT1_IDX: j1, JOINT6_IDX: j6}, gripper=grip)
            return

        if self.dance_phase == "return2":
            if elapsed >= mapping.DANCE_RETURN_DURATION:
                self.dance_phase, self.dance_phase_start = None, None
                self.dance_cooldown_until = now + mapping.ROCK_COOLDOWN_SECONDS
            return

    def _draw_gate_guide(self, frame, obs, now: float) -> None:
        if not self.robot.connected or self.engaged or self.shake_phase is not None or self.dance_phase is not None:
            return
        if self.lock_started is not None:
            held = now - self.lock_started
            progress = min(1.0, held / mapping.LOCK_IN_SECONDS)
            seconds_left = max(0.0, mapping.LOCK_IN_SECONDS - held)
            color = (0, 255, 255)
            text = "HOLD STILL"
        else:
            progress = seconds_left = None
            color = (60, 255, 60)
            text = f"PLACE {self.settings.display_hand_label().upper()} HAND HERE"
        # mapping.LOCK_ZONE_CENTER/RADIUS are normalized to the *video*
        # content, not the canvas - anchor to self._video_rect (the video's
        # actual placement within the canvas, set by _compose_canvas) so
        # this still lines up with the hand's real on-screen position even
        # when a letterbox margin is present.
        x_off, y_off, vid_w, vid_h = self._video_rect
        center = (
            x_off + int(mapping.LOCK_ZONE_CENTER[0] * vid_w),
            y_off + int(mapping.LOCK_ZONE_CENTER[1] * vid_h),
        )
        radius = int(mapping.LOCK_ZONE_RADIUS * vid_h)
        draw_engage_guide(frame, center, radius, color, progress, text=text, seconds_left=seconds_left)

    def _draw_buttons(self, frame) -> None:
        status_color = (0, 200, 0) if self.robot.connected else (60, 60, 60)
        zero_color = (40, 40, 40) if self.robot.connected else (180, 105, 0)
        colors = {
            "ENABLE": status_color, "DISABLE": (60, 60, 60),
            "E-STOP": (0, 0, 220), "ZERO": zero_color,
        }
        thick = max(1, self._scale_px(2))
        for name, (x0, y0, x1, y1) in self.buttons.items():
            cv2.rectangle(frame, (x0, y0), (x1, y1), colors[name], -1)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), thick)
            cv2.putText(frame, name, (x0 + self._scale_px(8), y1 - self._scale_px(15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55 * self.ui_scale, (255, 255, 255),
                        thick, cv2.LINE_AA)
        if not self.robot.connected:
            x0, y0, x1, y1 = self.buttons["ZERO"]
            cv2.putText(frame, "only if arm is physically at home!",
                        (x0 - self._scale_px(40), y1 + self._scale_px(18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42 * self.ui_scale, (0, 165, 255),
                        max(1, self._scale_px(1)), cv2.LINE_AA)

    def _state_str(self, now: float) -> str:
        if not self.robot.connected:
            return "DISABLED"
        if self.shake_phase is not None:
            return "...NO. (rebuking rude gesture)"
        if self.gesture_hold_start is not None:
            held = now - self.gesture_hold_start
            return f"...really? hold still... {held:.1f}/{mapping.GESTURE_HOLD_SECONDS:.1f}s"
        if self.dance_phase is not None:
            return "\\o/ (dancing)"
        if self.rock_hold_start is not None:
            held = now - self.rock_hold_start
            return f"...rock on? hold still... {held:.1f}/{mapping.ROCK_HOLD_SECONDS:.1f}s"
        if self.engaged:
            if self.hand_lost_since is not None:
                return "TRACKING (hand lost, holding...)"
            if self.rapid_move_since is not None:
                return "TRACKING (fast move, holding...)"
            return "TRACKING"
        if self.lock_started is not None:
            return "READY (hold still to unlock...)"
        return f"READY (put {self.settings.display_hand_label().lower()} hand in the circle)"

    def _draw_hud(self, frame, obs, has_target: bool, fps: float, now: float) -> None:
        if obs.present:
            tag = "OK" if obs.matches_target else "WRONG HAND"
            # obs.handedness is MediaPipe's raw label - matches_target
            # above already compared it against want_handedness in that
            # same raw domain, but the *displayed* name needs
            # display_hand_label()'s swap, same as every other on-screen
            # hand name (see its docstring) - this was the one spot still
            # showing the raw value.
            hand_str = f"YES ({display_hand_label(obs.handedness)} {obs.handedness_score:.2f}) [{tag}]"
            # origin: the auto-calibrated depth "neutral point" from the
            # last engage - see mapping.hand_scale_to_forward - shown for
            # visibility, not something the user sets.
            origin_str = f" origin={self._scale_origin:.3f}" if self._scale_origin is not None else ""
            scale_str = f"   scale: {obs.hand_scale:.3f}{origin_str}   palm: {self._facing:.2f}"
        else:
            hand_str = "no"
            scale_str = ""
        lines = [
            f"FPS: {fps:4.1f}   model: {self.tracker.backend}   hand: {hand_str}{scale_str}",
            f"{self._depth_status()}   state: {self._state_str(now)}"
            + (f"   [{self.tracker.backend_note}]" if self.tracker.backend_note else "")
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
        row_h = self._scale_px(24)
        # Bottom/left margins are SAFE_MARGIN (clears the border), not a
        # raw small offset - same reasoning as the button row above.
        for i, text in enumerate(lines):
            y = self.frame_h - self._scale_px(SAFE_MARGIN) - (len(lines) - 1 - i) * row_h
            outlined_text(frame, text, (self._scale_px(SAFE_MARGIN), y),
                          0.5 * self.ui_scale, (0, 255, 255), max(1, self._scale_px(1)))

    def _compose_canvas(self, frame: np.ndarray) -> np.ndarray:
        """Fits `frame` (the camera capture, at its own native resolution)
        into a canvas exactly self.frame_w x self.frame_h - the window's
        actual current size - preserving the camera's aspect ratio via
        cv2.resize rather than letting OpenCV's own imshow scaling do it
        (that's what caused the original blur: a fixed small buffer
        stretched up to fill a much bigger window). Any letterbox margin
        left over, when the camera's aspect ratio doesn't exactly match the
        window's, gets the caution-tape pattern instead of a bare/white
        gap. Also updates self._video_rect, which _draw_gate_guide uses to
        keep the engage-zone circle aligned with the video content even
        when a margin is present."""
        win_w, win_h = self.frame_w, self.frame_h
        fh, fw = frame.shape[:2]
        scale = min(win_w / fw, win_h / fh)
        new_w = max(1, round(fw * scale))
        new_h = max(1, round(fh * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

        canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
        x_off = (win_w - new_w) // 2
        y_off = (win_h - new_h) // 2
        if y_off > 0:
            _fill_caution_rect(canvas, 0, 0, win_w, y_off, self.stripe_width)
            _fill_caution_rect(canvas, 0, y_off + new_h, win_w, win_h, self.stripe_width)
        if x_off > 0:
            _fill_caution_rect(canvas, 0, 0, x_off, win_h, self.stripe_width)
            _fill_caution_rect(canvas, x_off + new_w, 0, win_w, win_h, self.stripe_width)
        canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized

        self._video_rect = (x_off, y_off, new_w, new_h)
        return canvas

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
                ok, frame, t_frame = self.grabber.read(timeout=0.5)
                if not ok:
                    if self.grabber.failed:
                        print("[camera] frame read failed, stopping")
                        break
                    cv2.waitKey(1)  # keep the window responsive through a camera stall
                    continue
                frame = cv2.flip(frame, 1)  # mirror, per requested X-axis mapping

                if not self._pipeline_decided:
                    # auto: pipeline only when the camera is fast enough that
                    # tracking + drawing in series can't keep up with it
                    # (> ~45 fps); at 30 fps they fit in one frame time and
                    # pipelining would only add a frame of latency.
                    self._cam_n += 1
                    if self._cam_t0 is None:
                        self._cam_t0 = t_frame
                    elif t_frame - self._cam_t0 > 1.5:
                        cam_fps = (self._cam_n - 1) / (t_frame - self._cam_t0)
                        self._pipeline_decided = True
                        if cam_fps >= 45:
                            self._track_worker = TrackingWorker(self.tracker)
                        print(f"[app] camera {cam_fps:.0f} fps -> tracking "
                              f"{'pipelined' if self._track_worker else 'inline'}")
                elif mapping.PIPELINE_TRACKING == "on" and self._track_worker is None:
                    self._track_worker = TrackingWorker(self.tracker)

                if self._track_worker is not None:
                    # Pipelined: hand this frame to the tracking thread, and
                    # draw/control the *previous* frame with its (now
                    # finished) result - throughput = max(track, draw)
                    # instead of their sum, for one frame of latency.
                    prev_obs = self._track_worker.wait()
                    self._track_worker.submit(frame, self.settings.want_handedness, self.engaged)
                    held, self._held = self._held, (frame, t_frame)
                    if held is None or prev_obs is None:
                        cv2.waitKey(1)
                        continue
                    frame, t_frame = held
                    obs = prev_obs
                else:
                    obs = self.tracker.process(frame, want_handedness=self.settings.want_handedness,
                                               follow=self.engaged)

                # Depth model: hand it the newest frame whenever it's idle
                # (~5 Hz) - it runs entirely in its own thread. Done before
                # anything is drawn on `frame`.
                if (mapping.DEPTH_ASSIST or self.depth_toggle.on) and self.depth.wants_frame():
                    poly = None
                    if obs.present and obs.matches_target and obs.landmarks_px:
                        fh_, fw_ = frame.shape[:2]
                        poly = np.array([obs.landmarks_px[i] for i in (0, 1, 5, 9, 13, 17)], dtype=np.float32) / (fw_, fh_)
                    self.depth.submit(frame, t_frame, poly)
                depth_res = self.depth.latest() if self.depth_toggle.on else None
                if depth_res is not None:
                    self._apply_depth_overlay(frame, depth_res)
                draw_landmarks(frame, obs)

                now = time.monotonic()  # single timestamp, reused for both fps and control logic
                fps = 1.0 / max(now - t_last, 1e-6)
                t_last = now

                # The window's actual client-area size drives every piece of
                # UI geometry below - this one check is what makes manual
                # resizing *and* fullscreen toggling both just work, without
                # blur or a bare letterbox gap: whatever size the window
                # manager actually granted (the screen's size in fullscreen,
                # whatever the user dragged it to otherwise), draw at
                # exactly that size, every frame.
                try:
                    _, _, win_w, win_h = cv2.getWindowImageRect(WINDOW)
                except cv2.error:
                    win_w, win_h = self.frame_w, self.frame_h  # window handle already gone
                if win_w > 0 and win_h > 0:
                    self._apply_render_size(win_w, win_h)

                canvas = self._compose_canvas(frame)

                # The easter eggs get first look: while either owns the arm
                # (return-to-ready / shake-or-dance / return-to-ready),
                # normal tracking control must not also run this frame -
                # they'd fight over the same targets. `or`'s short-circuit
                # also keeps the two eggs mutually exclusive for free: if
                # _update_gesture_egg is mid-shake it returns True and
                # _update_rock_egg is never even called that frame (and
                # vice versa) - a gesture-shaped check for the *other*
                # trigger can't sneak in and start a second sequence on top
                # of one already running. has_target (drives the HUD's
                # fwd/lat/hgt/... line) deliberately stays False while
                # either egg is active - self._fwd/_lat/etc are stale
                # last-tracked values then, not what's actually happening
                # (a scripted shake/dance), so showing them would be
                # misleading rather than informative.
                gesture_active = self._update_gesture_egg(obs, now) or self._update_rock_egg(obs, now)
                has_target = False if gesture_active else self._update_control(obs, now, t_frame)
                self._draw_gate_guide(canvas, obs, now)

                self._draw_buttons(canvas)
                self.depth_toggle.draw(canvas, self.depth.status if not self.depth.ready or depth_res is None else "")
                if depth_res is not None:
                    self._draw_depth_legend(canvas)
                self._draw_hud(canvas, obs, has_target, fps, now)
                self.settings.draw(canvas)
                self.box_editor.draw(canvas)
                self.presets.draw(canvas)
                draw_caution_border(canvas, self.border_thickness, self.stripe_width)  # on top, frames the picture
                cv2.imshow(WINDOW, canvas)

                self._handle_action()

                key = cv2.waitKey(1) & 0xFF
                # Presets gets first look at every keystroke: while renaming
                # a preset, typed characters (very plausibly including 'q'
                # or a space) must not also quit the app / e-stop the arm.
                key_consumed_by_rename = self.presets.handle_key(key)

                try:
                    window_closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                except cv2.error:
                    window_closed = True  # window handle already gone
                if window_closed:
                    break
                if not key_consumed_by_rename:
                    if key == ord("q"):
                        break
                    if key == ord(" "):
                        self.robot.estop()
                        self._reset_gate()
                    if key == ord("f"):
                        self._toggle_fullscreen()
        finally:
            self.robot.disable()
            self.depth.close()
            self.tracker.close()
            self.grabber.release()
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0, help="cv2 VideoCapture index")
    parser.add_argument("--hand-model", choices=("auto", "wilor", "mediapipe"), default=None,
                        help="hand tracker: wilor (GPU 3D hand model), mediapipe (CPU), "
                             "auto = wilor if available (default: mapping.HAND_MODEL)")
    args = parser.parse_args()

    try:
        App(args.camera, args.hand_model).run()
    except RuntimeError as e:
        print(f"[fatal] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
