"""Gear-icon settings overlay for app.py.

Opened by clicking the small gear in the upper-right corner. Contains a
right/left hand selector and toggles/slider for the tunables that are
otherwise only reachable by editing mapping.py and restarting:

  - hand selector (Right / Left)
  - invert switches for lateral / height / depth / joint6 (and joint5 in legacy mode), and a Depth Assist on/off switch
  - a slider for how far open the gripper's "open" end maps to

Everything here mutates `mapping` module attributes directly at runtime
(and this instance's own `want_handedness`) - nothing is persisted to disk,
so settings reset to the mapping.py defaults on the next run.

All layout constants below are in BASE_W x BASE_H (app.py's design
baseline) pixel units; __init__ scales them by frame_w/frame_h (the *real*
capture resolution it's given) so this still looks right - not stretched
or tiny - at whatever resolution app.py actually negotiated with the
camera/display.
"""
from __future__ import annotations

import math

import cv2

import mapping
from ui_layout import ICON_GAP, ICON_LABEL_H, ICON_SIZE, SAFE_MARGIN, draw_icon_label, draw_icon_tile

BASE_W, BASE_H = 960, 540

GEAR_SIZE = ICON_SIZE  # same tile size as the other top-right icons (was 30)
# SAFE_MARGIN (not a raw small margin): clears app.py's caution-tape border
# instead of rendering partly underneath it.
GEAR_MARGIN = SAFE_MARGIN

PANEL_W = 250
ROW_H = 36
PANEL_TOP_PAD = 34  # room for the title before the first row
PANEL_BOTTOM_PAD = 14

TOGGLE_ROWS = [
    ("Invert Lateral", "INVERT_LATERAL"),
    ("Invert Height", "INVERT_HEIGHT"),
    ("Invert Depth", "INVERT_DEPTH"),
    ("Invert Joint 6", "INVERT_ROTATION"),
    ("Depth Assist", "DEPTH_ASSIST"),
]
if not mapping.FREE_WRIST:
    # joint5 is only a user-facing invert when it's slaved to joint1 (legacy
    # mode); with the free wrist it's solved by IK and has no sign to flip.
    TOGGLE_ROWS.insert(3, ("Invert Joint 5", "INVERT_JOINT5"))


def _point_in_box(px, py, box) -> bool:
    x0, y0, x1, y1 = box
    return x0 <= px <= x1 and y0 <= py <= y1


def display_hand_label(internal: str) -> str:
    """User-facing "Left"/"Right" for a raw internal handedness value
    (either self.want_handedness, or a HandObservation.handedness label
    from hand_tracking.py) - the swap of the raw value. Confirmed live:
    on this setup, MediaPipe's raw Left/Right reads as the opposite of
    the user's actual hand as seen in app.py's mirrored on-screen frame,
    so every *display* of a hand name needs this swap - the toggle
    buttons here, the bottom-left "put X hand in the circle" status line,
    and the bottom-left "detected hand" readout in app.py alike. The raw
    (unswapped) value is still what everything *compares against*
    internally (want_handedness, HandObservation.matches_target) - only
    on-screen text goes through this. Passes anything else (e.g. "" when
    no hand's been seen yet) through unchanged rather than guessing."""
    if internal == "Right":
        return "Left"
    if internal == "Left":
        return "Right"
    return internal


class SettingsPanel:
    def __init__(self, frame_w: int, frame_h: int):
        self.open = False
        self.want_handedness = "Right"
        self._dragging_slider = False
        self.resize(frame_w, frame_h)

    def display_hand_label(self) -> str:
        """User-facing name for self.want_handedness - see the module-level
        display_hand_label() docstring for why it's the swap of the raw
        value."""
        return display_hand_label(self.want_handedness)

    def resize(self, frame_w: int, frame_h: int) -> None:
        """Recompute layout for a new render size, e.g. the window being
        dragged to a new size or fullscreen toggled - called every frame
        app.py's actual window size changes. Deliberately doesn't touch
        self.open/want_handedness/etc: only geometry is resolution-
        dependent, runtime state should survive a resize untouched."""
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.scale = min(frame_w / BASE_W, frame_h / BASE_H)

        def s(v: float) -> int:
            return max(1, int(round(v * self.scale)))

        self._s = s
        gear_size, gear_margin = s(GEAR_SIZE), s(GEAR_MARGIN)
        panel_w, row_h = s(PANEL_W), s(ROW_H)
        panel_top_pad, panel_bottom_pad = s(PANEL_TOP_PAD), s(PANEL_BOTTOM_PAD)
        self.row_h = row_h  # used by _draw_panel for row-relative label placement

        gx1 = frame_w - gear_margin
        gx0 = gx1 - gear_size
        gy0 = gear_margin
        gy1 = gy0 + gear_size
        self.gear_box = (gx0, gy0, gx1, gy1)
        self.icon_box = self.gear_box  # alias: box_editor.py/presets.py both call theirs icon_box, app.py's icon-precheck in _on_mouse relies on the shared name

        px1 = frame_w - gear_margin
        px0 = px1 - panel_w
        py0 = gy1 + s(ICON_LABEL_H + 22)  # below the icon labels and the depth status line
        n_rows = 1 + len(TOGGLE_ROWS) + 1  # hand selector + toggles + slider
        py1 = py0 + panel_top_pad + n_rows * row_h + panel_bottom_pad
        self.panel_box = (px0, py0, px1, py1)

        # Row rects, computed top-to-bottom inside the panel.
        y = py0 + panel_top_pad
        self.hand_right_box = (px0 + s(12), y, px0 + s(12) + s(100), y + row_h - s(8))
        self.hand_left_box = (px0 + s(12) + s(110), y, px0 + s(12) + s(210), y + row_h - s(8))
        y += row_h
        self.toggle_boxes: dict[str, tuple[int, int, int, int]] = {}
        for _label, attr in TOGGLE_ROWS:
            self.toggle_boxes[attr] = (px1 - s(54), y + s(4), px1 - s(14), y + row_h - s(10))
            y += row_h
        # Gripper-open slider track.
        self.slider_box = (px0 + s(12), y + s(16), px1 - s(12), y + s(16))  # a horizontal line
        self.slider_hit_box = (px0 + s(12), y + s(8), px1 - s(12), y + s(24))  # easier to grab

    def close(self) -> None:
        """Public close, for app.py to enforce only one of the three
        icon-panels (settings/box-editor/presets) being open at a time -
        their geometry isn't guaranteed non-overlapping otherwise (found
        live: settings' panel can grow tall enough to run into box_editor's
        bottom-anchored one)."""
        self.open = False
        self._dragging_slider = False

    # -- mouse handling ---------------------------------------------------
    def handle_mouse(self, event, x, y) -> bool:
        """Returns True if the event was consumed (caller should not also
        treat it as a click on the main ENABLE/DISABLE/etc buttons)."""
        if event == cv2.EVENT_LBUTTONDOWN:
            if _point_in_box(x, y, self.gear_box):
                self.open = not self.open
                self._dragging_slider = False
                return True
            if not self.open:
                return False
            if _point_in_box(x, y, self.panel_box):
                self._handle_click(x, y)
                return True
            # click outside the panel while open: close it, consume the click
            self.open = False
            return True

        if event == cv2.EVENT_MOUSEMOVE and self._dragging_slider:
            self._set_slider_from_x(x)
            return True

        if event == cv2.EVENT_LBUTTONUP:
            self._dragging_slider = False

        return False

    def _handle_click(self, x, y) -> None:
        if _point_in_box(x, y, self.hand_right_box):
            self.want_handedness = "Right"
        elif _point_in_box(x, y, self.hand_left_box):
            self.want_handedness = "Left"
        for attr, box in self.toggle_boxes.items():
            if _point_in_box(x, y, box):
                setattr(mapping, attr, not getattr(mapping, attr))
        if _point_in_box(x, y, self.slider_hit_box):
            self._dragging_slider = True
            self._set_slider_from_x(x)

    def _set_slider_from_x(self, x: int) -> None:
        x0, _, x1, _ = self.slider_box
        t = max(0.0, min(1.0, (x - x0) / max(1, (x1 - x0))))
        mapping.GRIPPER_OPEN = mapping.GRIPPER_OPEN_MIN + t * (
            mapping.GRIPPER_OPEN_MAX - mapping.GRIPPER_OPEN_MIN
        )

    # -- drawing ------------------------------------------------------------
    def draw(self, frame) -> None:
        self._draw_gear(frame)
        if self.open:
            self._draw_panel(frame)

    def _draw_gear(self, frame) -> None:
        x0, y0, x1, y1 = self.gear_box
        s = self._s
        color = draw_icon_tile(frame, self.gear_box, self.open, s)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        r_body = s(11)
        # gear: 8 chunky teeth, a solid ring, and a hole in the middle
        for i in range(8):
            ang = i * (2 * math.pi / 8)
            ca, sa = math.cos(ang), math.sin(ang)
            cv2.line(frame, (int(cx + r_body * ca), int(cy + r_body * sa)),
                     (int(cx + s(16) * ca), int(cy + s(16) * sa)), color, s(6), cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), r_body, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), s(5), (30, 30, 30), -1, cv2.LINE_AA)
        draw_icon_label(frame, self.gear_box, "SETTINGS", self.open, self.scale)

    def _draw_panel(self, frame) -> None:
        x0, y0, x1, y1 = self.panel_box
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, dst=frame)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (120, 120, 120), self._s(1))
        cv2.putText(frame, "Settings", (x0 + self._s(12), y0 + self._s(22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55 * self.scale, (255, 255, 255),
                    self._s(1), cv2.LINE_AA)

        # Label text routed through display_hand_label() rather than
        # hardcoded here, so the box names/click-handling below (which
        # want_handedness value each box sets) and what's actually shown
        # to the user can't drift apart again - see that function's
        # docstring for the identity-vs-swap history/reasoning.
        self._draw_toggle_button(frame, self.hand_right_box, display_hand_label("Right"),
                                  self.want_handedness == "Right")
        self._draw_toggle_button(frame, self.hand_left_box, display_hand_label("Left"),
                                  self.want_handedness == "Left")

        for label, attr in TOGGLE_ROWS:
            box = self.toggle_boxes[attr]
            row_y = box[3] - self._s(6)  # baseline level with the ON/OFF pill
            cv2.putText(frame, label, (x0 + self._s(12), row_y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48 * self.scale, (220, 220, 220), self._s(1), cv2.LINE_AA)
            self._draw_pill(frame, box, getattr(mapping, attr))

        sx0, sy, sx1, _ = self.slider_box
        cv2.putText(
            frame, f"Gripper open: {mapping.GRIPPER_OPEN:.2f} rad",
            (x0 + self._s(12), sy - self._s(14)), cv2.FONT_HERSHEY_SIMPLEX,
            0.48 * self.scale, (220, 220, 220), self._s(1), cv2.LINE_AA,
        )
        cv2.line(frame, (sx0, sy), (sx1, sy), (140, 140, 140), self._s(2), cv2.LINE_AA)
        t = (mapping.GRIPPER_OPEN - mapping.GRIPPER_OPEN_MIN) / (
            mapping.GRIPPER_OPEN_MAX - mapping.GRIPPER_OPEN_MIN
        )
        knob_x = int(sx0 + max(0.0, min(1.0, t)) * (sx1 - sx0))
        knob_r = self._s(7)
        cv2.circle(frame, (knob_x, sy), knob_r, (0, 200, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (knob_x, sy), knob_r, (255, 255, 255), self._s(1), cv2.LINE_AA)

    def _draw_toggle_button(self, frame, box, label, active) -> None:
        x0, y0, x1, y1 = box
        color = (0, 160, 0) if active else (70, 70, 70)
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, -1)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), self._s(1))
        cv2.putText(frame, label, (x0 + self._s(8), y1 - self._s(7)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45 * self.scale, (255, 255, 255), self._s(1), cv2.LINE_AA)

    def _draw_pill(self, frame, box, on: bool) -> None:
        x0, y0, x1, y1 = box
        color = (0, 160, 0) if on else (80, 80, 80)
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), self._s(1), cv2.LINE_AA)
        label = "ON" if on else "OFF"
        cv2.putText(frame, label, (x0 + self._s(4), y1 - self._s(5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38 * self.scale, (255, 255, 255), self._s(1), cv2.LINE_AA)
