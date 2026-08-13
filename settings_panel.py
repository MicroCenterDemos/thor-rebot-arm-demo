"""Gear-icon settings overlay for app.py.

Opened by clicking the small gear in the upper-right corner. Contains a
right/left hand selector and toggles/slider for the tunables that are
otherwise only reachable by editing mapping.py and restarting:

  - hand selector (Right / Left)
  - invert switches for joint1 / joint5 / joint6
  - a slider for how far open the gripper's "open" end maps to

Everything here mutates `mapping` module attributes directly at runtime
(and this instance's own `want_handedness`) - nothing is persisted to disk,
so settings reset to the mapping.py defaults on the next run.
"""
from __future__ import annotations

import math

import cv2

import mapping

GEAR_SIZE = 30
GEAR_MARGIN = 10

PANEL_W = 250
ROW_H = 36
PANEL_TOP_PAD = 34  # room for the title before the first row
PANEL_BOTTOM_PAD = 14

TOGGLE_ROWS = [
    ("Invert Lateral", "INVERT_LATERAL"),
    ("Invert Height", "INVERT_HEIGHT"),
    ("Invert Depth", "INVERT_DEPTH"),
    ("Invert Joint 5", "INVERT_JOINT5"),
    ("Invert Joint 6", "INVERT_ROTATION"),
]


def _point_in_box(px, py, box) -> bool:
    x0, y0, x1, y1 = box
    return x0 <= px <= x1 and y0 <= py <= y1


class SettingsPanel:
    def __init__(self, frame_w: int, frame_h: int):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.open = False
        self.want_handedness = "Right"
        self._dragging_slider = False

        gx1 = frame_w - GEAR_MARGIN
        gx0 = gx1 - GEAR_SIZE
        gy0 = GEAR_MARGIN
        gy1 = gy0 + GEAR_SIZE
        self.gear_box = (gx0, gy0, gx1, gy1)

        px1 = frame_w - GEAR_MARGIN
        px0 = px1 - PANEL_W
        py0 = gy1 + 8
        n_rows = 1 + len(TOGGLE_ROWS) + 1  # hand selector + toggles + slider
        py1 = py0 + PANEL_TOP_PAD + n_rows * ROW_H + PANEL_BOTTOM_PAD
        self.panel_box = (px0, py0, px1, py1)

        # Row rects, computed top-to-bottom inside the panel.
        y = py0 + PANEL_TOP_PAD
        self.hand_right_box = (px0 + 12, y, px0 + 12 + 100, y + ROW_H - 8)
        self.hand_left_box = (px0 + 12 + 110, y, px0 + 12 + 210, y + ROW_H - 8)
        y += ROW_H
        self.toggle_boxes: dict[str, tuple[int, int, int, int]] = {}
        for label, attr in TOGGLE_ROWS:
            self.toggle_boxes[attr] = (px1 - 54, y + 4, px1 - 14, y + ROW_H - 10)
            y += ROW_H
        # Gripper-open slider track.
        self.slider_box = (px0 + 12, y + 16, px1 - 12, y + 16)  # a horizontal line
        self.slider_hit_box = (px0 + 12, y + 8, px1 - 12, y + 24)  # easier to grab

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
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        r_outer, r_inner = (x1 - x0) // 2 - 2, (x1 - x0) // 4
        color = (0, 255, 255) if self.open else (200, 200, 200)
        cv2.circle(frame, (cx, cy), r_outer, color, 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), r_inner, color, -1, cv2.LINE_AA)
        for i in range(8):  # teeth
            ang = i * (2 * math.pi / 8)
            x_in = int(cx + (r_outer - 2) * math.cos(ang))
            y_in = int(cy + (r_outer - 2) * math.sin(ang))
            x_out = int(cx + (r_outer + 4) * math.cos(ang))
            y_out = int(cy + (r_outer + 4) * math.sin(ang))
            cv2.line(frame, (x_in, y_in), (x_out, y_out), color, 3, cv2.LINE_AA)

    def _draw_panel(self, frame) -> None:
        x0, y0, x1, y1 = self.panel_box
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, dst=frame)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (120, 120, 120), 1)
        cv2.putText(frame, "Settings", (x0 + 12, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)

        self._draw_toggle_button(frame, self.hand_right_box, "Right",
                                  self.want_handedness == "Right")
        self._draw_toggle_button(frame, self.hand_left_box, "Left",
                                  self.want_handedness == "Left")

        for label, attr in TOGGLE_ROWS:
            box = self.toggle_boxes[attr]
            row_y = box[1] + 4
            cv2.putText(frame, label, (x0 + 12, row_y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (220, 220, 220), 1, cv2.LINE_AA)
            self._draw_pill(frame, box, getattr(mapping, attr))

        sx0, sy, sx1, _ = self.slider_box
        cv2.putText(
            frame, f"Gripper open: {mapping.GRIPPER_OPEN:.2f} rad",
            (x0 + 12, sy - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA,
        )
        cv2.line(frame, (sx0, sy), (sx1, sy), (140, 140, 140), 2, cv2.LINE_AA)
        t = (mapping.GRIPPER_OPEN - mapping.GRIPPER_OPEN_MIN) / (
            mapping.GRIPPER_OPEN_MAX - mapping.GRIPPER_OPEN_MIN
        )
        knob_x = int(sx0 + max(0.0, min(1.0, t)) * (sx1 - sx0))
        cv2.circle(frame, (knob_x, sy), 7, (0, 200, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (knob_x, sy), 7, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_toggle_button(self, frame, box, label, active) -> None:
        x0, y0, x1, y1 = box
        color = (0, 160, 0) if active else (70, 70, 70)
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, -1)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), 1)
        cv2.putText(frame, label, (x0 + 8, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_pill(self, frame, box, on: bool) -> None:
        x0, y0, x1, y1 = box
        color = (0, 160, 0) if on else (80, 80, 80)
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), 1, cv2.LINE_AA)
        label = "ON" if on else "OFF"
        cv2.putText(frame, label, (x0 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (255, 255, 255), 1, cv2.LINE_AA)
