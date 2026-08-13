"""Workspace-box editor overlay for app.py.

Opened by clicking the small cube icon (upper right, left of the gear).
Draws the current BOX_X/BOX_Y/BOX_Z ranges (mapping.py) as an isometric
wireframe box with a draggable handle on each of its 6 faces - drag a face
to move that bound. BOX_X = forward reach, BOX_Y = height, BOX_Z = lateral
(this app's own convention - see mapping.py's module docstring).

Mutates mapping.BOX_*_RANGE directly at runtime; not persisted across
restarts, same as settings_panel.py.
"""
from __future__ import annotations

import math

import cv2

import mapping

ICON_SIZE = 46  # bumped up from 30 - was too small/fiddly to hit reliably
ICON_MARGIN = 10
ICON_GAP = 10  # gap between this icon and the settings gear to its right

PANEL_W, PANEL_H = 320, 230

# Isometric projection constants (classic 30-degree cube view).
_COS30 = math.cos(math.radians(30))
_SIN30 = math.sin(math.radians(30))

METERS_PER_INCH = 0.0254


def _m_to_in(meters: float) -> float:
    return meters / METERS_PER_INCH

# (axis label, sign, box attr name, index into (min,max), abs-limit attr)
FACES = [
    ("fwd", +1, "BOX_X_RANGE", 1, "BOX_X_ABS_LIMIT"),
    ("fwd", -1, "BOX_X_RANGE", 0, "BOX_X_ABS_LIMIT"),
    ("up", +1, "BOX_Y_RANGE", 1, "BOX_Y_ABS_LIMIT"),
    ("up", -1, "BOX_Y_RANGE", 0, "BOX_Y_ABS_LIMIT"),
    ("lat", +1, "BOX_Z_RANGE", 1, "BOX_Z_ABS_LIMIT"),
    ("lat", -1, "BOX_Z_RANGE", 0, "BOX_Z_ABS_LIMIT"),
]
_AXIS_VEC = {"fwd": (1, 0, 0), "up": (0, 1, 0), "lat": (0, 0, 1)}

DRAG_METERS_PER_PIXEL = 0.0012  # feel: ~1mm of range change per pixel dragged


def _point_in_box(px, py, box) -> bool:
    x0, y0, x1, y1 = box
    return x0 <= px <= x1 and y0 <= py <= y1


class BoxEditor:
    def __init__(self, frame_w: int, frame_h: int):
        self.open = False
        self._dragging_face: int | None = None  # index into FACES
        self._drag_dir_px: tuple[float, float] | None = None
        self._drag_start_proj_px: float = 0.0
        self._drag_start_bound: float = 0.0

        ix1 = frame_w - ICON_MARGIN - ICON_SIZE - ICON_GAP
        ix0 = ix1 - ICON_SIZE
        iy0 = ICON_MARGIN
        iy1 = iy0 + ICON_SIZE
        self.icon_box = (ix0, iy0, ix1, iy1)

        # Bottom-right, clear of the top button row, the center engage-gate
        # circle, and the bottom-left HUD text.
        px1 = frame_w - 10
        px0 = px1 - PANEL_W
        py1 = frame_h - 10
        py0 = py1 - PANEL_H
        self.panel_box = (px0, py0, px1, py1)
        self.origin = (px0 + PANEL_W // 2, py0 + PANEL_H // 2 + 10)
        self.scale = 60  # pixels per unit box-local coordinate ([-1, 1] per axis)

    # -- isometric projection --------------------------------------------
    def _project(self, bx: float, by: float, bz: float) -> tuple[int, int]:
        ox, oy = self.origin
        sx = ox + self.scale * (bx - bz) * _COS30
        sy = oy + self.scale * ((bx + bz) * _SIN30 - by)
        return int(sx), int(sy)

    def _face_point(self, idx: int) -> tuple[int, int]:
        label, sign, *_ = FACES[idx]
        ax, ay, az = _AXIS_VEC[label]
        return self._project(ax * sign, ay * sign, az * sign)

    # -- mouse handling -----------------------------------------------------
    def handle_mouse(self, event, x, y) -> bool:
        if event == cv2.EVENT_LBUTTONDOWN:
            if _point_in_box(x, y, self.icon_box):
                self.open = not self.open
                self._dragging_face = None
                return True
            if not self.open:
                return False
            if _point_in_box(x, y, self.panel_box):
                for i in range(len(FACES)):
                    hx, hy = self._face_point(i)
                    if (x - hx) ** 2 + (y - hy) ** 2 <= 12 ** 2:
                        self._start_drag(i, x, y)
                        return True
                return True  # inside panel but not on a handle - still consume
            self.open = False
            return True

        if event == cv2.EVENT_MOUSEMOVE and self._dragging_face is not None:
            self._drag_to(x, y)
            return True

        if event == cv2.EVENT_LBUTTONUP:
            self._dragging_face = None

        return False

    def _start_drag(self, idx: int, x: int, y: int) -> None:
        _label, _sign, attr, bound_idx, *_rest = FACES[idx]
        hx, hy = self._face_point(idx)
        ox, oy = self.origin
        dx, dy = hx - ox, hy - oy
        mag = math.hypot(dx, dy) or 1.0
        self._drag_dir_px = (dx / mag, dy / mag)
        self._dragging_face = idx
        self._drag_start_proj_px = self._project_onto_drag_dir(x, y)
        self._drag_start_bound = getattr(mapping, attr)[bound_idx]

    def _project_onto_drag_dir(self, x: int, y: int) -> float:
        ux, uy = self._drag_dir_px
        ox, oy = self.origin
        return (x - ox) * ux + (y - oy) * uy

    def _drag_to(self, x: int, y: int) -> None:
        idx = self._dragging_face
        _label, _sign, attr, bound_idx, limit_attr = FACES[idx]
        proj_px = self._project_onto_drag_dir(x, y)
        # Moving the mouse further along the handle's own outward direction
        # always means "extend the box that way" - for the max face that's
        # a bigger value, but for the min face the handle's own direction
        # already points toward negative screen coords, so extending
        # outward means a *smaller* value. Hence the bound_idx-dependent sign.
        delta_m = (proj_px - self._drag_start_proj_px) * DRAG_METERS_PER_PIXEL
        new_val = self._drag_start_bound + (delta_m if bound_idx == 1 else -delta_m)

        lo, hi = getattr(mapping, attr)
        lim_lo, lim_hi = getattr(mapping, limit_attr)
        if bound_idx == 1:  # dragging the max face
            new_val = max(lo + mapping.BOX_MIN_SPAN, min(lim_hi, new_val))
            setattr(mapping, attr, (lo, new_val))
        else:  # dragging the min face
            new_val = min(hi - mapping.BOX_MIN_SPAN, max(lim_lo, new_val))
            setattr(mapping, attr, (new_val, hi))

    # -- drawing --------------------------------------------------------------
    def draw(self, frame) -> None:
        self._draw_icon(frame)
        if self.open:
            self._draw_panel(frame)

    def _draw_icon(self, frame) -> None:
        x0, y0, x1, y1 = self.icon_box
        color = (0, 255, 255) if self.open else (200, 200, 200)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        s = (x1 - x0) * 0.32
        # tiny isometric cube glyph
        top = (cx, int(cy - s))
        left = (int(cx - s * _COS30 * 1.4), int(cy - s * 0.2))
        right = (int(cx + s * _COS30 * 1.4), int(cy - s * 0.2))
        bottom = (cx, int(cy + s))
        for a, b in ((top, left), (top, right), (left, bottom), (right, bottom),
                     (left, (cx, cy)), (right, (cx, cy)), (top, (cx, cy))):
            cv2.line(frame, a, b, color, 1, cv2.LINE_AA)

    def _draw_panel(self, frame) -> None:
        x0, y0, x1, y1 = self.panel_box
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, dst=frame)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (120, 120, 120), 1)
        cv2.putText(frame, "Workspace box (drag a face) [inches]", (x0 + 10, y0 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # wireframe cube edges
        corners = {
            (sx, sy, sz): self._project(sx, sy, sz)
            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
        }
        for c1 in corners:
            for c2 in corners:
                if sum(a != b for a, b in zip(c1, c2)) == 1:
                    cv2.line(frame, corners[c1], corners[c2], (110, 160, 110), 1, cv2.LINE_AA)

        labels = {"fwd": "FWD", "up": "UP", "lat": "LAT"}
        for i, (label, sign, attr, bound_idx, *_rest) in enumerate(FACES):
            hx, hy = self._face_point(i)
            active = self._dragging_face == i
            color = (0, 255, 255) if active else (0, 200, 0)
            cv2.circle(frame, (hx, hy), 7, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (hx, hy), 7, (255, 255, 255), 1, cv2.LINE_AA)
            val_in = _m_to_in(getattr(mapping, attr)[bound_idx])
            tag = f"{labels[label]}{'+' if sign > 0 else '-'}"
            cv2.putText(frame, f"{tag} {val_in:+.1f}in", (hx + 10, hy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
