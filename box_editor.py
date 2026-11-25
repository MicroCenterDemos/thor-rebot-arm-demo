"""Workspace-box editor overlay for app.py.

Opened by clicking the small cube icon (upper right, left of the gear).
Draws the current BOX_X/BOX_Y/BOX_Z ranges (mapping.py) as an isometric
wireframe box with a draggable handle on each of its 6 faces - drag a face
to move that bound. BOX_X = forward reach, BOX_Y = height, BOX_Z = lateral
(this app's own convention - see mapping.py's module docstring).

Mutates mapping.BOX_*_RANGE directly at runtime; not persisted across
restarts, same as settings_panel.py.

All layout constants below are in BASE_W x BASE_H (app.py's design
baseline) pixel units; __init__ scales them by frame_w/frame_h (the *real*
capture resolution it's given) so this still looks right - not stretched
or tiny - at whatever resolution app.py actually negotiated with the
camera/display. The isometric cube's own projection scale and the drag
sensitivity are scaled too, for the same reason (drag sensitivity in the
*opposite* direction - see DRAG_METERS_PER_PIXEL below).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

import mapping
from ui_layout import ICON_GAP, ICON_LABEL_H, ICON_SIZE, SAFE_MARGIN, draw_icon_label, draw_icon_tile

BASE_W, BASE_H = 960, 540

# SAFE_MARGIN (not a raw small margin): clears app.py's caution-tape border
# instead of rendering partly underneath it.
ICON_MARGIN = SAFE_MARGIN

PANEL_W, PANEL_H = 360, 250
PROJ_SCALE = 60  # pixels per unit box-local coordinate ([-1, 1] per axis)
HANDLE_RADIUS = 7
HANDLE_HIT_RADIUS = 12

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

# meters of range change per pixel dragged, at BASE_W/BASE_H. Divided by
# ui_scale in __init__ (not multiplied, unlike the size/position constants
# above): at higher resolution the same *physical* mouse movement spans
# more raw pixels, so each pixel needs to mean proportionally *fewer*
# meters to keep the same real-world drag feel instead of getting twitchier
# as resolution goes up.
BASE_DRAG_METERS_PER_PIXEL = 0.0012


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
        self.resize(frame_w, frame_h)

    def resize(self, frame_w: int, frame_h: int) -> None:
        """Recompute layout for a new render size - see SettingsPanel.resize
        for why this is separate from __init__ (called every frame the
        actual window size changes; must not disturb drag/open state)."""
        # A drag in progress references self.origin/proj_scale from *before*
        # this resize (_start_drag captured them into _drag_dir_px/
        # _drag_start_proj_px) - recomputing those out from under an active
        # drag would read as a sudden jump in the bound being dragged. Live
        # window resizes mid-drag should be rare; just drop the drag rather
        # than let it jump.
        self._dragging_face = None
        self.ui_scale = min(frame_w / BASE_W, frame_h / BASE_H)

        def s(v: float) -> int:
            return max(1, int(round(v * self.ui_scale)))

        self._s = s
        icon_size, icon_margin, icon_gap = s(ICON_SIZE), s(ICON_MARGIN), s(ICON_GAP)
        panel_w, panel_h = s(PANEL_W), s(PANEL_H)
        self.handle_radius = s(HANDLE_RADIUS)
        self.handle_hit_radius = s(HANDLE_HIT_RADIUS)
        self.proj_scale = s(PROJ_SCALE)
        self.drag_meters_per_pixel = BASE_DRAG_METERS_PER_PIXEL / self.ui_scale

        ix1 = frame_w - icon_margin - icon_size - icon_gap
        ix0 = ix1 - icon_size
        iy0 = icon_margin
        iy1 = iy0 + icon_size
        self.icon_box = (ix0, iy0, ix1, iy1)

        # Bottom-right, clear of the top button row, the center engage-gate
        # circle, and the bottom-left HUD text. Right/bottom edges anchor to
        # SAFE_MARGIN (not a raw small margin) so they clear the border.
        px1 = frame_w - s(SAFE_MARGIN)
        px0 = px1 - panel_w
        py1 = frame_h - s(SAFE_MARGIN)
        py0 = py1 - panel_h
        self.panel_box = (px0, py0, px1, py1)
        self.origin = (px0 + panel_w // 2, py0 + panel_h // 2 + s(10))

    # -- isometric projection --------------------------------------------
    def _project(self, bx: float, by: float, bz: float) -> tuple[int, int]:
        ox, oy = self.origin
        sx = ox + self.proj_scale * (bx - bz) * _COS30
        sy = oy + self.proj_scale * ((bx + bz) * _SIN30 - by)
        return int(sx), int(sy)

    def _face_point(self, idx: int) -> tuple[int, int]:
        label, sign, *_ = FACES[idx]
        ax, ay, az = _AXIS_VEC[label]
        return self._project(ax * sign, ay * sign, az * sign)

    def close(self) -> None:
        """Public close, for app.py to enforce only one of the three
        icon-panels (settings/box-editor/presets) being open at a time -
        see SettingsPanel.close for why."""
        self.open = False
        self._dragging_face = None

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
                    if (x - hx) ** 2 + (y - hy) ** 2 <= self.handle_hit_radius ** 2:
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
        delta_m = (proj_px - self._drag_start_proj_px) * self.drag_meters_per_pixel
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
        color = draw_icon_tile(frame, self.icon_box, self.open, self._s)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        r = (x1 - x0) * 0.32
        # isometric cube: hexagon outline, three inner edges, shaded top face
        dx, dy = r * _COS30, r * _SIN30
        top, bot = (cx, int(cy - r)), (cx, int(cy + r))
        ul, ur = (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy - dy))
        ll, lr = (int(cx - dx), int(cy + dy)), (int(cx + dx), int(cy + dy))
        cv2.fillPoly(frame, [np.array([top, ur, (cx, cy), ul], np.int32)],
                     tuple(int(c * 0.55) for c in color), cv2.LINE_AA)
        cv2.polylines(frame, [np.array([top, ur, lr, bot, ll, ul], np.int32)], True, color,
                      self._s(2), cv2.LINE_AA)
        for p in (ul, ur, bot):
            cv2.line(frame, (cx, cy), p, color, self._s(2), cv2.LINE_AA)
        draw_icon_label(frame, self.icon_box, "BOX", self.open, self.ui_scale)

    def _draw_panel(self, frame) -> None:
        x0, y0, x1, y1 = self.panel_box
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, dst=frame)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (120, 120, 120), self._s(1))
        cv2.putText(frame, "Workspace box (drag a face) [inches]",
                    (x0 + self._s(10), y0 + self._s(20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * self.ui_scale, (255, 255, 255),
                    self._s(1), cv2.LINE_AA)

        # wireframe cube edges
        corners = {
            (sx, sy, sz): self._project(sx, sy, sz)
            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
        }
        for c1 in corners:
            for c2 in corners:
                if sum(a != b for a, b in zip(c1, c2)) == 1:
                    cv2.line(frame, corners[c1], corners[c2], (110, 160, 110),
                              self._s(1), cv2.LINE_AA)

        labels = {"fwd": "Fwd", "up": "Height", "lat": "Lateral"}
        for i, (label, sign, attr, bound_idx, *_rest) in enumerate(FACES):
            hx, hy = self._face_point(i)
            active = self._dragging_face == i
            color = (0, 255, 255) if active else (0, 200, 0)
            cv2.circle(frame, (hx, hy), self.handle_radius, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (hx, hy), self.handle_radius, (255, 255, 255), self._s(1), cv2.LINE_AA)
            val_in = _m_to_in(getattr(mapping, attr)[bound_idx])
            # No +/- sign on the value (negative numbers show their own "-"
            # naturally; positive ones don't need a forced "+") - "Max"/"Min"
            # already says which bound this is, a sign on top was redundant.
            tag = f"{labels[label]} {'Max' if sign > 0 else 'Min'}"
            cv2.putText(frame, f"{tag}: {val_in:.1f}in", (hx + self._s(10), hy + self._s(4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42 * self.ui_scale, (255, 255, 255),
                        self._s(1), cv2.LINE_AA)
