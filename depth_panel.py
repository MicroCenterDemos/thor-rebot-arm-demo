"""Depth-map toggle icon for app.py's top-right icon row.

A single clickable box, sitting immediately left of the presets icon (same
size/gap/margin conventions as presets.py and box_editor.py). Clicking it
shows/hides the colorized monocular depth map as an overlay on the video
(app.py does the actual blending - this class only owns the icon, its on/off
state, and the status caption under it). Unlike the other three icons it
opens no panel, so app.py handles its click before the panel logic and never
needs to close/open anything else for it.
"""
from __future__ import annotations

import cv2
import numpy as np

from ui_layout import SAFE_MARGIN

BASE_W, BASE_H = 960, 540
ICON_SIZE = 46
ICON_MARGIN = SAFE_MARGIN
ICON_GAP = 10


def _point_in_box(px, py, box) -> bool:
    x0, y0, x1, y1 = box
    return x0 <= px <= x1 and y0 <= py <= y1


# Tiny near->far color ramp for the glyph, sampled from the same TURBO map the
# overlay uses so the icon visibly "means" the overlay.
_RAMP = [tuple(int(c) for c in cv2.applyColorMap(np.array([[v]], np.uint8), cv2.COLORMAP_TURBO)[0, 0])
         for v in (230, 170, 110, 50)]


class DepthToggle:
    def __init__(self, frame_w: int, frame_h: int, right_edge_x: int):
        self.on = False
        self.resize(frame_w, frame_h, right_edge_x)

    def resize(self, frame_w: int, frame_h: int, right_edge_x: int) -> None:
        """right_edge_x: the presets icon's left edge (recompute that first)."""
        self.scale = min(frame_w / BASE_W, frame_h / BASE_H)
        s = self._s = lambda v: max(1, int(round(v * self.scale)))
        ix1 = right_edge_x - s(ICON_GAP)
        ix0 = ix1 - s(ICON_SIZE)
        iy0 = s(ICON_MARGIN)
        self.icon_box = (ix0, iy0, ix1, iy0 + s(ICON_SIZE))

    def handle_mouse(self, event, x, y) -> bool:
        if event == cv2.EVENT_LBUTTONDOWN and _point_in_box(x, y, self.icon_box):
            self.on = not self.on
            return True
        return False

    def draw(self, frame, status: str) -> None:
        x0, y0, x1, y1 = self.icon_box
        s = self._s
        border = (0, 255, 255) if self.on else (200, 200, 200)
        # "depth" glyph: four bars stepping from near (warm, tall) to far (cool, short)
        n = len(_RAMP)
        pad = s(7)
        bw = max(2, (x1 - x0 - 2 * pad) // n)
        for i, col in enumerate(_RAMP):
            bx0 = x0 + pad + i * bw
            top = y0 + s(8) + i * s(6)
            cv2.rectangle(frame, (bx0, top), (bx0 + bw - s(2), y1 - s(8)), col, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (x0, y0), (x1, y1), border, s(2), cv2.LINE_AA)
        cv2.putText(frame, "DEPTH", (x0 + s(2), y1 + s(14)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38 * self.scale, border, max(1, s(1)), cv2.LINE_AA)
        if self.on and status:
            cv2.putText(frame, status, (x0 - s(150), y1 + s(30)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38 * self.scale, (0, 255, 255), max(1, s(1)), cv2.LINE_AA)
