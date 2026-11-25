"""Shared base-resolution (BASE_W x BASE_H) layout constants for the
caution-tape border, plus the safe margin every edge-anchored UI element
(buttons, panel icons, panel edges, HUD text) needs to clear it by.

Centralized here (rather than duplicated in app.py/settings_panel.py/
box_editor.py/presets.py) so all of those modules agree on the same
numbers without a circular import - app.py is the one that actually draws
the border, but the other three anchor their own icons/panels to the frame
edge too and need to know how much space it eats up, or the caution-tape
stripes render right on top of them (found live: buttons/icons/panel edges
were getting clipped by the border in fullscreen once everything scaled up
and the old fixed 10px margins no longer cleared a 28px-scaled border).
"""
from __future__ import annotations

BASE_BORDER_THICKNESS = 14
BASE_STRIPE_WIDTH = 16

# Comfortably clears the border (> BASE_BORDER_THICKNESS) plus a small gap,
# so nothing edge-anchored ever renders partly underneath the stripes.
SAFE_MARGIN = BASE_BORDER_THICKNESS + 10  # 24

# -- top-right icon row: shared size/spacing + look -------------------------
# One size/gap for all four icons (depth, presets, box editor, settings) so
# they line up; ICON_GAP leaves room for each icon's text label underneath.
ICON_SIZE = 46
ICON_GAP = 24
ICON_LABEL_H = 18   # space the label under an icon takes (base px); panels that open below start after it

ICON_FG = (255, 255, 255)        # glyph/label colour, idle
ICON_FG_ACTIVE = (0, 220, 255)   # glyph/label colour when its panel/toggle is on (amber)
ICON_BG = (30, 30, 30)


def outlined_text(frame, text: str, org, scale: float, color, thick: int, outline=(0, 0, 0)) -> None:
    """cv2.putText with a dark outline, so text stays readable over any
    camera background (bright walls, white shirts, the yellow border)."""
    import cv2
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, outline,
                thick + max(2, thick + 1), cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_icon_tile(frame, box, active: bool, s) -> tuple[int, int, int]:
    """Dark, slightly see-through tile behind an icon glyph, plus a border
    (amber when active). Returns the colour to draw the glyph in. `s`
    scales base pixels to the current resolution."""
    import cv2
    x0, y0, x1, y1 = box
    roi = frame[max(0, y0):y1, max(0, x0):x1]
    if roi.size:
        tile = roi.copy()
        tile[:] = ICON_BG
        cv2.addWeighted(tile, 0.72, roi, 0.28, 0, dst=roi)
    fg = ICON_FG_ACTIVE if active else ICON_FG
    cv2.rectangle(frame, (x0, y0), (x1, y1), fg if active else (150, 150, 150), max(1, s(2)), cv2.LINE_AA)
    return fg


def draw_icon_label(frame, box, text: str, active: bool, scale: float) -> None:
    """Short caption centred under an icon. `scale` is the panel's ui scale."""
    import cv2
    x0, _, x1, y1 = box
    fs = 0.4 * scale
    th = max(1, int(round(1.2 * scale)))
    (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    outlined_text(frame, text, ((x0 + x1 - tw) // 2, y1 + int(round(6 * scale)) + tht), fs,
                  ICON_FG_ACTIVE if active else ICON_FG, th)
