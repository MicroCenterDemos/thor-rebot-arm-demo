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
