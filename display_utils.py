"""Screen resolution detection, so app.py can size the capture/render
buffer to actually match the display instead of stretching a small fixed
buffer up to fullscreen (which is what caused the blur/low-res look)."""
from __future__ import annotations

import re
import subprocess

FALLBACK_RESOLUTION = (1920, 1080)


def get_screen_resolution() -> tuple[int, int]:
    """Best-effort primary-display resolution via xrandr. Falls back to
    FALLBACK_RESOLUTION if xrandr isn't available or nothing parses -
    this only ever picks a *target* capture/render size, so a wrong
    guess degrades to "not perfectly matched" rather than breaking anything."""
    try:
        out = subprocess.run(
            ["xrandr", "--current"], capture_output=True, text=True, timeout=3,
        ).stdout
    except Exception:  # noqa: BLE001 - no X server, no xrandr, headless, etc.
        return FALLBACK_RESOLUTION

    # Prefer the connected/primary output's geometry, e.g.
    # "HDMI-0 connected primary 1920x1080+0+0 ...".
    for line in out.splitlines():
        if " connected" in line:
            m = re.search(r"(\d+)x(\d+)\+\d+\+\d+", line)
            if m:
                return int(m.group(1)), int(m.group(2))

    # Fall back to the mode line marked as current ("*").
    for line in out.splitlines():
        if "*" in line:
            m = re.search(r"(\d+)x(\d+)", line)
            if m:
                return int(m.group(1)), int(m.group(2))

    return FALLBACK_RESOLUTION
